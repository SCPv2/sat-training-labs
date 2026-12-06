#!/usr/bin/env python3
"""Gemma 4 E2B-it QLoRA experiment on Korean news or clothing images."""
import argparse
import hashlib
import json
import math
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from checkpointing import S3CheckpointCallback, prepare_resume, training_fingerprint
from settings import storage_uri
from storage import upload_results
from transformers import (AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig,
    Gemma4AudioFeatureExtractor, Gemma4ImageProcessor, Gemma4VideoProcessor, Gemma4Processor,
    Trainer, TrainingArguments)


def split(root, task, name):
    directory = root / task
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / (name + ('.jsonl' if task == 'text' else '.npz'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest['files'][name]['sha256']
    if task == 'text':
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        labels = manifest['labels']
    else:
        with np.load(path) as data:
            images, targets = data['images'].copy(), data['labels'].copy()
        rows = [{'id': name + '-' + str(i), 'image': image, 'label': int(target)}
                for i, (image, target) in enumerate(zip(images, targets))]
        labels = manifest['labels_ko']
    assert len(rows) == manifest['files'][name]['count']
    return rows, labels, digest


def balanced_subset(rows, class_count, limit):
    buckets = [[row for row in rows if row['label'] == label] for label in range(class_count)]
    selected = []
    while len(selected) < min(limit, len(rows)):
        added = False
        for bucket in buckets:
            if bucket and len(selected) < limit:
                selected.append(bucket.pop(0))
                added = True
        if not added:
            break
    return selected


def select_quality_training_rows(train, test, limit):
    def title_key(row):
        return ' '.join(unicodedata.normalize('NFKC', row['title']).casefold().split())

    holdout_titles = {title_key(row) for row in test}
    candidates = [row for row in train if title_key(row) not in holdout_titles]
    random.Random(42).shuffle(candidates)
    return candidates[:limit], len(train) - len(candidates)


def picture(row):
    return Image.fromarray(row['image']).resize((224, 224), Image.Resampling.NEAREST).convert('RGB')


def messages(row, task, labels, answer=False):
    choices = ', '.join(labels)
    if task == 'text':
        query = '한국어 뉴스 제목의 주제를 하나만 고르세요. 선택지: ' + choices + '. 주제 이름만 답하세요. 제목: ' + row['title']
        content = [{'type': 'text', 'text': query}]
    else:
        query = '이미지의 의류 종류를 하나만 고르세요. 선택지: ' + choices + '. 종류 이름만 답하세요.'
        content = [{'type': 'image', 'image': picture(row)}, {'type': 'text', 'text': query}]
    items = [{'role': 'user', 'content': content}]
    if answer:
        items.append({'role': 'assistant', 'content': [{'type': 'text', 'text': labels[row['label']]}]})
    return items


class Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        return self.rows[index]


def collate(processor, task, labels):
    def inner(examples):
        assert len(examples) == 1
        row = examples[0]
        prompt = processor.apply_chat_template(messages(row, task, labels), tokenize=False, add_generation_prompt=True)
        full = processor.apply_chat_template(messages(row, task, labels, True), tokenize=False, add_generation_prompt=False)
        images = [picture(row)] if task == 'image' else None
        prompt_ids = processor(text=[prompt], images=images, return_tensors='pt')['input_ids'][0]
        batch = processor(text=[full], images=images, return_tensors='pt')
        ids = batch['input_ids'][0]
        if not torch.equal(ids[:len(prompt_ids)], prompt_ids):
            raise ValueError('Prompt tokens are not prefix of completion; cannot mask loss safely')
        target = ids.clone()
        target[:len(prompt_ids)] = -100
        assert torch.any(target != -100)
        batch['labels'] = target.unsqueeze(0)
        return batch
    return inner


def evaluate(model, processor, rows, task, labels, destination, num_beams=1):
    gold, pred, details = [], [], []
    model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            prompt = processor.apply_chat_template(messages(row, task, labels), tokenize=False, add_generation_prompt=True)
            images = [picture(row)] if task == 'image' else None
            batch = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
            result = model.generate(**batch, max_new_tokens=24, do_sample=False, disable_compile=True,
                                    num_beams=num_beams,
                                    pad_token_id=processor.tokenizer.pad_token_id)
            raw = processor.batch_decode(result[:, batch['input_ids'].shape[-1]:], skip_special_tokens=True)[0].strip()
            label = raw.splitlines()[0].strip().rstrip('.。') if raw else ''
            if label not in labels:
                label = '__invalid__'
            gold.append(row['label'])
            pred.append(labels.index(label) if label in labels else -1)
            details.append({'id': row['id'], 'input': row.get('title', '[image]'),
                            'label': labels[row['label']], 'prediction': label, 'raw_output': raw})
            if index % 10 == 0:
                print(json.dumps({'phase': destination.stem, 'evaluated': index, 'total': len(rows)}), flush=True)
    metrics = {'count': len(rows), 'accuracy': accuracy_score(gold, pred),
               'macro_f1': f1_score(gold, pred, labels=list(range(len(labels))), average='macro', zero_division=0),
               'valid_label_rate': sum(value >= 0 for value in pred) / len(pred)}
    destination.write_text(json.dumps({'metrics': metrics, 'predictions': details}, ensure_ascii=False, indent=2))
    return metrics


def load_processor(model_dir):
    # The supplied offline manifest includes processor_config.json with embedded
    # image/audio/video configs, but no separate preprocessor_config.json.
    config = json.loads((model_dir / 'processor_config.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(**config['feature_extractor']),
        image_processor=Gemma4ImageProcessor(**config['image_processor']),
        video_processor=Gemma4VideoProcessor(**config['video_processor']),
        tokenizer=tokenizer,
        chat_template=(model_dir / 'chat_template.jinja').read_text(),
        image_seq_length=config['image_seq_length'],
        audio_seq_length=config['audio_seq_length'],
        audio_ms_per_token=config['audio_ms_per_token'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['text', 'image'], required=True)
    parser.add_argument('--bundle', type=Path, default=Path('/bundle'))
    parser.add_argument('--model', type=Path, default=Path('/model'))
    parser.add_argument('--output', type=Path, default=Path('/output'))
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument('--steps', type=int)
    duration.add_argument('--epochs', type=int, default=None,
                          help='YNAT quality run: train for full passes over the available rows')
    parser.add_argument('--train-count', type=int)
    parser.add_argument('--eval-count', type=int)
    parser.add_argument('--checkpoint-steps', type=int, default=20)
    parser.add_argument('--checkpoint-uri', default=None)
    parser.add_argument('--output-uri', default=None)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--lora-rank', type=int)
    parser.add_argument('--lora-dropout', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--neftune-noise-alpha', type=float)
    args = parser.parse_args()
    quality_run = args.epochs is not None
    if quality_run and args.task != 'text':
        parser.error('--epochs is supported only for YNAT text training')
    tuning = {key: getattr(args, key) for key in
              ('learning_rate', 'lora_rank', 'lora_dropout', 'weight_decay', 'neftune_noise_alpha')
              if getattr(args, key) is not None}
    if tuning and not quality_run:
        parser.error('Hyperparameter overrides require YNAT --epochs mode')
    learning_rate = tuning.get('learning_rate', 1e-4 if quality_run else 2e-4)
    rank = tuning.get('lora_rank', 16 if quality_run else 8)
    if rank <= 0:
        parser.error('--lora-rank must be positive')
    lora_dropout = tuning.get('lora_dropout', 0.05)
    weight_decay = tuning.get('weight_decay', 0.0)
    if args.neftune_noise_alpha is not None and not (
        math.isfinite(args.neftune_noise_alpha) and args.neftune_noise_alpha > 0
    ):
        parser.error('--neftune-noise-alpha must be finite and positive')
    if not (math.isfinite(learning_rate) and learning_rate > 0
            and 0 <= lora_dropout < 1 and math.isfinite(weight_decay) and weight_decay >= 0):
        parser.error('Invalid learning rate, LoRA dropout, or weight decay')
    for name in ('steps', 'epochs', 'train_count', 'eval_count', 'checkpoint_steps'):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if not quality_run:
        args.steps = args.steps or 80
        args.train_count = args.train_count or 700
        args.eval_count = args.eval_count or 50
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    random.seed(42)
    torch.manual_seed(42)
    started = time.time()
    out = args.output / args.task
    out.mkdir(parents=True, exist_ok=True)
    train, labels, train_hash = split(args.bundle, args.task, 'train')
    test, test_labels, test_hash = split(args.bundle, args.task, 'test')
    assert labels == test_labels
    excluded_overlap = 0
    if quality_run:
        train, excluded_overlap = select_quality_training_rows(train, test, args.train_count)
        if {row['label'] for row in train} != set(range(len(labels))):
            raise ValueError('Quality training requires examples for every YNAT class')
        if args.eval_count is not None and args.eval_count > len(test):
            raise ValueError('Not enough held-out examples for the requested evaluation')
        test = test[:args.eval_count]
    elif args.task == 'image':
        train = balanced_subset(train, len(labels), args.train_count)
        test = balanced_subset(test, len(labels), args.eval_count)
    else:
        train, test = train[:args.train_count], test[:args.eval_count]
    if not train or not test:
        raise ValueError('The training and test splits must both contain examples')
    checkpoint_uri = storage_uri(args.checkpoint_uri, 'SAT_CHECKPOINT_URI')
    output_uri = storage_uri(args.output_uri, 'SAT_OUTPUT_URI')
    if checkpoint_uri and output_uri and checkpoint_uri.rstrip('/') == output_uri.rstrip('/'):
        raise ValueError('Checkpoint and result S3 prefixes must differ')
    recipe = ('qlora-r16-language-linear-bf16-lr1e-4-warmup3pct-accum4-v1' if quality_run
              else 'qlora-r8-bf16-lr2e-4-batch1-accum4-v1')
    quality_fingerprint = {'epochs': args.epochs, 'test_sha256': test_hash} if quality_run else {}
    if tuning:
        recipe = f'qlora-r{rank}-language-linear-bf16-warmup3pct-accum4-tunable-v1'
        quality_fingerprint.update(learning_rate=learning_rate, lora_dropout=lora_dropout,
                                   weight_decay=weight_decay)
        if args.neftune_noise_alpha is not None:
            quality_fingerprint['neftune_noise_alpha'] = args.neftune_noise_alpha
    fingerprint = training_fingerprint(model='google/gemma-4-E2B-it', task=args.task,
        train_sha256=train_hash, train_count=len(train), steps=args.steps,
        recipe=recipe, **quality_fingerprint)
    checkpoint, store = prepare_resume(out / 'checkpoints', checkpoint_uri, fingerprint)
    if checkpoint:
        print(json.dumps({'resuming_from': checkpoint.name, 'source': 's3' if store else 'local'}), flush=True)
    processor = load_processor(args.model)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                               bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForMultimodalLM.from_pretrained(args.model, local_files_only=True, use_kernels=False,
        dtype=torch.bfloat16, quantization_config=quant, device_map='cuda:0', attn_implementation='eager')
    print('SAT_PHASE baseline_eval', flush=True)
    before = evaluate(model, processor, test, args.task, labels, out / 'before.json')
    model = prepare_model_for_kbit_training(model)
    projections = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
    if not quality_run:
        projections = ('q_proj', 'v_proj')
    targets = [name for name, layer in model.named_modules()
               if 'language_model' in name and name.endswith(projections)
               and isinstance(layer, torch.nn.Linear)]
    if not targets:
        raise ValueError('Gemma language attention projections not found')
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=lora_dropout,
                                            target_modules=targets, task_type='CAUSAL_LM'))
    model.config.get_text_config().use_cache = False
    accumulation_steps = 4
    warmup_steps = (
        math.ceil(math.ceil(len(train) / accumulation_steps) * args.epochs * 0.03)
        if quality_run else 0
    )
    trainer = Trainer(model=model, train_dataset=Rows(train),
        data_collator=collate(processor, args.task, labels),
        args=TrainingArguments(output_dir=str(out / 'checkpoints'), max_steps=args.steps or -1,
            num_train_epochs=args.epochs or 3,
            per_device_train_batch_size=1, gradient_accumulation_steps=accumulation_steps,
            learning_rate=learning_rate, weight_decay=weight_decay,
            neftune_noise_alpha=args.neftune_noise_alpha,
            warmup_steps=warmup_steps,
            bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False}, logging_steps=5,
            save_strategy='steps', save_steps=min(args.checkpoint_steps, args.steps or args.checkpoint_steps),
            save_total_limit=2, save_only_model=False, report_to='none',
            remove_unused_columns=False, label_names=['labels']),
        callbacks=[S3CheckpointCallback(store, fingerprint)] if store else None)
    print('SAT_PHASE training', flush=True)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(out / 'adapter'))
    processor.save_pretrained(out / 'adapter')
    (out / 'training-log.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    model.config.get_text_config().use_cache = True
    print('SAT_PHASE final_eval', flush=True)
    after = evaluate(model, processor, test, args.task, labels, out / 'after.json')
    summary = {'task': args.task, 'model': 'google/gemma-4-E2B-it', 'method': 'QLoRA',
        'steps': trainer.state.global_step, 'train_count': len(train), 'test_count': len(test),
        'train_sha256': train_hash, 'test_sha256': test_hash,
        'before': before, 'after': after, 'accuracy_delta_pp': 100 * (after['accuracy'] - before['accuracy']),
        'gpu': torch.cuda.get_device_name(0), 'elapsed_seconds': time.time() - started,
        'resumed_from_step': int(checkpoint.name.rsplit('-', 1)[1]) if checkpoint else None,
        'checkpoint_uri': checkpoint_uri, 'output_uri': output_uri}
    if quality_run:
        summary.update(recipe=recipe, requested_epochs=args.epochs, learning_rate=learning_rate,
                       lora_rank=rank, lora_dropout=lora_dropout, weight_decay=weight_decay,
                       neftune_noise_alpha=args.neftune_noise_alpha,
                       excluded_train_overlap=excluded_overlap,
                       accuracy_target=0.90, accuracy_target_met=after['accuracy'] >= 0.90)
    (out / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if output_uri:
        uploaded = upload_results(output_uri, out)
        print(json.dumps({'result_files_uploaded': len(uploaded), 'output_uri': output_uri}), flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
