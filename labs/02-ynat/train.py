#!/usr/bin/env python3
"""Gemma 4 E2B-it QLoRA experiment on Korean news or clothing images."""
import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
import unicodedata
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from checkpointing import S3CheckpointCallback, prepare_resume, training_fingerprint
from settings import DEFAULTS, configure_storage, s3_client
from storage import download, download_input_tree, upload_results
from transformers import (AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig,
    Gemma4AudioFeatureExtractor, Gemma4ImageProcessor, Gemma4VideoProcessor, Gemma4Processor,
    Trainer, TrainingArguments)


def split(root, task, name):
    # YNAT 설정(--task text)은 /bundle/text/ 아래의 train.jsonl 또는 test.jsonl을 읽는다.
    # manifest.json에 기록된 해시와 건수를 대조해 준비된 데이터 묶음을 확인한다.
    directory = root / task
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / (name + ('.jsonl' if task == 'text' else '.npz'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = manifest['files'][name]
    if digest != expected['sha256']:
        raise ValueError(f'Input file SHA-256 differs from manifest: {path}')
    if task == 'text':
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        labels = manifest['labels']
    else:
        with np.load(path) as data:
            images, targets = data['images'].copy(), data['labels'].copy()
        rows = [{'id': name + '-' + str(i), 'image': image, 'label': int(target)}
                for i, (image, target) in enumerate(zip(images, targets))]
        labels = manifest['labels_ko']
    if len(rows) != expected['count']:
        raise ValueError(f'Input row count differs from manifest: {path}')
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

    # 테스트 제목과 같은 제목은 훈련에서 제외한다. limit가 None이면 나머지 전체를 사용한다.
    holdout_titles = {title_key(row) for row in test}
    candidates = [row for row in train if title_key(row) not in holdout_titles]
    random.Random(42).shuffle(candidates)
    return candidates[:limit], len(train) - len(candidates)


def picture(row):
    return Image.fromarray(row['image']).resize((224, 224), Image.Resampling.NEAREST).convert('RGB')


def messages(row, task, labels, answer=False):
    # 평가에는 제목과 선택지만 전달하고, 훈련에는 정답 주제를 assistant 응답으로 붙인다.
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
        # -100은 손실 계산에서 제외하는 값이다. 제목과 질문을 제외하고 응답 부분을 학습한다.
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
            # 첫 줄의 공백과 끝 마침표를 정리한 뒤 허용된 주제 이름과 비교한다.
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['text', 'image'], required=True)
    # 마운트가 준비된 Job은 기존 로컬 경로를 그대로 사용한다.
    # 직접 입력 주소를 주는 Job은 아래 URI를 읽어 컨테이너 내부 작업 공간에 내려받는다.
    parser.add_argument('--bundle', type=Path, help='Use a bundle already mounted in the container')
    parser.add_argument('--model', type=Path, help='Use a model already mounted in the container')
    parser.add_argument('--output', type=Path, default=Path('/output'))
    parser.add_argument('--input-uri', help='Use one Object Storage manifest for model and bundle files')
    parser.add_argument('--model-uri', help='Object Storage prefix containing the model files; falls back to SAT_MODEL_URI')
    parser.add_argument('--bundle-uri', help='Object Storage bundle root containing text/ or image/; falls back to SAT_BUNDLE_URI')
    parser.add_argument('--s3-endpoint-url', help='Object Storage HTTPS endpoint; falls back to S3_ENDPOINT_URL')
    parser.add_argument('--s3-region', help='Object Storage signing region; falls back to SAT_S3_REGION or the configured default')
    parser.add_argument('--prepare-inputs-only', action='store_true', help='Download and validate inputs without GPU training')
    parser.add_argument('--scratch-dir', type=Path, help='Writable disk for downloaded model and data')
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
    parser.add_argument('--show-config', action='store_true', help='Print the effective configuration and exit')
    args = parser.parse_args()
    use_defaults = args.task == 'text' and args.bundle is None and args.model is None
    args.bundle = args.bundle or Path('/bundle')
    args.model = args.model or Path('/model')
    resolve_storage(args, use_defaults)
    if args.input_uri and (args.model_uri or args.bundle_uri):
        parser.error('--input-uri cannot be combined with separate model or bundle URIs')
    # SAT 화면의 기존 전체 학습 명령(150스텝·700건·평가 140건)은 호환용이다.
    # 이 조합일 때만 실제 설정을 rank 8·2에폭·학습 제목 전체로 바꾼다.
    # 5스텝 확인용 명령과 다른 직접 실행 인수는 각각 지정된 값대로 처리한다.
    tuning_flags = ('learning_rate', 'lora_rank', 'lora_dropout', 'weight_decay', 'neftune_noise_alpha')
    sat_full = (
        args.task == 'text'
        and (args.bundle, args.model, args.output) == (Path('/bundle'), Path('/model'), Path('/output'))
        and (args.steps, args.train_count, args.eval_count, args.checkpoint_steps) == (150, 700, 140, 20)
        and all(getattr(args, key) is None for key in tuning_flags)
    )
    if sat_full:
        args.steps = args.train_count = None
        args.epochs, args.checkpoint_steps = 2, 100
        args.learning_rate, args.lora_rank = 5e-5, 8
        args.lora_dropout, args.weight_decay, args.neftune_noise_alpha = 0.10, 0.05, 5
    return parser, args, sat_full


def prepare_inputs(args, stack):
    model_uri = args.model_uri
    bundle_uri = args.bundle_uri
    if not args.input_uri and not model_uri and not bundle_uri:
        return
    # 큰 모델은 컨테이너 기본 쓰기 레이어 대신 Job의 빠른 작업 디스크에 받을 수 있다.
    # --scratch-dir이 우선이고, TMPDIR도 없으면 출력 볼륨 아래를 사용한다.
    work = args.scratch_dir or Path(os.environ.get('TMPDIR') or args.output)
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='ynat-inputs-', dir=work)))
    # 같은 클라이언트로 두 입력을 가져온다. 모델과 데이터는 서로 다른 접두사일 수 있다.
    client = s3_client()
    if args.input_uri:
        manifest = download(args.input_uri, scratch,
                            folders=('model/', f'bundle/{args.task}/'), connection=client)
        args.model, args.bundle = scratch / 'model', scratch / 'bundle'
        required = ('model/config.json', f'bundle/{args.task}/manifest.json')
        if any(name not in manifest['files'] for name in required):
            raise ValueError('Input manifest must include the model config and bundle manifest')
    if model_uri:
        args.model = download_input_tree(model_uri, scratch / 'model', client)
    if bundle_uri:
        args.bundle = scratch / 'bundle'
        # 번들 루트에 text/와 image/가 함께 있어도 현재 작업에 필요한 폴더만 받는다.
        download_input_tree(bundle_uri.rstrip('/') + '/' + args.task, args.bundle / args.task, client)
    print(json.dumps({'event': 'input_preparation', 'model_source': 'object-storage' if args.input_uri or model_uri else str(args.model),
                      'bundle_source': 'object-storage' if args.input_uri or bundle_uri else str(args.bundle)}, ensure_ascii=False), flush=True)


def run(stack):
    parser, args, sat_full = parse_args()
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
    # 실제 적용값이다. 전체 학습의 train_count가 null이면 건수를 제한하지 않는다.
    print(json.dumps({'event': 'training_configuration', 'preset': 'sat-ynat-full' if sat_full else None,
        'task': args.task, 'epochs': args.epochs, 'max_steps': args.steps, 'train_count': args.train_count,
        'input_source': {'model': 'object-storage' if args.input_uri or args.model_uri else 'mounted',
                         'bundle': 'object-storage' if args.input_uri or args.bundle_uri else 'mounted'},
        'eval_count': args.eval_count, 'checkpoint_steps': args.checkpoint_steps,
        'learning_rate': learning_rate, 'lora_rank': rank, 'lora_dropout': lora_dropout,
        'weight_decay': weight_decay, 'neftune_noise_alpha': args.neftune_noise_alpha}), flush=True)
    if args.show_config:
        return
    if not args.prepare_inputs_only:
        # 이 실습은 한 프로세스가 입력을 준비하고 결과를 저장한다. 다중 프로세스의 경합을 막는다.
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            raise ValueError('This YNAT Job requires a single process and GPU')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A CUDA GPU with BF16 support is required')
    configure_storage(args.s3_endpoint_url, args.s3_region)
    prepare_inputs(args, stack)
    if args.prepare_inputs_only:
        # 학습 코드를 실행하기 전에 원격 주소·권한·파일 구성이 맞는지 확인할 수 있다.
        load_processor(args.model)
        if not (args.model / 'config.json').is_file() or not any(args.model.glob('*.safetensors')):
            raise ValueError('Model configuration or safetensors weights are missing')
        train, train_labels, _ = split(args.bundle, args.task, 'train')
        test, test_labels, _ = split(args.bundle, args.task, 'test')
        if not train or not test or train_labels != test_labels:
            raise ValueError('Invalid training or test bundle')
        print(json.dumps({'event':'inputs_verified','train_count':len(train),'test_count':len(test)}), flush=True)
        return
    random.seed(42)
    torch.manual_seed(42)
    started = time.time()
    out = args.output / args.task
    out.mkdir(parents=True, exist_ok=True)
    train, labels, train_hash = split(args.bundle, args.task, 'train')
    test, test_labels, test_hash = split(args.bundle, args.task, 'test')
    if labels != test_labels:
        raise ValueError('Training and test label definitions differ')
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
    # Job Command의 출력 주소가 우선이다. Job 환경에 정의한 변수도 사용할 수 있다.
    # 예: SAT_CHECKPOINT_URI=<버킷>/checkpoints/<실행 이름>
    # 예: SAT_OUTPUT_URI=<버킷>/results/<실행 이름>
    checkpoint_uri = args.checkpoint_uri
    output_uri = args.output_uri
    if checkpoint_uri and output_uri and checkpoint_uri.rstrip('/') == output_uri.rstrip('/'):
        raise ValueError('Checkpoint and result Object Storage prefixes must differ')
    recipe = ('qlora-r16-language-linear-bf16-lr1e-4-warmup3pct-accum4-v1' if quality_run
              else 'qlora-r8-bf16-lr2e-4-batch1-accum4-v1')
    quality_fingerprint = {'epochs': args.epochs, 'test_sha256': test_hash} if quality_run else {}
    if tuning:
        recipe = f'qlora-r{rank}-language-linear-bf16-warmup3pct-accum4-tunable-v1'
        quality_fingerprint.update(learning_rate=learning_rate, lora_dropout=lora_dropout,
                                   weight_decay=weight_decay)
        if args.neftune_noise_alpha is not None:
            quality_fingerprint['neftune_noise_alpha'] = args.neftune_noise_alpha
    # 다른 모델·훈련 데이터·설정으로 만든 체크포인트를 이어서 학습하는 일을 방지한다.
    fingerprint = training_fingerprint(model='google/gemma-4-E2B-it', task=args.task,
        train_sha256=train_hash, train_count=len(train), steps=args.steps,
        recipe=recipe, **quality_fingerprint)
    checkpoint, store = prepare_resume(out / 'checkpoints', checkpoint_uri, fingerprint)
    if checkpoint:
        print(json.dumps({'resuming_from': checkpoint.name, 'source': 's3' if store else 'local'}), flush=True)
    processor = load_processor(args.model)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # /model에서 기반 모델을 4비트로 불러오고, 어댑터를 붙이기 전에 기준 점수를 기록한다.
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
    # 기반 가중치를 고정하고 언어 모델의 지정 계층에 붙인 LoRA 어댑터를 학습한다.
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=lora_dropout,
                                            target_modules=targets, task_type='CAUSAL_LM'))
    model.config.get_text_config().use_cache = False
    # 한 건씩 처리해 그래디언트를 네 번 모아 한 번 업데이트한다.
    # 채택 Job에서는 2,100건을 두 번 순회해 1,050번 업데이트했다.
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
    # 학습 전과 같은 test 목록으로 평가하고, 예측 세부 결과와 전후 지표를 보존한다.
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


EDUCATION_BUCKET_URI = '/'.join(DEFAULTS['INPUT_URI'].split('/', 3)[:3])
YNAT_STORAGE_DEFAULTS = {
    'S3_ENDPOINT_URL': DEFAULTS['S3_ENDPOINT_URL'],
    'SAT_S3_REGION': DEFAULTS['AWS_DEFAULT_REGION'],
    'SAT_MODEL_URI': f'{EDUCATION_BUCKET_URI}/gemma4-support/inputs/v1/model',
    'SAT_BUNDLE_URI': f'{EDUCATION_BUCKET_URI}/ynat/inputs/v1',
    'SAT_OUTPUT_URI': f'{EDUCATION_BUCKET_URI}/ynat/runs',
    'SAT_CHECKPOINT_URI': f'{EDUCATION_BUCKET_URI}/ynat/checkpoints',
}

STORAGE_URIS = {
    'model_uri': 'SAT_MODEL_URI',
    'bundle_uri': 'SAT_BUNDLE_URI',
    'output_uri': 'SAT_OUTPUT_URI',
    'checkpoint_uri': 'SAT_CHECKPOINT_URI',
}


def resolve_storage(args, use_defaults):
    # 명령이나 Job 환경에서 선택한 별도 서비스에는 교육용 버킷을 자동으로 섞지 않는다.
    explicit_manifest = bool(args.input_uri)
    separate_inputs = args.model_uri or args.bundle_uri or os.environ.get('SAT_MODEL_URI') or os.environ.get('SAT_BUNDLE_URI')
    if not args.input_uri and use_defaults and not separate_inputs:
        args.input_uri = os.environ.get('INPUT_URI')
    endpoint = args.s3_endpoint_url or os.environ.get('S3_ENDPOINT_URL')
    use_defaults = use_defaults and endpoint in (None, '', YNAT_STORAGE_DEFAULTS['S3_ENDPOINT_URL'])
    if use_defaults:
        endpoint = endpoint or YNAT_STORAGE_DEFAULTS['S3_ENDPOINT_URL']
    args.s3_endpoint_url = endpoint
    args.s3_region = args.s3_region or os.environ.get('SAT_S3_REGION') or (
        YNAT_STORAGE_DEFAULTS['SAT_S3_REGION'] if endpoint == YNAT_STORAGE_DEFAULTS['S3_ENDPOINT_URL'] else None
    )
    run_id = uuid4().hex if use_defaults else None
    for name, env_name in STORAGE_URIS.items():
        value = getattr(args, name)
        if not explicit_manifest or name not in ('model_uri', 'bundle_uri'):
            value = value or os.environ.get(env_name)
        if not value and use_defaults and (not args.input_uri or name in ('output_uri', 'checkpoint_uri')):
            value = YNAT_STORAGE_DEFAULTS[env_name]
            if name in ('output_uri', 'checkpoint_uri'):
                value = f'{value}/{run_id}'
        setattr(args, name, value)


def main():
    # 원격 입력을 쓰는 Job만 임시 폴더를 만들고, 학습과 평가가 끝날 때 정리한다.
    with ExitStack() as stack:
        run(stack)


def preflight(assets):
    # 실제 입력 파일과 오프라인 프로세서로 질문/정답 변환을 검사한다.
    # 전체 모델의 GPU 학습 검증은 Training Job에서 수행한다.
    train_rows, labels, _ = split(assets / 'bundle', 'text', 'train')
    test_rows, test_labels, _ = split(assets / 'bundle', 'text', 'test')
    if not train_rows or not test_rows or labels != test_labels:
        raise ValueError('Training and test inputs must be nonempty with identical labels')
    for row in train_rows + test_rows:
        if not isinstance(row.get('title'), str) or not row['title'].strip():
            raise ValueError('Every YNAT row must contain a nonempty title')
        if not isinstance(row.get('label'), int) or not 0 <= row['label'] < len(labels):
            raise ValueError('YNAT label is outside the configured classes')
    processor = load_processor(assets / 'model')
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    batch = collate(processor, 'text', labels)([train_rows[0]])
    if not torch.any(batch['labels'] != -100):
        raise ValueError('No answer tokens are available for training')
    print(json.dumps({'check': 'ynat-inputs-and-tokenization',
                      'train_count': len(train_rows), 'test_count': len(test_rows),
                      'labels': labels}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
