#!/usr/bin/env python3
"""Run a Fashion image training job with mounted or Object Storage inputs."""
import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from checkpointing import S3CheckpointCallback, prepare_resume, training_fingerprint
from settings import configure_storage, s3_client, storage_uri
from storage import download_input_tree, upload_results
from transformers import (AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig,
    Gemma4AudioFeatureExtractor, Gemma4ImageProcessor, Gemma4VideoProcessor, Gemma4Processor,
    Trainer, TrainingArguments)


def split(root, task, name):
    directory = root / task
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / (name + ('.jsonl' if task == 'text' else '.npz'))
    # 배포 번들의 manifest에서 분할 파일과 레이블의 기준을 읽는다.
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != manifest['files'][name]['sha256']:
        raise ValueError(f'Bundle checksum does not match: {path.name}')
    if task == 'text':
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        labels = manifest['labels']
    else:
        with np.load(path, allow_pickle=False) as data:
            images, targets = data['images'], data['labels']
        if images.ndim != 3 or targets.ndim != 1 or len(images) != len(targets):
            raise ValueError(f'Expected paired grayscale images and labels: {path.name}')
        rows = [{'id': name + '-' + str(i), 'image': image, 'label': int(target)}
                for i, (image, target) in enumerate(zip(images, targets))]
        labels = manifest['labels_ko']
    if len(rows) != manifest['files'][name]['count'] or not rows:
        raise ValueError(f'Bundle count does not match: {path.name}')
    if not labels or any(not 0 <= row['label'] < len(labels) for row in rows):
        raise ValueError(f'Unknown class in bundle: {path.name}')
    return rows, labels, digest


def balanced_subset(rows, class_count, limit):
    # 기존 실습과 같은 선택 순서로, 클래스마다 한 장씩 번갈아 가져온다.
    buckets = [deque() for _ in range(class_count)]
    for row in rows:
        buckets[row['label']].append(row)
    selected = []
    while len(selected) < min(limit, len(rows)):
        added = False
        for bucket in buckets:
            if bucket and len(selected) < limit:
                selected.append(bucket.popleft())
                added = True
        if not added:
            break
    return selected


def picture(row):
    # Gemma 경로에서 흑백 의류 배열을 이미지 프로세서의 RGB 입력 형식으로 바꾼다.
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
        # 이미지와 질문 프롬프트의 토큰은 가리고, 정답 문자열에만 손실을 계산한다.
        target = ids.clone()
        target[:len(prompt_ids)] = -100
        assert torch.any(target != -100)
        batch['labels'] = target.unsqueeze(0)
        return batch
    return inner


def evaluate(model, processor, rows, task, labels, destination):
    gold, pred, details = [], [], []
    model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            prompt = processor.apply_chat_template(messages(row, task, labels), tokenize=False, add_generation_prompt=True)
            images = [picture(row)] if task == 'image' else None
            batch = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
            result = model.generate(**batch, max_new_tokens=24, do_sample=False, disable_compile=True,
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
    # 오프라인 모델은 이미지·오디오·영상 처리 설정을 processor_config.json에 함께 담고 있다.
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


def prepare_inputs(args, stack):
    model_uri = storage_uri(args.model_uri, 'SAT_MODEL_URI') if args.recipe == 'gemma' else None
    bundle_uri = storage_uri(args.bundle_uri, 'SAT_BUNDLE_URI')
    if not model_uri and not bundle_uri:
        return
    # 모델과 번들은 전용 임시 폴더에서 완전히 다운로드한 뒤 읽는다.
    work = args.scratch_dir or Path(os.environ.get('TMPDIR') or args.output)
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='fashion-inputs-', dir=work)))
    client = s3_client()
    if model_uri:
        args.model = download_input_tree(model_uri, scratch / 'model', client)
    if bundle_uri:
        args.bundle = scratch / 'bundle'
        download_input_tree(bundle_uri.rstrip('/') + '/' + args.task, args.bundle / args.task, client)
    print(json.dumps({'event': 'input_preparation', 'model': 'remote' if model_uri else 'local',
                      'bundle': 'remote' if bundle_uri else 'local'}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['text', 'image'], required=True)
    parser.add_argument('--recipe', choices=['gemma', 'cnn'], default='gemma')
    parser.add_argument('--bundle', type=Path, default=Path('/bundle'))
    parser.add_argument('--model', type=Path, default=Path('/model'))
    parser.add_argument('--output', type=Path, default=Path('/output'))
    parser.add_argument('--bundle-uri')
    parser.add_argument('--model-uri')
    parser.add_argument('--s3-endpoint-url')
    parser.add_argument('--s3-region')
    parser.add_argument('--scratch-dir', type=Path)
    parser.add_argument('--prepare-inputs-only', action='store_true')
    parser.add_argument('--show-config', action='store_true')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--train-count', type=int)
    parser.add_argument('--eval-count', type=int)
    parser.add_argument('--checkpoint-steps', type=int)
    parser.add_argument('--checkpoint-uri')
    parser.add_argument('--output-uri')
    args = parser.parse_args()
    for name in ('steps', 'epochs', 'train_count', 'eval_count', 'checkpoint_steps'):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.recipe == 'cnn':
        if (args.task != 'image' or args.steps is not None or args.model_uri or
                args.checkpoint_steps is not None or args.checkpoint_uri):
            parser.error('CNN accepts image data, --epochs and --output-uri')
        args.epochs = args.epochs or 36
    else:
        if args.epochs is not None:
            parser.error('--epochs is for the CNN recipe')
        args.steps = args.steps or 80
        args.train_count = args.train_count or 700
        args.eval_count = args.eval_count or 50
        args.checkpoint_steps = args.checkpoint_steps or 20
    print(json.dumps({'event': 'training_configuration', 'task': args.task, 'recipe': args.recipe,
                      'steps': args.steps, 'epochs': args.epochs, 'train_count': args.train_count,
                      'eval_count': args.eval_count, 'checkpoint_steps': args.checkpoint_steps}), flush=True)
    if args.show_config:
        return
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('The lab uses one process and one GPU')
    configure_storage(args.s3_endpoint_url, args.s3_region)
    with ExitStack() as stack:
        prepare_inputs(args, stack)
        if args.prepare_inputs_only:
            partitions = ['train', 'test'] + (['val'] if args.recipe == 'cnn' else [])
            counts = {name: len(split(args.bundle, args.task, name)[0]) for name in partitions}
            if args.recipe == 'gemma':
                load_processor(args.model)
                if not (args.model / 'config.json').is_file() or not any(args.model.glob('*.safetensors')):
                    raise ValueError('Gemma model configuration or weights are missing')
            print(json.dumps({'event': 'inputs_verified', 'counts': counts}), flush=True)
        elif args.recipe == 'cnn':
            datasets = {name: split(args.bundle, 'image', name) for name in ('train', 'val', 'test')}
            train_classifier(args, datasets, balanced_subset)
        else:
            train_gemma(args)


def train_gemma(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Gemma needs a BF16-capable CUDA GPU')
    random.seed(42)
    torch.manual_seed(42)
    started = time.time()
    out = args.output / args.task
    out.mkdir(parents=True, exist_ok=True)
    train, labels, train_hash = split(args.bundle, args.task, 'train')
    test, test_labels, test_hash = split(args.bundle, args.task, 'test')
    if labels != test_labels:
        raise ValueError('Training and evaluation label order differs')
    if args.task == 'image':
        train = balanced_subset(train, len(labels), args.train_count)
        test = balanced_subset(test, len(labels), args.eval_count)
    else:
        train, test = train[:args.train_count], test[:args.eval_count]
    checkpoint_uri = storage_uri(args.checkpoint_uri, 'SAT_CHECKPOINT_URI')
    output_uri = storage_uri(args.output_uri, 'SAT_OUTPUT_URI')
    if checkpoint_uri and output_uri and checkpoint_uri.rstrip('/') == output_uri.rstrip('/'):
        raise ValueError('Checkpoint and result Object Storage prefixes must differ')
    fingerprint = training_fingerprint(model='google/gemma-4-E2B-it', task=args.task,
        train_sha256=train_hash, train_count=len(train), steps=args.steps,
        recipe='qlora-r8-bf16-lr2e-4-batch1-accum4-v1')
    # 재개할 체크포인트는 데이터와 실행 설정의 지문이 일치할 때만 사용한다.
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
    # 사전·사후 평가는 같은 테스트 행을 사용한다.
    print('SAT_PHASE baseline_eval', flush=True)
    before = evaluate(model, processor, test, args.task, labels, out / 'before.json')
    # 기존 실습은 Gemma의 기본 가중치를 동결하고 언어 어텐션에 작은 LoRA 어댑터를 학습한다.
    model = prepare_model_for_kbit_training(model)
    targets = [name for name, layer in model.named_modules()
               if 'language_model' in name and name.endswith(('q_proj', 'v_proj'))
               and isinstance(layer, torch.nn.Linear)]
    if not targets:
        raise ValueError('Gemma language attention projections not found')
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                            target_modules=targets, task_type='CAUSAL_LM'))
    model.config.get_text_config().use_cache = False
    trainer = Trainer(model=model, train_dataset=Rows(train),
        data_collator=collate(processor, args.task, labels),
        args=TrainingArguments(output_dir=str(out / 'checkpoints'), max_steps=args.steps,
            per_device_train_batch_size=1, gradient_accumulation_steps=4, learning_rate=2e-4,
            bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False}, logging_steps=5,
            save_strategy='steps', save_steps=min(args.checkpoint_steps, args.steps),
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
        'steps': args.steps, 'train_count': len(train), 'test_count': len(test),
        'train_sha256': train_hash, 'test_sha256': test_hash,
        'before': before, 'after': after, 'accuracy_delta_pp': 100 * (after['accuracy'] - before['accuracy']),
        'gpu': torch.cuda.get_device_name(0), 'elapsed_seconds': time.time() - started,
        'resumed_from_step': int(checkpoint.name.rsplit('-', 1)[1]) if checkpoint else None,
        'checkpoint_uri': checkpoint_uri, 'output_uri': output_uri}
    (out / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # 결과를 완성한 뒤 GPU 작업 폴더에서 Object Storage로 복사한다.
    if output_uri:
        uploaded = upload_results(output_uri, out)
        print(json.dumps({'result_files_uploaded': len(uploaded), 'output_uri': output_uri}), flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


"""Train a supervised classifier on the Fashion bundle's grayscale images."""
import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from settings import storage_uri
from storage import upload_results


MODEL_CONFIGS = ((32, 42), (48, 314), (64, 2718))


def make_model(class_count, width=32):
    # 합성곱은 옷의 윤곽을 읽고, 풀링은 위치가 조금 달라져도 같은 특징을 잡는다.
    def block(source, target):
        return [
            nn.Conv2d(source, target, 3, padding=1, bias=False),
            nn.BatchNorm2d(target),
            nn.GELU(),
            nn.Conv2d(target, target, 3, padding=1, bias=False),
            nn.BatchNorm2d(target),
            nn.GELU(),
            nn.MaxPool2d(2),
        ]

    return nn.Sequential(
        *block(1, width),
        *block(width, width * 2),
        *block(width * 2, width * 3),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(width * 12, class_count),
    )


def loader(rows, *, shuffle=False, batch_size=128, pin_memory=False):
    images = np.stack([row['image'] for row in rows])
    if images.ndim != 3 or images.dtype != np.uint8 or min(images.shape[-2:]) < 8:
        raise ValueError('Expected grayscale uint8 images of at least 8 by 8 pixels')
    targets = torch.tensor([row['label'] for row in rows], dtype=torch.long)
    pixels = torch.from_numpy(images).unsqueeze(1)
    return DataLoader(TensorDataset(pixels, targets), batch_size=batch_size,
                      shuffle=shuffle, pin_memory=pin_memory)


def normalize(images, device):
    return images.to(device, non_blocking=True).float().div_(127.5).sub_(1)


def augment(images):
    # 뒤집기와 작은 회전·크기·위치 변화는 학습 이미지의 윤곽을 조금씩 바꾼다.
    count = len(images)
    rng = torch.rand((count, 4), device=images.device)
    angle = (rng[:, 0] - 0.5) * math.radians(18)
    scale = 0.9 + 0.2 * rng[:, 1]
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    flip = 1 - 2 * torch.randint(0, 2, (count,), device=images.device)
    matrix = torch.stack((flip * cosine, -sine, rng[:, 2] * 0.16 - 0.08,
                          flip * sine, cosine, rng[:, 3] * 0.16 - 0.08), dim=1).reshape(count, 2, 3)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images + 1, grid, align_corners=False) - 1


@torch.inference_mode()
def predict_scores(model, batches, device):
    model.eval()
    scores = []
    for images, _ in batches:
        images = normalize(images, device)
        # 원본과 좌우 반전 이미지의 클래스 확률을 평균한다.
        normal = model(images).softmax(dim=1)
        mirrored = model(images.flip((-1,))).softmax(dim=1)
        scores.append(((normal + mirrored) / 2).cpu())
    return torch.cat(scores)


def predict_members(classes, members, batches, device, *, trained):
    scores = []
    for member in members:
        torch.manual_seed(member['seed'])
        model = make_model(classes, member['width']).to(device)
        if trained:
            model.load_state_dict(member['weights'])
        scores.append(predict_scores(model, batches, device))
    # 각 모델의 확률을 같은 비중으로 합쳐 최종 레이블을 고른다.
    return torch.stack(scores).mean(0).argmax(1).tolist()


def metrics(rows, predictions, labels):
    gold = [row['label'] for row in rows]
    correct = sum(truth == prediction for truth, prediction in zip(gold, predictions, strict=True))
    return {'count': len(rows), 'correct': correct, 'accuracy': correct / len(rows),
            'macro_f1': f1_score(gold, predictions, labels=range(len(labels)),
                                average='macro', zero_division=0), 'valid_label_rate': 1.0}


def write_predictions(path, rows, predictions, labels):
    score = metrics(rows, predictions, labels)
    details = [{'id': row['id'], 'input': '[image]', 'label': labels[row['label']],
                'prediction': labels[value]}
               for row, value in zip(rows, predictions, strict=True)]
    path.write_text(json.dumps({'metrics': score, 'predictions': details}, ensure_ascii=False, indent=2))
    return score


def fit_member(width, seed, epochs, train_rows, val_rows, labels, device):
    torch.manual_seed(seed)
    model = make_model(len(labels), width).to(device)
    train_batches = loader(train_rows, shuffle=True, pin_memory=True)
    val_batches = loader(val_rows, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    history = []
    best_key = (-1, -1)
    best_epoch = 0
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        for images, targets in train_batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(normalize(images, device)))
            loss = F.cross_entropy(logits, targets.to(device, non_blocking=True), label_smoothing=0.035)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(images)
        scheduler.step()
        validation = metrics(val_rows, predict_scores(model, val_batches, device).argmax(1).tolist(), labels)
        record = {'seed': seed, 'width': width, 'epoch': epoch, 'loss': epoch_loss.item() / len(train_rows), 'validation': validation}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        # 선택 기준은 검증 정확도와 Macro F1이다. 보존 테스트 점수로 에폭을 고르지 않는다.
        key = (validation['accuracy'], validation['macro_f1'])
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    return {'seed': seed, 'width': width, 'best_epoch': best_epoch, 'weights': best_weights,
            'history': history, 'steps': len(train_batches) * epochs}


def train_classifier(args, datasets, balanced_subset):
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('The Fashion training job requires a CUDA GPU')
    device = torch.device('cuda:0')
    train_rows, labels, train_hash = datasets['train']
    val_rows, val_labels, val_hash = datasets['val']
    test_rows, test_labels, test_hash = datasets['test']
    if labels != val_labels or labels != test_labels:
        raise ValueError('Fashion partitions have different class names or order')
    if args.train_count is not None:
        train_rows = balanced_subset(train_rows, len(labels), args.train_count)
    if args.eval_count is not None:
        test_rows = balanced_subset(test_rows, len(labels), args.eval_count)
    course_rows = balanced_subset(datasets['test'][0], len(labels), 100)
    work = args.output / 'image'
    work.mkdir(parents=True, exist_ok=True)
    output_uri = storage_uri(args.output_uri, 'SAT_OUTPUT_URI')

    print('SAT_PHASE training', flush=True)
    members = [fit_member(width, seed, args.epochs, train_rows, val_rows, labels, device)
               for width, seed in MODEL_CONFIGS]
    print('SAT_PHASE final_eval', flush=True)

    def evaluate_split(rows, filename_prefix):
        batches = loader(rows, pin_memory=True)
        initial = predict_members(len(labels), members, batches, device, trained=False)
        trained = predict_members(len(labels), members, batches, device, trained=True)
        before = write_predictions(work / f'{filename_prefix}before.json', rows, initial, labels)
        after = write_predictions(work / f'{filename_prefix}after.json', rows, trained, labels)
        return before, after

    before, after = evaluate_split(test_rows, '')
    course_before, course_after = evaluate_split(course_rows, 'course-')
    checkpoint = [{key: member[key] for key in ('width', 'seed', 'best_epoch', 'weights')}
                  for member in members]
    torch.save({'members': checkpoint, 'labels_ko': labels}, work / 'model.pt')
    (work / 'training-log.json').write_text(json.dumps([member['history'] for member in members],
                                                       ensure_ascii=False, indent=2))
    summary = {'task': 'image', 'model': 'fashion-cnn', 'method': 'supervised-image-classification',
               'epochs': args.epochs, 'best_epochs': [member['best_epoch'] for member in members],
               'steps': sum(member['steps'] for member in members),
               'train_count': len(train_rows), 'validation_count': len(val_rows), 'test_count': len(test_rows),
               'train_sha256': train_hash, 'validation_sha256': val_hash, 'test_sha256': test_hash,
               'before': before, 'after': after, 'course_before': course_before, 'course_after': course_after,
               'accuracy_delta_pp': 100 * (after['accuracy'] - before['accuracy']),
               'gpu': torch.cuda.get_device_name(0), 'elapsed_seconds': time.monotonic() - started,
               'output_uri': output_uri}
    (work / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if output_uri:
        uploaded = upload_results(output_uri, work)
        print(json.dumps({'result_files_uploaded': len(uploaded)}), flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def preflight(assets):
    datasets = {name: split(assets / 'bundle', 'image', name) for name in ('train', 'val', 'test')}
    labels = datasets['train'][1]
    if any(data[1] != labels for data in datasets.values()):
        raise ValueError('Fashion partitions have different labels')
    torch.manual_seed(42)
    model = make_model(len(labels))
    batches = loader(datasets['train'][0][:2], batch_size=2)
    images, targets = next(iter(batches))
    loss = F.cross_entropy(model(normalize(images, 'cpu')), targets)
    loss.backward()
    if not torch.isfinite(loss):
        raise ValueError('Fashion CPU forward/backward produced nonfinite loss')
    print(json.dumps({'check': 'fashion-inputs-and-cpu-backward',
                      'counts': {name: len(data[0]) for name, data in datasets.items()}}), flush=True)


if __name__ == '__main__':
    main()
