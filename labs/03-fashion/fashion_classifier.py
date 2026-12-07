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
