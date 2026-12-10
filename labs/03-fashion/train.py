#!/usr/bin/env python3
"""Run a Fashion image training job with mounted or Object Storage inputs."""
import argparse
from collections import deque
import math
import shutil
import torch.nn.functional as F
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
from settings import configure_storage, s3_client, storage_uri
from storage import download_input_tree, upload_results
from transformers import (
    AutoModelForMultimodalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma4AudioFeatureExtractor,
    Gemma4ImageProcessor,
    Gemma4VideoProcessor,
    Gemma4Processor,
)


def split(root, task, name):
    directory = root / task
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / (name + (".jsonl" if task == "text" else ".npz"))
    # 배포 번들의 manifest에서 분할 파일과 레이블의 기준을 읽는다.
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != manifest["files"][name]["sha256"]:
        raise ValueError(f"Bundle checksum does not match: {path.name}")
    if task == "text":
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        labels = manifest["labels"]
    else:
        with np.load(path, allow_pickle=False) as data:
            images, targets = data["images"], data["labels"]
        if images.ndim != 3 or targets.ndim != 1 or len(images) != len(targets):
            raise ValueError(
                f"Expected paired grayscale images and labels: {path.name}"
            )
        rows = [
            {"id": name + "-" + str(i), "image": image, "label": int(target)}
            for i, (image, target) in enumerate(zip(images, targets))
        ]
        labels = manifest["labels_ko"]
    if len(rows) != manifest["files"][name]["count"] or not rows:
        raise ValueError(f"Bundle count does not match: {path.name}")
    if not labels or any(not 0 <= row["label"] < len(labels) for row in rows):
        raise ValueError(f"Unknown class in bundle: {path.name}")
    return rows, labels, digest


def balanced_subset(rows, class_count, limit):
    # 기존 실습과 같은 선택 순서로, 클래스마다 한 장씩 번갈아 가져온다.
    buckets = [deque() for _ in range(class_count)]
    for row in rows:
        buckets[row["label"]].append(row)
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
    # Gemma의 사전 학습 비전 입력인 3채널 형식에 맞춰 흑백 밝기 값을 R·G·B에 복제한다.
    # 색상 정보를 추가하지 않으며, 28×28 원본의 크기·패치 처리는 Gemma 프로세서에 맡긴다.
    return Image.fromarray(row["image"]).convert("RGB")


def load_processor(model_dir):
    # 오프라인 모델은 이미지·오디오·영상 처리 설정을 processor_config.json에 함께 담고 있다.
    config = json.loads((model_dir / "processor_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(**config["feature_extractor"]),
        image_processor=Gemma4ImageProcessor(**config["image_processor"]),
        video_processor=Gemma4VideoProcessor(**config["video_processor"]),
        tokenizer=tokenizer,
        chat_template=(model_dir / "chat_template.jinja").read_text(),
        image_seq_length=config["image_seq_length"],
        audio_seq_length=config["audio_seq_length"],
        audio_ms_per_token=config["audio_ms_per_token"],
    )


def build_batch(processor, rows, labels):
    # 열 가지 의류 이름과 숫자 코드를 연결하고, 이미지에 맞는 숫자 하나를 답하게 한다.
    mapping = "; ".join(f"{i}={name}" for i, name in enumerate(labels))
    query = (
        "Classify this Fashion-MNIST clothing image. "
        + mapping
        + ". Answer with exactly one digit (0-9), no explanation."
    )
    prompts, pictures = [], []
    for row in rows:
        image = picture(row)
        turns = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query},
                ],
            }
        ]
        prompts.append(
            processor.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True
            )
        )
        pictures.append([image])
    return processor(text=prompts, images=pictures, padding=True, return_tensors="pt")


def class_scores(model, processor, rows, labels, digit_ids):
    # Gemma의 다음 토큰 점수 중 유효한 숫자 0~9의 점수로 의류 종류를 판정한다.
    # 테스트 정답은 모델 입력에 넣지 않으며 학습과 평가에 같은 판정 규칙을 적용한다.
    batch = build_batch(processor, rows, labels).to("cuda")
    output = model(**batch, logits_to_keep=1, use_cache=False)
    return output.logits[:, -1, digit_ids].float()


def evaluate_classes(
    model, processor, rows, labels, digit_ids, destination, batch_size
):
    model.eval()
    predictions, details, gold = [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows), batch_size):
            part = rows[start : start + batch_size]
            pred = (
                class_scores(model, processor, part, labels, digit_ids)
                .argmax(-1)
                .cpu()
                .tolist()
            )
            for row, value in zip(part, pred, strict=True):
                gold.append(row["label"])
                predictions.append(value)
                details.append(
                    {
                        "id": row["id"],
                        "input": "[image]",
                        "label": labels[row["label"]],
                        "prediction": labels[value],
                        "raw_output": str(value),
                    }
                )
            if start % 200 == 0:
                print(
                    json.dumps(
                        {
                            "phase": destination.stem,
                            "evaluated": min(start + batch_size, len(rows)),
                            "total": len(rows),
                        }
                    ),
                    flush=True,
                )
    metrics = {
        "count": len(rows),
        "correct": sum(a == b for a, b in zip(gold, predictions)),
        "accuracy": accuracy_score(gold, predictions),
        "macro_f1": f1_score(
            gold,
            predictions,
            labels=range(len(labels)),
            average="macro",
            zero_division=0,
        ),
        "valid_label_rate": 1.0,
    }
    destination.write_text(
        json.dumps(
            {"metrics": metrics, "predictions": details}, ensure_ascii=False, indent=2
        )
    )
    print(json.dumps({"evaluation": destination.stem, **metrics}), flush=True)
    return metrics


def sync_results(out, output_uri):
    if output_uri:
        upload_results(output_uri, out)


def run(args, stack):
    # 1. 로컬 또는 Object Storage의 모델·입력을 준비하고 무결성을 확인한다.
    configure_storage(args.s3_endpoint_url, args.s3_region)
    for attribute, env_name in [
        ("model", "SAT_MODEL_URI"),
        ("bundle", "SAT_BUNDLE_URI"),
    ]:
        uri = storage_uri(getattr(args, attribute + "_uri"), env_name)
        if uri:
            destination = (
                Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix="sat-" + attribute + "-",
                            dir=args.scratch_dir or args.output,
                        )
                    )
                )
                / attribute
            )
            if attribute == "bundle":
                download_input_tree(
                    uri.rstrip("/") + "/image", destination / "image", s3_client()
                )
            else:
                download_input_tree(uri, destination, s3_client())
            setattr(args, attribute, destination)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Gemma image fine-tuning requires a BF16-capable GPU")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    started = time.time()
    out = args.output / "image"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.output / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    checkpoint_uri = storage_uri(args.checkpoint_uri, "SAT_CHECKPOINT_URI")
    if checkpoint_uri and checkpoint_uri.rstrip("/") == (
        storage_uri(args.output_uri, "SAT_OUTPUT_URI") or ""
    ).rstrip("/"):
        raise ValueError("Checkpoint and result prefixes must differ")
    output_uri = storage_uri(args.output_uri, "SAT_OUTPUT_URI")
    # 2. 학습·검증·테스트를 분리하고, 검증 점수로만 최적 가중치를 선택한다.
    train, labels, train_hash = split(args.bundle, "image", "train")
    val, val_labels, val_hash = split(args.bundle, "image", "val")
    test, test_labels, test_hash = split(args.bundle, "image", "test")
    assert labels == val_labels == test_labels
    train = balanced_subset(train, len(labels), args.train_count)
    if args.eval_count < len(test):
        test = balanced_subset(test, len(labels), args.eval_count)
    if args.val_count < len(val):
        val = balanced_subset(val, len(labels), args.val_count)
    config = vars(args).copy()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    config.update(
        {
            "model_id": "google/gemma-4-E2B-it",
            "train_count": len(train),
            "validation_count": len(val),
            "test_count": len(test),
            "train_sha256": train_hash,
            "validation_sha256": val_hash,
            "test_sha256": test_hash,
            "prediction_rule": "next-token logits restricted to digit tokens 0-9; mapped to labels",
            "selection_split": "validation",
            "labels": labels,
        }
    )
    (out / "training-configuration.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps({"event": "training_configuration", **config}, ensure_ascii=False),
        flush=True,
    )
    # 3. Gemma 4와 이미지 프로세서를 준비하고 기반 모델의 테스트 예측을 보관한다.
    processor = load_processor(args.model)
    processor.image_processor.max_soft_tokens = args.image_tokens
    processor.image_processor.image_seq_length = args.image_tokens
    processor.image_seq_length = args.image_tokens
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    digit_ids = []
    for i in range(10):
        ids = processor.tokenizer.encode(str(i), add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Class digit must be exactly one token: {i}, {ids}")
        digit_ids.append(ids[0])
    # 실제 처리 텐서를 기록해 전처리 이유와 적용 결과를 함께 확인한다.
    sample = build_batch(processor, test[:1], labels)
    raw_image = test[0]["image"]
    rgb_image = np.asarray(picture(test[0]))
    assert all(
        np.array_equal(rgb_image[:, :, channel], raw_image) for channel in range(3)
    )
    preprocessing = {
        "source_shape": list(raw_image.shape),
        "source_mode": "L",
        "converted_mode": "RGB",
        "rgb_reason": "Repeat grayscale luminance into 3 channels expected by the pretrained Gemma vision encoder; no new color information.",
        "manual_resize": False,
        "image_tokens": args.image_tokens,
        "processor_rescale_factor": processor.image_processor.rescale_factor,
        "tensors": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in sample.items()
            if hasattr(value, "shape")
        },
    }
    (out / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2))
    print(json.dumps({"event": "preprocessing", **preprocessing}), flush=True)
    del sample
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        local_files_only=True,
        use_kernels=False,
        dtype=torch.bfloat16,
        quantization_config=quant,
        device_map="cuda:0",
        attn_implementation="eager",
    )
    # 오디오 하위 모델은 기본 eager 연산을 유지한다. 지원되는 비전·언어 계층만 SDPA로 전환한다.
    # 전환을 지원하지 않으면 전체를 검증된 기본 연산으로 되돌려 학습을 계속한다.
    try:
        model.set_attn_implementation(
            {
                "": "eager",
                "text_config": "sdpa",
                "vision_config": "sdpa",
                "audio_config": "eager",
            }
        )
    except ValueError:
        model.set_attn_implementation("eager")
    config["attention_backends"] = {
        name: getattr(model.config, name)._attn_implementation
        for name in ("text_config", "vision_config", "audio_config")
        if getattr(model.config, name, None) is not None
    }
    print(
        json.dumps({"event": "attention_backends", **config["attention_backends"]}),
        flush=True,
    )
    print("SAT_PHASE baseline_eval", flush=True)
    before = evaluate_classes(
        model, processor, test, labels, digit_ids, out / "before.json", args.batch_size
    )
    # 4. 기반 가중치는 고정하고 이미지·언어 변환 계층에 LoRA 어댑터를 연결한다.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    targets = [
        name
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
        and ("language_model" in name or "vision_tower" in name)
        and name.removesuffix(".linear").endswith(
            (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        )
    ]
    if not targets:
        raise ValueError("Gemma LoRA target layers were not found")
    (out / "lora-targets.json").write_text(json.dumps(targets, indent=2))
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    model.config.get_text_config().use_cache = False
    model.print_trainable_parameters()
    parameters = [p for p in model.parameters() if p.requires_grad]
    # 학습 자료의 한 배치로 역전파 메모리를 검사한다. 가중치는 갱신하지 않는다.
    # 메모리가 부족하면 물리 배치를 줄이고 누적 횟수를 늘려 유효 배치 크기를 유지한다.
    import gc

    model.train()
    while True:
        probe_scores = probe_loss = None
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probe_rows = train[: args.batch_size]
                probe_scores = class_scores(
                    model, processor, probe_rows, labels, digit_ids
                )
                probe_loss = F.cross_entropy(
                    probe_scores,
                    torch.tensor([row["label"] for row in probe_rows], device="cuda"),
                )
            probe_loss.backward()
            model.zero_grad(set_to_none=True)
            del probe_scores, probe_loss
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            probe_scores = probe_loss = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.batch_size == 1:
                raise
            previous_batch = args.batch_size
            args.batch_size = max(1, previous_batch // 2)
            args.accumulation_steps *= previous_batch // args.batch_size
            print(
                json.dumps(
                    {
                        "event": "memory_batch_adjustment",
                        "batch_size": args.batch_size,
                        "accumulation_steps": args.accumulation_steps,
                    }
                ),
                flush=True,
            )
    config.update(
        {"batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps}
    )
    (out / "training-configuration.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2)
    )
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    per_epoch = math.ceil(len(train) / (args.batch_size * args.accumulation_steps))
    total_steps = min(args.steps or args.epochs * per_epoch, args.epochs * per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / max(1, args.warmup_steps), 1.0)
        * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step / total_steps, 1.0)))),
    )
    deadline = min(
        float(os.environ.get("SAT_TRAIN_DEADLINE_EPOCH", "inf")),
        (
            started + args.max_train_seconds
            if args.max_train_seconds is not None
            else float("inf")
        ),
    )
    history = []
    best = (-1.0, -1.0)
    best_step = 0
    best_metrics = None
    step = 0
    stop = False
    # 5. 정답 숫자의 교차 엔트로피로 LoRA를 학습하고 검증 점수로 최적 가중치를 보관한다.
    print("SAT_PHASE training", flush=True)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        micro = 0
        loss_sum = 0.0
        model.train()
        for start in range(0, len(order), args.batch_size):
            part = [train[i] for i in order[start : start + args.batch_size]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = class_scores(model, processor, part, labels, digit_ids)
                targets_tensor = torch.tensor([r["label"] for r in part], device="cuda")
                loss = F.cross_entropy(
                    scores, targets_tensor, label_smoothing=args.label_smoothing
                )
            (loss / args.accumulation_steps).backward()
            loss_sum += float(loss.detach())
            micro += 1
            if micro % args.accumulation_steps and start + args.batch_size < len(order):
                continue
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                record = {
                    "step": step,
                    "total_steps": total_steps,
                    "epoch": epoch + (start + len(part)) / len(train),
                    "loss": loss_sum / micro,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": time.time() - started,
                }
                history.append(record)
                print(json.dumps(record), flush=True)
            due = (
                step % args.eval_steps == 0
                or start + len(part) >= len(order)
                or step >= total_steps
                or time.time() >= deadline
            )
            if due:
                metrics = evaluate_classes(
                    model,
                    processor,
                    val,
                    labels,
                    digit_ids,
                    out / "validation-current.json",
                    args.batch_size,
                )
                key = (metrics["accuracy"], metrics["macro_f1"])
                history.append({"step": step, "validation": metrics})
                if key > best:
                    best = key
                    best_step = step
                    best_metrics = metrics
                    model.save_pretrained(checkpoint_root / "best")
                    processor.save_pretrained(checkpoint_root / "best")
                    if checkpoint_uri:
                        upload_results(checkpoint_uri, checkpoint_root)
                    shutil.copy2(
                        out / "validation-current.json", out / "validation-best.json"
                    )
                    (out / "selection.json").write_text(
                        json.dumps(
                            {
                                "best_step": step,
                                "validation": metrics,
                                "selection_rule": "maximum validation accuracy, then macro F1; test not used for selection",
                            },
                            indent=2,
                        )
                    )
                    (out / "training-log.json").write_text(
                        json.dumps(history, indent=2)
                    )
                    sync_results(out, output_uri)
                model.train()
            if step >= total_steps or time.time() >= deadline:
                stop = True
                break
        if stop:
            break
    # 6. 검증으로 선택한 어댑터를 다시 읽고 고정 테스트 전체의 최종 성능을 계산한다.
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    state = load_file(str(checkpoint_root / "best/adapter_model.safetensors"))
    set_peft_model_state_dict(model, state)
    shutil.copytree(checkpoint_root / "best", out / "adapter", dirs_exist_ok=True)
    print("SAT_PHASE final_eval", flush=True)
    after = evaluate_classes(
        model, processor, test, labels, digit_ids, out / "after.json", args.batch_size
    )
    # 7. 목표 달성 여부와 실제 성능을 함께 저장한다. 90% 미만도 측정값 그대로 최종 사용한다.
    summary = {
        "task": "image",
        "model": "google/gemma-4-E2B-it",
        "method": "Gemma multimodal QLoRA digit classification",
        "steps": step,
        "best_step": best_step,
        "epochs": args.epochs,
        "train_count": len(train),
        "validation_count": len(val),
        "test_count": len(test),
        "train_sha256": train_hash,
        "validation_sha256": val_hash,
        "test_sha256": test_hash,
        "before": before,
        "after": after,
        "validation": best_metrics,
        "accuracy_delta_pp": 100 * (after["accuracy"] - before["accuracy"]),
        "target_accuracy": 0.9,
        "target_met": after["accuracy"] >= 0.9,
        "final_use": True,
        "selection_rule": "best validation checkpoint within time budget",
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_seconds": time.time() - started,
        "stopped_for_deadline": time.time() >= deadline,
    }
    (out / "training-log.json").write_text(json.dumps(history, indent=2))
    (out / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    sync_results(out, output_uri)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def preflight(assets):
    # 기존 공통 preflight.py의 --assets 호출 형식을 유지한다. GPU 학습은 시작하지 않는다.
    root = Path(assets)
    bundle = root / "bundle" if (root / "bundle/image").is_dir() else root
    records = [split(bundle, "image", name) for name in ("train", "val", "test")]
    assert records[0][1] == records[1][1] == records[2][1]
    load_processor(root / "model")
    print(
        json.dumps(
            {"event": "preflight_passed", "counts": [len(item[0]) for item in records]}
        )
    )


def main():
    # main()은 인수를 확인하고 임시 입력의 수명을 관리하며, run()이 학습 과정을 수행한다.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["image"], default="image")
    for name, default in [
        ("bundle", "/bundle"),
        ("model", "/model"),
        ("output", "/output"),
    ]:
        parser.add_argument("--" + name, type=Path, default=Path(default))
    for name in [
        "bundle-uri",
        "model-uri",
        "output-uri",
        "checkpoint-uri",
        "s3-endpoint-url",
        "s3-region",
    ]:
        parser.add_argument("--" + name)
    parser.add_argument("--scratch-dir", type=Path)
    for name, default in [
        ("epochs", 1),
        ("train-count", 12000),
        ("eval-count", 2000),
        ("val-count", 1500),
        ("batch-size", 4),
        ("accumulation-steps", 2),
        ("eval-steps", 300),
        ("lora-rank", 16),
        ("image-tokens", 70),
        ("warmup-steps", 50),
        ("seed", 42),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--max-train-seconds", type=int, default=None)
    for name, default in [
        ("learning-rate", 0.0001),
        ("lora-dropout", 0.05),
        ("weight-decay", 0.01),
        ("label-smoothing", 0.02),
    ]:
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    for name in [
        "epochs",
        "train_count",
        "eval_count",
        "val_count",
        "batch_size",
        "accumulation_steps",
        "eval_steps",
        "lora_rank",
    ]:
        if getattr(args, name) <= 0:
            parser.error(name + " must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        run(args, stack)


if __name__ == "__main__":
    main()
