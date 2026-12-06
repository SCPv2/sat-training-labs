"""Select a saved YNAT training step using validation data, then evaluate it."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from peft import PeftModel
import torch
from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig

from settings import storage_uri
from storage import S3CheckpointStore, upload_results
from train import evaluate, load_processor, split


def copy_verified(store, path, manifest, destination):
    expected = manifest['files'][destination.name]
    store.client.download_file(store.bucket, store.key(path), str(destination))
    content = destination.read_bytes()
    if len(content) != expected['size'] or hashlib.sha256(content).hexdigest() != expected['sha256']:
        raise ValueError('File differs from its manifest: ' + path)


def read_json(store, path):
    return json.loads(store.client.get_object(Bucket=store.bucket, Key=store.key(path))['Body'].read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, default=Path('/bundle'))
    parser.add_argument('--model', type=Path, default=Path('/model'))
    parser.add_argument('--output', type=Path, default=Path('/output'))
    parser.add_argument('--checkpoint-source', required=True)
    parser.add_argument('--baseline-source', required=True)
    parser.add_argument('--candidate-steps', type=int, nargs='+', required=True)
    parser.add_argument('--candidate-beams', type=int, nargs='+', default=[1])
    parser.add_argument('--eval-count', type=int, default=140)
    args = parser.parse_args()
    if args.eval_count < 1 or min(args.candidate_steps) < 1 or min(args.candidate_beams) < 1:
        parser.error('Evaluation count, candidate steps and beam counts must be positive')
    started = time.time()
    out = args.output / 'text'
    out.mkdir(parents=True, exist_ok=True)
    validation, labels, validation_hash = split(args.bundle, 'text', 'val')
    test, test_labels, test_hash = split(args.bundle, 'text', 'test')
    if labels != test_labels or args.eval_count > len(test):
        raise ValueError('Inconsistent held-out data')
    test = test[:args.eval_count]
    baseline = S3CheckpointStore(args.baseline_source)
    manifest = read_json(baseline, 'result-manifest.json')
    copy_verified(baseline, 'before.json', manifest, out / 'before.json')
    with tempfile.TemporaryDirectory() as directory:
        reference = Path(directory) / 'comparison.json'
        copy_verified(baseline, 'comparison.json', manifest, reference)
        original = json.loads(reference.read_text())
    before = json.loads((out / 'before.json').read_text())
    if original['test_sha256'] != test_hash or [row['id'] for row in before['predictions']] != [row['id'] for row in test]:
        raise ValueError('Baseline does not cover the same held-out records')

    processor = load_processor(args.model)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                               bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForMultimodalLM.from_pretrained(args.model, local_files_only=True,
        use_kernels=False, dtype=torch.bfloat16, quantization_config=quant,
        device_map='cuda:0', attn_implementation='eager')
    checkpoints = S3CheckpointStore(args.checkpoint_source)
    fingerprint = read_json(checkpoints, 'latest.json')['fingerprint']
    print('SAT_PHASE training', flush=True)
    validation_metrics = {}
    with tempfile.TemporaryDirectory() as directory:
        for index, step in enumerate(sorted(set(args.candidate_steps))):
            name = f'checkpoint-{step}'
            checkpoint = read_json(checkpoints, name + '/manifest.json')
            if checkpoint['checkpoint'] != name or checkpoint['fingerprint'] != fingerprint:
                raise ValueError('Checkpoint does not match this training run')
            local = Path(directory) / name
            local.mkdir()
            for filename in ('adapter_config.json', 'adapter_model.safetensors'):
                copy_verified(checkpoints, name + '/' + filename, checkpoint, local / filename)
            if index == 0:
                model = PeftModel.from_pretrained(model, local, adapter_name=name)
            else:
                model.load_adapter(local, adapter_name=name)
            model.set_adapter(name)
            for beams in sorted(set(args.candidate_beams)):
                metrics = evaluate(model, processor, validation, 'text', labels,
                                   local / f'validation-beams-{beams}.json', num_beams=beams)
                validation_metrics[step, beams] = metrics
                print(json.dumps({'candidate_step':step,'candidate_beams':beams,
                                  'validation_metrics':metrics}), flush=True)
        selected, selected_beams = max(validation_metrics, key=lambda candidate: (
            validation_metrics[candidate]['accuracy'], validation_metrics[candidate]['macro_f1'],
            -candidate[1], -candidate[0]))
        model.set_adapter(f'checkpoint-{selected}')
        print('SAT_PHASE final_eval', flush=True)
        after = evaluate(model, processor, test, 'text', labels, out / 'after.json',
                         num_beams=selected_beams)
        adapter = out / 'adapter'
        adapter.mkdir()
        for source in (Path(directory) / f'checkpoint-{selected}').glob('adapter_*'):
            (adapter / source.name).write_bytes(source.read_bytes())
    output_uri = storage_uri(None, 'SAT_OUTPUT_URI')
    summary = {
        'task':'text','model':original['model'],'method':original['method'],
        'train_count':original['train_count'],'train_sha256':original['train_sha256'],
        'test_count':len(test),'test_sha256':test_hash,'steps':selected,
        'before':before['metrics'],'after':after,
        'accuracy_delta_pp':100 * (after['accuracy'] - before['metrics']['accuracy']),
        'accuracy_target':0.90,'accuracy_target_met':after['accuracy'] >= 0.90,
        'validation_sha256':validation_hash,'selected_num_beams':selected_beams,
        'validation_metrics':{step:metrics for (step, beams), metrics in validation_metrics.items()
                              if beams == selected_beams},
        'validation_generation_candidates':[
            {'step':step,'num_beams':beams,'metrics':metrics}
            for (step, beams), metrics in validation_metrics.items()
        ],
        'gpu':torch.cuda.get_device_name(0),'elapsed_seconds':time.time()-started,
    }
    (out / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if output_uri:
        upload_results(output_uri, out)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
