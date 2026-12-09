"""Samsung Cloud Platform Object Storage helpers for input, checkpoints and results."""
import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from botocore.exceptions import ClientError
from settings import configure_environment, s3_client

REQUIRED_CHECKPOINT_FILES = ('trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth')
MODEL_FILES = ('adapter_model.safetensors', 'adapter_model.bin', 'model.safetensors', 'pytorch_model.bin')
CHECKPOINT_NAME = re.compile(r'checkpoint-[1-9][0-9]*\Z')


def location(uri):
    # Object Storage 버킷 주소에서 버킷과 객체 접두사만 뽑는다. 접속 주소(HTTPS)는 settings.py가 처리한다.
    parsed = urlparse(uri)
    prefix = parsed.path.strip('/')
    if (parsed.scheme != 's3' or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', parsed.netloc)
            or not prefix or parsed.query or parsed.fragment):
        raise ValueError('Expected s3://bucket/nonempty-prefix')
    if any(part in ('', '.', '..') for part in prefix.split('/')):
        raise ValueError('Invalid Object Storage prefix')
    return parsed.netloc, prefix


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def file_manifest(root):
    files = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        files[relative] = {'size': path.stat().st_size, 'sha256': digest(path)}
    return files


def validate_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')):
        raise ValueError('Invalid checkpoint file path')
    return path


def download_input_tree(uri, destination, client):
    """Stage a model or dataset prefix and publish it locally only when complete."""
    bucket, prefix = location(uri)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Input destination already exists: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name('.' + destination.name + '.partial-' + uuid.uuid4().hex)
    temporary.mkdir()
    source_prefix = prefix + '/'
    downloaded = 0
    try:
        # 모델 가중치 조각과 데이터 파일의 디렉터리 구조를 유지한다.
        # SDK 페이지네이터가 객체가 많은 접두사도 끝까지 조회한다.
        pages = client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=source_prefix)
        for page in pages:
            for item in page.get('Contents', ()):
                key = item['Key']
                if not key.startswith(source_prefix):
                    raise ValueError('Unexpected object outside input prefix')
                if key.endswith('/') and item['Size'] == 0:
                    continue
                relative = validate_relative(key[len(source_prefix):])
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(target))
                if target.stat().st_size != item['Size']:
                    raise ValueError('Downloaded input size mismatch: ' + relative.as_posix())
                downloaded += 1
        if not downloaded:
            raise ValueError('No input files under ' + uri)
        temporary.rename(destination)
        return destination
    finally:
        # 다운로드 도중 실패한 파일은 다음 실행이 입력으로 읽지 못하게 정리한다.
        if temporary.exists():
            shutil.rmtree(temporary)


def complete_checkpoint(path):
    return (path.is_dir() and CHECKPOINT_NAME.fullmatch(path.name) is not None
            and not (path / 'checkpoint-is-incomplete.txt').exists()
            and all((path / name).is_file() for name in REQUIRED_CHECKPOINT_FILES)
            and any((path / name).is_file() for name in MODEL_FILES))


def latest_local_checkpoint(root):
    found = [path for path in root.glob('checkpoint-*') if complete_checkpoint(path)]
    return max(found, key=lambda path: int(path.name.rsplit('-', 1)[1])) if found else None


class S3CheckpointStore:
    # 체크포인트에는 어댑터뿐 아니라 학습을 이어가는 데 필요한 최적화 상태도 들어간다.
    def __init__(self, uri, client=None):
        self.bucket, self.prefix = location(uri)
        self.client = client or s3_client()

    def key(self, name):
        return self.prefix + '/' + name

    def publish(self, checkpoint, fingerprint):
        checkpoint = Path(checkpoint)
        if not complete_checkpoint(checkpoint):
            raise ValueError('Checkpoint is incomplete: ' + str(checkpoint))
        files = file_manifest(checkpoint)
        manifest = {'version': 1, 'checkpoint': checkpoint.name,
                    'step': int(checkpoint.name.rsplit('-', 1)[1]),
                    'fingerprint': fingerprint, 'files': files}
        for name, info in files.items():
            key = self.key(checkpoint.name + '/' + name)
            self.client.upload_file(str(checkpoint / name), self.bucket, key)
            if self.client.head_object(Bucket=self.bucket, Key=key)['ContentLength'] != info['size']:
                raise ValueError('Uploaded checkpoint size mismatch: ' + name)
        self.client.put_object(Bucket=self.bucket, Key=self.key(checkpoint.name + '/manifest.json'),
                               Body=json.dumps(manifest, sort_keys=True).encode())
        # This pointer is written only after all files and their manifest exist.
        pointer = {key: manifest[key] for key in ('version', 'checkpoint', 'step', 'fingerprint')}
        self.client.put_object(Bucket=self.bucket, Key=self.key('latest.json'),
                               Body=json.dumps(pointer, sort_keys=True).encode())
        return manifest

    def restore_latest(self, root, fingerprint):
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.key('latest.json'))
        except ClientError as error:
            if error.response.get('Error', {}).get('Code') in ('NoSuchKey', '404'):
                return None
            raise
        pointer = json.loads(response['Body'].read())
        name = pointer.get('checkpoint')
        if pointer.get('version') != 1 or not isinstance(name, str) or not CHECKPOINT_NAME.fullmatch(name):
            raise ValueError('Invalid latest checkpoint pointer')
        if pointer.get('step') != int(name.rsplit('-', 1)[1]):
            raise ValueError('Latest pointer step does not match checkpoint name')
        if pointer.get('fingerprint') != fingerprint:
            raise ValueError('Checkpoint fingerprint differs from this training configuration')
        manifest_response = self.client.get_object(Bucket=self.bucket, Key=self.key(name + '/manifest.json'))
        manifest = json.loads(manifest_response['Body'].read())
        if (manifest.get('version') != 1 or manifest.get('checkpoint') != name
                or manifest.get('step') != pointer.get('step')
                or manifest.get('fingerprint') != fingerprint
                or not isinstance(manifest.get('files'), dict)):
            raise ValueError('Checkpoint manifest does not match latest pointer')
        files = manifest['files']
        if (not all(item in files for item in REQUIRED_CHECKPOINT_FILES)
                or not any(item in files for item in MODEL_FILES)):
            raise ValueError('Checkpoint manifest is missing Trainer or model state')
        for filename, info in files.items():
            validate_relative(filename)
            if (not isinstance(info, dict) or not isinstance(info.get('size'), int)
                    or info['size'] < 0 or not isinstance(info.get('sha256'), str)
                    or not re.fullmatch(r'[0-9a-f]{64}', info['sha256'])):
                raise ValueError('Invalid checkpoint file metadata')
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        target = root / name
        if target.exists():
            if complete_checkpoint(target) and file_manifest(target) == files:
                return target
            raise ValueError('Local checkpoint conflicts with Object Storage: ' + str(target))
        temporary = root / ('.' + name + '.partial-' + uuid.uuid4().hex)
        temporary.mkdir()
        try:
            for filename, info in files.items():
                relative = validate_relative(filename)
                path = temporary.joinpath(*relative.parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.client.download_file(self.bucket, self.key(name + '/' + filename), str(path))
                if path.stat().st_size != info['size'] or digest(path) != info['sha256']:
                    raise ValueError('Checkpoint file verification failed: ' + filename)
            if (not all((temporary / item).is_file() for item in REQUIRED_CHECKPOINT_FILES)
                    or not any((temporary / item).is_file() for item in MODEL_FILES)):
                raise ValueError('Downloaded checkpoint is incomplete')
            temporary.rename(target)
            return target
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


def upload_results(uri, root, client=None):
    # 최종 결과와 체크포인트는 별도 주소에 저장한다. 완료 목록은 결과 파일 전송 후에 올린다.
    bucket, prefix = location(uri)
    connection = client or s3_client()
    root = Path(root)
    files = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or 'checkpoints' in path.relative_to(root).parts:
            continue
        name = path.relative_to(root).as_posix()
        files[name] = {'size': path.stat().st_size, 'sha256': digest(path)}
        key = prefix + '/' + name
        connection.upload_file(str(path), bucket, key)
        if connection.head_object(Bucket=bucket, Key=key)['ContentLength'] != files[name]['size']:
            raise ValueError('Uploaded result size mismatch: ' + name)
    connection.put_object(Bucket=bucket, Key=prefix + '/result-manifest.json',
                          Body=json.dumps({'version': 1, 'files': files}, sort_keys=True).encode())
    return files


def download_results(uri, destination, client=None):
    """Restore a completed result set only after its commit manifest is present."""
    bucket, prefix = location(uri)
    connection = client or s3_client()
    response = connection.get_object(Bucket=bucket, Key=prefix + '/result-manifest.json')
    manifest = json.loads(response['Body'].read())
    files = manifest.get('files')
    if manifest.get('version') != 1 or not isinstance(files, dict):
        raise ValueError('Invalid result manifest')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Result destination already exists: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name('.' + destination.name + '.partial-' + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        for name, info in files.items():
            relative = validate_relative(name)
            if (not isinstance(info, dict) or not isinstance(info.get('size'), int)
                    or info['size'] < 0 or not isinstance(info.get('sha256'), str)
                    or not re.fullmatch(r'[0-9a-f]{64}', info['sha256'])):
                raise ValueError('Invalid result file metadata')
            path = temporary.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            connection.download_file(bucket, prefix + '/' + name, str(path))
            if path.stat().st_size != info['size'] or digest(path) != info['sha256']:
                raise ValueError('Result file verification failed: ' + name)
        temporary.rename(destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def configured_client():
    configure_environment()
    return s3_client(region=os.environ["AWS_DEFAULT_REGION"])


def download(uri, root, *, folders=("model/", "dataset/"), connection=None):
    bucket, prefix = location(uri)
    root.mkdir(parents=True, exist_ok=True)
    connection = connection or configured_client()
    connection.download_file(bucket, prefix + "/manifest.json", str(root / "manifest.json"))
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if not name.startswith(folders):
            continue
        target = root / name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid input manifest path")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == expected["size"] and digest(target) == expected["sha256"]:
            continue
        print("Downloading", name, flush=True)
        connection.download_file(bucket, prefix + "/" + name, str(target))
        if target.stat().st_size != expected["size"] or digest(target) != expected["sha256"]:
            raise ValueError("Input checksum mismatch: " + name)
    return manifest


def upload(uri, root):
    bucket, prefix = location(uri)
    connection = configured_client()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        key = prefix + "/" + path.relative_to(root).as_posix()
        print("Uploading", key, flush=True)
        connection.upload_file(str(path), bucket, key)
        if connection.head_object(Bucket=bucket, Key=key)["ContentLength"] != path.stat().st_size:
            raise ValueError("Output size mismatch: " + key)
