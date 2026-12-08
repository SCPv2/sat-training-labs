"""Samsung Cloud Platform Object Storage configuration and Job overrides."""
import os
from urllib.parse import urlparse
from uuid import uuid4

import boto3
from botocore.config import Config


# 삼성 교육 프로젝트의 기본 경로다. YNAT 번들은 지정한 접두사 아래에 준비한다.
DEMO_BUCKET = 's3://sat-gemma4-demo-20261103-9288a66d'
DEFAULTS = {
    'S3_ENDPOINT_URL': 'https://object-store.private.kr-west1.dev3.samsungsdscloud.com',
    'SAT_S3_REGION': 'kr-west1',
    'SAT_MODEL_URI': f'{DEMO_BUCKET}/gemma4-support/inputs/v1/model',
    'SAT_BUNDLE_URI': f'{DEMO_BUCKET}/ynat/inputs/v1',
    'SAT_OUTPUT_URI': f'{DEMO_BUCKET}/ynat/runs',
    'SAT_CHECKPOINT_URI': f'{DEMO_BUCKET}/ynat/checkpoints',
}

STORAGE_URIS = {
    'model_uri': 'SAT_MODEL_URI',
    'bundle_uri': 'SAT_BUNDLE_URI',
    'output_uri': 'SAT_OUTPUT_URI',
    'checkpoint_uri': 'SAT_CHECKPOINT_URI',
}


def resolve_storage(args, use_defaults):
    # 명령이나 Job 환경에서 선택한 별도 서비스에는 교육용 버킷을 자동으로 섞지 않는다.
    endpoint = args.s3_endpoint_url or os.environ.get('S3_ENDPOINT_URL')
    use_defaults = use_defaults and endpoint in (None, '', DEFAULTS['S3_ENDPOINT_URL'])
    if use_defaults:
        endpoint = endpoint or DEFAULTS['S3_ENDPOINT_URL']
    args.s3_endpoint_url = endpoint
    args.s3_region = args.s3_region or os.environ.get('SAT_S3_REGION') or (
        DEFAULTS['SAT_S3_REGION'] if endpoint == DEFAULTS['S3_ENDPOINT_URL'] else None
    )
    run_id = uuid4().hex if use_defaults else None
    for name, env_name in STORAGE_URIS.items():
        value = getattr(args, name) or os.environ.get(env_name)
        if not value and use_defaults:
            value = DEFAULTS[env_name]
            if name in ('output_uri', 'checkpoint_uri'):
                value = f'{value}/{run_id}'
        setattr(args, name, value)


def configure_storage(endpoint, region=None):
    # Job Command에서 주소와 서명 리전을 지정하면 모든 저장소 요청에 같은 값을 적용한다.
    if endpoint is not None:
        os.environ['S3_ENDPOINT_URL'] = endpoint
    if region is not None:
        os.environ['SAT_S3_REGION'] = region


def s3_client():
    # S3_ENDPOINT_URL은 저장소 서비스의 주소다. 버킷과 파일 경로는 Object Storage URI에서 따로 읽는다.
    # 새로운 환경은 SAT_S3_REGION으로 서명 리전을 지정한다. 기존 실습 기본값은 us-east-1이다.
    endpoint = os.environ.get('S3_ENDPOINT_URL') or None
    options = {'endpoint_url': endpoint, 'region_name': os.environ.get('SAT_S3_REGION') or 'us-east-1',
               'config': Config(signature_version='s3v4',
                                connect_timeout=20, read_timeout=120,
                                retries={'max_attempts': 3})}
    if endpoint:
        # 교육용 삼성 Object Storage는 호스트 이름 대신 주소 경로에 버킷 이름을 넣는다.
        host = urlparse(endpoint).hostname
        if not host or urlparse(endpoint).scheme not in ('http', 'https'):
            raise ValueError('S3_ENDPOINT_URL must be an HTTP(S) endpoint')
        options['config'] = Config(signature_version='s3v4',
                                   s3={'addressing_style': 'path'},
                                   request_checksum_calculation='when_required',
                                   response_checksum_validation='when_required',
                                   connect_timeout=20, read_timeout=120,
                                   retries={'max_attempts': 3})
        for name in ('NO_PROXY', 'no_proxy'):
            entries = [item.strip() for item in os.environ.get(name, '').split(',') if item.strip()]
            if host not in entries:
                entries.append(host)
            os.environ[name] = ','.join(entries)
    # 인증은 Job에 연결된 권한 또는 SDK가 읽는 환경에서 가져온다. 소스에 키를 넣지 않는다.
    return boto3.client('s3', **options)
