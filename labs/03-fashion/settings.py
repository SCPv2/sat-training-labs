"""Samsung Cloud Platform Object Storage configuration for the training labs."""

import os
from urllib.parse import urlparse

import boto3
from botocore.config import Config


EMBEDDED_CREDENTIALS = {}

DEFAULTS = {
    "S3_ENDPOINT_URL": "https://object-store.private.kr-west1.dev3.samsungsdscloud.com",
    "AWS_DEFAULT_REGION": "kr-west1",
    "INPUT_URI": "s3://sat-gemma4-demo-20261103-9288a66d/gemma4-support/inputs/v1",
    "OUTPUT_URI": "s3://sat-gemma4-demo-20261103-9288a66d/gemma4-support/runs",
    "WORK_DIR": "/work",
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
DEFAULTS.update(EMBEDDED_CREDENTIALS)


def configure_environment():
    for name, value in DEFAULTS.items():
        os.environ.setdefault(name, value)

    # 삼성 Object Storage 연결에 필요한 프록시 예외를 기존 값에 추가한다.
    exclusions = []
    for name in ("NO_PROXY", "no_proxy"):
        exclusions.extend(item.strip() for item in os.environ.get(name, "").split(",") if item.strip())
    exclusions.extend(["localhost", "127.0.0.1"])
    host = urlparse(os.environ["S3_ENDPOINT_URL"]).hostname
    if host:
        exclusions.append(host)
    value = ",".join(dict.fromkeys(exclusions))
    os.environ["NO_PROXY"] = value
    os.environ["no_proxy"] = value


def configure_storage(endpoint, region=None):
    # Job Command에서 주소와 서명 리전을 지정하면 모든 저장소 요청에 같은 값을 적용한다.
    if endpoint is not None:
        os.environ['S3_ENDPOINT_URL'] = endpoint
    if region is not None:
        os.environ['SAT_S3_REGION'] = region


def s3_client(*, region=None):
    # 엔드포인트는 저장소 서비스의 주소다. 버킷과 객체 경로는 입력 URI에서 읽는다.
    # 서명 리전은 Job 연결 설정에서 가져온다.
    endpoint = os.environ.get('S3_ENDPOINT_URL') or DEFAULTS['S3_ENDPOINT_URL']
    options = {'endpoint_url': endpoint, 'region_name': region or os.environ.get('SAT_S3_REGION') or os.environ.get('AWS_DEFAULT_REGION') or DEFAULTS['AWS_DEFAULT_REGION'],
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


def storage_uri(cli_value, environment_name):
    return cli_value or os.environ.get(environment_name) or None
