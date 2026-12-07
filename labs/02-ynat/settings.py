"""Runtime configuration for S3-compatible Object Storage."""
import os
from urllib.parse import urlparse

import boto3
from botocore.config import Config


def configure_storage(endpoint, region=None):
    # Job Command에서 주소와 서명 리전을 지정하면 모든 저장소 요청에 같은 값을 적용한다.
    if endpoint is not None:
        os.environ['S3_ENDPOINT_URL'] = endpoint
    if region is not None:
        os.environ['SAT_S3_REGION'] = region


def s3_client():
    # S3_ENDPOINT_URL은 저장소 서비스의 주소다. 버킷과 파일 경로는 s3:// URI에서 따로 읽는다.
    # 새로운 환경은 SAT_S3_REGION으로 서명 리전을 지정한다. 기존 실습 기본값은 us-east-1이다.
    endpoint = os.environ.get('S3_ENDPOINT_URL') or None
    options = {'endpoint_url': endpoint, 'region_name': os.environ.get('SAT_S3_REGION') or 'us-east-1',
               'config': Config(signature_version='s3v4',
                                connect_timeout=20, read_timeout=120,
                                retries={'max_attempts': 3})}
    if endpoint:
        # 교육용 S3 호환 저장소는 호스트 이름 대신 주소 경로에 버킷 이름을 넣는다.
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
    # Job Command에 입력한 값이 우선이다. 생략한 값만 지정된 환경변수에서 읽는다.
    return cli_value or os.environ.get(environment_name) or None
