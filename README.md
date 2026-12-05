# SAT Training Labs

Job별 실습 코드와 Dockerfile입니다. 모델과 데이터는 실행 시 별도로 마운트합니다.

- [01-demo-main](labs/01-demo-main/) → ghcr.io/scpv2/sat-training-labs:demo-main-cuda
- [02-ynat](labs/02-ynat/) → ghcr.io/scpv2/sat-training-labs:ynat-cuda
- [03-fashion](labs/03-fashion/) → ghcr.io/scpv2/sat-training-labs:fashion-cuda
- [04-llm03](labs/04-llm03/) → ghcr.io/scpv2/sat-training-labs:llm03-cuda
- [05-ynat-resume](labs/05-ynat-resume/) → ghcr.io/scpv2/sat-training-labs:ynat-resume-cuda

## 데모 실행 가이드

https://sat.cloudsecuritylab.co.kr/local 에서 로그인 후 Training Job 생성을 엽니다. Spot Training, GPU 리소스 1개, PyTorch, 노드 1개를 선택합니다. 아래 이미지와 명령을 입력합니다. 각 Job의 완료와 결과 파일을 확인한 뒤, 앞선 GPU 자원의 종료 정리가 끝나면 다음 Job을 생성합니다. 이 데모는 한 번에 GPU Job 하나만 실행하며, 완료 후 자원 정리에 수 분이 걸릴 수 있습니다. 모델·데이터는 데모에 연결된 Object Storage 입력에서 가져옵니다. GPU 학습 노드에 로컬 NVMe가 마운트되어 있으면 임시 작업 공간으로 사용하며, 준비되지 않은 환경에서는 기본 작업 경로를 사용합니다. 체크포인트와 최종 결과는 Object Storage에 저장합니다.

### 01. demo-main

이미지 ghcr.io/scpv2/sat-training-labs:demo-main-cuda

명령

~~~bash
python /work/train.py --max-steps 10 --eval-samples 20
~~~

### 02. ynat

이미지 ghcr.io/scpv2/sat-training-labs:ynat-cuda

명령

~~~bash
python /lesson/train.py --task text --bundle /bundle --model /model --output /output --steps 5 --train-count 100 --eval-count 10 --checkpoint-steps 5
~~~

### 03. fashion

이미지 ghcr.io/scpv2/sat-training-labs:fashion-cuda

명령

~~~bash
python /lesson/train.py --task image --bundle /bundle --model /model --output /output --steps 5 --train-count 100 --eval-count 10 --checkpoint-steps 5
~~~

### 04. llm03

이미지 ghcr.io/scpv2/sat-training-labs:llm03-cuda

명령

~~~bash
python /lesson/train_llm03.py --model /model --dataset /dataset/train.jsonl --output /output/llm03 --steps 5 --checkpoint-steps 5
~~~

### 05. ynat-resume

이미지 ghcr.io/scpv2/sat-training-labs:ynat-resume-cuda

명령

~~~bash
python /lesson/checkpoint_resume_case.py --steps 6 --checkpoint-steps 3 --train-count 100 --eval-count 10
~~~

## 2026-12-05 실행 검증

5개 Job을 순차적으로 짧게 실행하고 GPU 학습, Object Storage 결과 저장, 데모의 결과 가져오기를 확인했습니다. 결과 파일의 크기·SHA256과 실제 실행 이미지의 digest도 검증했습니다. 이 실행은 동작을 확인하는 짧은 실습이며, 모델 품질 개선을 입증하는 평가와는 구분합니다.

| Job | 상태 | 검증한 결과 파일 |
|---|---|---:|
| [demo-main](https://sat.cloudsecuritylab.co.kr/local#jobs/9e5c04a7fe3340e29011c87662c586dd) | Succeeded | 17 |
| [ynat](https://sat.cloudsecuritylab.co.kr/local#jobs/8dc67d215f5444d0a1f4ace006395e76) | Succeeded | 12 |
| [fashion](https://sat.cloudsecuritylab.co.kr/local#jobs/d1931f49b5724d12a223f983f850271c) | Succeeded | 12 |
| [llm03](https://sat.cloudsecuritylab.co.kr/local#jobs/e0bd0c4f17224aa6acbe95bc00296830) | Succeeded | 11 |
| [ynat-resume](https://sat.cloudsecuritylab.co.kr/local#jobs/1840efc127b84b02a9649e909a76134b) | Succeeded | 13 |

ynat-resume은 Object Storage에 3단계 체크포인트를 저장하고 첫 프로세스를 의도적으로 중단한 뒤, 새 프로세스에서 3단계를 복원해 6단계까지 완료했습니다.

이전 실행(2026-11-24)에서 입력 준비 시작부터 학습 전 평가 시작까지 관측된 시간은 기본 작업 디스크를 사용한 ynat에서 21분 50초, 로컬 NVMe의 ynat-resume 첫 프로세스에서 2분 13초였습니다. 같은 텍스트 입력을 사용한 서로 다른 Job의 관측값입니다.

## Object Storage 연결 설정

실습은 S3 호환 API로 Object Storage에 접근합니다. `boto3`와 `s3://` 표기는 해당 API·경로 형식을 뜻합니다. 실행 환경에서 인증을 제공하며, 별도 엔드포인트가 필요한 경우 `S3_ENDPOINT_URL`로 지정합니다. 02~05 랩은 이 값이 없으면 SDK 기본 엔드포인트를 사용합니다. 02~05 랩의 클라이언트 리전 설정은 `us-east-1`로 고정합니다. 체크포인트와 결과 경로는 각각 `SAT_CHECKPOINT_URI`, `SAT_OUTPUT_URI`로 전달할 수 있습니다.

01-demo-main의 삼성 SCP Object Storage 기본 설정은 별도로 유지합니다.
