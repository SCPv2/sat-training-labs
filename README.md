# SAT Training Labs

Job별 실습 코드와 Dockerfile입니다. 모델과 데이터는 실행 시 별도로 마운트합니다.

- [01-demo-main](labs/01-demo-main/) → ghcr.io/scpv2/sat-training-labs:demo-main-cuda
- [02-ynat](labs/02-ynat/) → ghcr.io/scpv2/sat-training-labs:ynat-cuda
- [03-fashion](labs/03-fashion/) → ghcr.io/scpv2/sat-training-labs:fashion-cuda
- [04-ynat-resume](labs/04-ynat-resume/) → ghcr.io/scpv2/sat-training-labs:ynat-resume-cuda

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

정확도 개선 실험은 학습용 제목 전체를 최대 3회 순회하고, 기존과 같은 테스트 파일의 앞 140건으로 학습 전후를 평가합니다. 평가 제목과 중복되는 학습 제목은 학습에서 제외합니다. 비교 결과는 `text/comparison.json`에서 확인합니다.

~~~bash
python /lesson/train.py --task text --bundle /bundle --model /model --output /output --epochs 3 --eval-count 140 --checkpoint-steps 100
~~~

#### 학습 결과 기준 설정

아래 설정은 Gemma 4 E2B-it와 LoRA rank 8에서 학습 제목 2,100건을 2에폭 학습한 결과입니다. 동일한 테스트 140건의 정확도는 59.3% (83/140)에서 87.1% (122/140)로 올랐습니다. 학습 후 Macro F1은 87.8%였습니다.

이미지 `ghcr.io/scpv2/sat-training-labs@sha256:af0e6bd787a4f176330ec3a4802011138e9fa0c88a597caa9a12c8a4a758cc5a`

~~~bash
python /lesson/train.py --task text --bundle /bundle --model /model --output /output --epochs 2 --eval-count 140 --checkpoint-steps 100 --learning-rate 0.00005 --lora-dropout 0.10 --weight-decay 0.05 --neftune-noise-alpha 5 --lora-rank 8
~~~

### 03. fashion

이미지 ghcr.io/scpv2/sat-training-labs:fashion-cuda

명령

~~~bash
python /lesson/train.py --task image --bundle /bundle --model /model --output /output --steps 5 --train-count 100 --eval-count 10 --checkpoint-steps 5
~~~

### 04. ynat-resume

이미지 ghcr.io/scpv2/sat-training-labs:ynat-resume-cuda

명령

~~~bash
python /lesson/checkpoint_resume_case.py --steps 6 --checkpoint-steps 3 --train-count 100 --eval-count 10
~~~

## 2026-12-05 실행 검증

현재 저장소의 4개 Job을 순차적으로 짧게 실행하고 GPU 학습, Object Storage 결과 저장, 데모의 결과 가져오기를 확인했습니다. 결과 파일의 크기·SHA256과 실제 실행 이미지의 digest도 검증했습니다. 이 실행은 동작을 확인하는 짧은 실습이며, 모델 품질 개선을 입증하는 평가와는 구분합니다.

| Job | 상태 | 검증한 결과 파일 |
|---|---|---:|
| [demo-main](https://sat.cloudsecuritylab.co.kr/local#jobs/9e5c04a7fe3340e29011c87662c586dd) | Succeeded | 17 |
| [ynat](https://sat.cloudsecuritylab.co.kr/local#jobs/8dc67d215f5444d0a1f4ace006395e76) | Succeeded | 12 |
| [fashion](https://sat.cloudsecuritylab.co.kr/local#jobs/d1931f49b5724d12a223f983f850271c) | Succeeded | 12 |
| [ynat-resume](https://sat.cloudsecuritylab.co.kr/local#jobs/1840efc127b84b02a9649e909a76134b) | Succeeded | 13 |

ynat-resume은 Object Storage에 3단계 체크포인트를 저장하고 첫 프로세스를 의도적으로 중단한 뒤, 새 프로세스에서 3단계를 복원해 6단계까지 완료했습니다.

이전 실행(2026-11-24)에서 입력 준비 시작부터 학습 전 평가 시작까지 관측된 시간은 기본 작업 디스크를 사용한 ynat에서 21분 50초, 로컬 NVMe의 ynat-resume 첫 프로세스에서 2분 13초였습니다. 같은 텍스트 입력을 사용한 서로 다른 Job의 관측값입니다.

## Object Storage 연결 설정

실습은 S3 호환 API로 Object Storage에 접근합니다. `boto3`와 `s3://` 표기는 해당 API·경로 형식을 뜻합니다. 실행 환경에서 인증을 제공하며, 별도 엔드포인트가 필요한 경우 `S3_ENDPOINT_URL`로 지정합니다. 02~05 랩은 이 값이 없으면 SDK 기본 엔드포인트를 사용합니다. 02~05 랩의 클라이언트 리전 설정은 `us-east-1`로 고정합니다. 체크포인트와 결과 경로는 각각 `SAT_CHECKPOINT_URI`, `SAT_OUTPUT_URI`로 전달할 수 있습니다.

01-demo-main의 삼성 SCP Object Storage 기본 설정은 별도로 유지합니다.
