# RNN의 폭을 언제 늘릴까

[Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)를 읽는 문자 단위 tanh RNN에서 학습 데이터 양과 행렬곱 예산을 따로 고정해 본 실험이다.

시드 0~2에서 같은 1,784,576문자를 읽히면 적응형은 일반 학습보다 행렬곱을 45.27% 덜 썼고, 테스트 BPC는 0.08523 높았다. 남은 연산 예산으로 780,768문자를 더 읽히면 차이는 −0.03435로 바뀌었다. BPC는 낮을수록 좋다.

![원실험의 목표별 행렬곱과 경과 시간 절감률](figures/targets.svg)

검증 BPC 3.40을 처음 통과하기까지 일반 학습은 평균 66.13 GFLOP, 적응형은 21.53 GFLOP을 썼다. 적응형의 시간 절감률은 연장 실행에서 15.08%, 짧은 실행에서 10.89%다. 같은 목표에서 고정 확장은 21.22 GFLOP, 26.96% 시간 절감을 기록했다. 경과 시간은 기기와 부하의 영향을 크게 받는다.

## 같은 연산 한도에서의 테스트 BPC

| 방식 | 사용 GFLOP | 시드 0~2 | 새 시드 3~5 | 여섯 시드 평균 |
|---|---:|---:|---:|---:|
| 일반 | 352.65 | 2.9798 | 2.9692 | 2.9745 |
| 고정 확장 | 337.23 | 2.9565 | 2.9469 | 2.9517 |
| 적응형 | 347.31 | 2.9455 | 2.9439 | **2.9447** |

시드 0~2의 고정 확장 연장분과 시드 3~5 전부는 추가 실험이다. 일반 학습은 16구간, 두 확장 방식은 23구간을 마쳤다. 확장한 두 방법 모두 여섯 시드 각각에서 일반 학습보다 낮은 테스트 BPC를 기록했다. 적응형과 고정 확장의 시드별 차이는 −0.01383, −0.01185, −0.00755, −0.00198, −0.00845, +0.00136이다. 적응형은 여섯 번 모두 검증 6·9 직후에 커졌다. 이 결과로 자동 전환의 효과를 6·9 고정 규칙과 분리할 수 없다. 같은 데이터 분할에서 학습량과 Adam 재초기화도 함께 달라졌다.

## 기록 검산과 그래프

Python 3.12 기준이다. 다음 명령에는 외부 패키지나 네트워크가 필요 없다. 저장소 루트에서 실행한다. 검산에는 assert를 쓰므로 Python의 최적화 옵션은 끈다.

```sh
python analyze.py
python chart.py
python -m unittest -v
```

첫 명령은 구간별 폭, 문자 수, 행렬곱, 상한, 같은 시드의 검증 궤적과 최종 테스트 BPC를 대조한다. 목표별 절감률은 시드별 최초 관측 비용을 평균한 뒤 비율로 계산한다. 두 번째 명령은 원실험 기록으로 `runs/targets.svg`를 만든다.

## 처음부터 다시 학습하기

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python lm_check.py
python run.py
python run.py --extra
python analyze.py runs
```

- 준비 단계에서 원문 SHA-256을 확인하고 문자 ID 배열을 만든다. 기존 원문을 쓰려면 `datasets/input.txt`에 넣는다. 분할은 원문 순서의 80/10/10이다. 각 구간에서 한 문자씩 이동한 입력과 정답을 128개씩 묶고 남는 꼬리를 버린다. 훈련 892,288개, 검증과 테스트 각 111,488개다.
- 학습 시 길이 32로 다시 나누고 은닉 상태는 0에서 시작한다. 배치 64, FP32, 학습률 0.003, Adam, 원소별 기울기 제한 ±1, BLAS 스레드 1개다. 같은 시드에서 각 방법은 동일한 순열로 구간을 읽는다. 모델 초기화는 폭에 따라 다르다.
- `full`은 폭 128을 유지한다. `scheduled`는 검증 5·10 직후에 폭을 32→64→128로 키운다. `adaptive`는 같은 폭에서 세 번 이상 검증하고 최근 BPC가 두 구간 전의 95% 이상이면 다음 구간에서 확장한다. 확장 때 Adam 상태와 비교 기록을 지운다. 매번 256문자에서 확률 보존을 검사한다. [Net2Net](https://arxiv.org/abs/1511.05641)의 함수 보존 확장과 관련된 방식이다.
- 훈련 한 바퀴당 여덟 번 검증한다. 문자당 순환층과 출력층의 행렬곱은 학습에서 6H(H+65), 검증에서 2H(H+65) FLOP으로 근사한다. 확장 전후 확인도 포함한다. 상한은 352,651,378,688 FLOP이다. 다음 구간 전체가 한도에 들어갈 때만 진행한다. 총 시간에는 활성화, 임베딩 조회, Adam, 검증과 확장이 포함된다. 최종 테스트는 시간과 연산에서 모두 제외한다.
- 첫 실행은 시드 0~2의 두 바퀴 및 연장 실험이다. `--extra`는 시드 3~5의 세 방법을 같은 연산 상한까지 학습한다. 새 기록은 `runs/`에 쓰고 기존 CSV가 있으면 중단한다. 별도 폴더는 `--out runs2`로 지정할 수 있다. NumPy·BLAS 차이로 학습 궤적과 전환 시점이 달라질 수 있다.

## 선택 실험 · 가중치 축소와 복원

```sh
python -m pip install -r requirements-mnist.txt
python pretrained.py
```

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) 테스트 1만 장, [MLP](https://huggingface.co/dacorvo/mnist-mlp), [ONNX CNN](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist) 파일을 처음 한 번 내려받는다. 입력 파일의 주소와 해시는 `prepare.py`에 있다. 원본 데이터와 모델 파일은 저장소에 넣지 않았다. 16개 조건의 정확도와 원모델 예측 일치율을 `runs/pretrained.csv`에 쓴다. MLP 입력층의 공간 축소는 96.13%, 픽셀을 섞은 축소는 77.53%다. 축소 이후 복원한 모델의 정확도를 측정했으며 RNN 학습 속도와 별개의 실험이다.

## 자료와 검증 범위

- [독립 검토](review/findings.ko.md)와 [계산 기록](review/audit.txt)은 최초 자료 기준이다. 검토 스크립트는 `python review/audit.py 원본키트경로`로 실행한다. 해당 경로에 원본 CSV 세 개와 `datasets/characters.npz`가 필요하다.
- `results/original/`은 원실험의 `lm.csv` 144행, `budget.csv` 69행, `pretrained.csv` 16행이다. `results/replay/`에는 같은 파일명으로 재실행한 기록과 고정 확장 연장분 `scheduled.csv`, 새 시드 `extra.csv`가 있다. 원래의 16구간 실험과 연장 실험은 같은 초기 궤적을 공유하므로 독립 표본으로 합치지 않는다.
- 원실험 RNN 213행은 시간을 제외하고 정확히 일치했다. MNIST는 두 소수 자리로 저장한 16행이 일치했다. 재실행 환경은 Linux x86-64, Python 3.12.14, NumPy 2.3.5, OpenBLAS 0.3.30, Intel Xeon Platinum 8573C다. 일부 실행이 CPU를 공유했다. 속도 측정이 목적이면 다른 작업을 멈추고 실행 순서를 번갈아 여러 번 측정해야 한다.

## 라이선스

이 저장소의 실험 코드는 [MIT 라이선스](LICENSE)로 배포합니다. 실행 시 별도로 내려받는 데이터셋과 사전 학습 모델에는 각 제공자의 이용 조건이 적용됩니다.
