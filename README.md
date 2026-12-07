# CUDA Matrix Multiplication

**CPU 직렬·Naive CUDA·공유 메모리 Tiled CUDA의 행렬곱 구현과 성능 비교**

같은 행렬곱을 세 가지 방식으로 구현하고, 행렬 크기와 타일 크기에 따른 실행 시간·처리량·정확도를 비교. GPU 병렬화의 효과와 공유 메모리의 데이터 재사용, 작은 입력에서의 실행 오버헤드를 살펴본 프로젝트.

`C++17` · `CUDA` · `Shared Memory` · `Thread Block` · `CUDA Event` · `Python`

| 항목 | 내용 |
| --- | --- |
| 프로젝트 시기 | 2025.03 ~ 2025.06 |
| 당시 실험 환경 | NVIDIA RTX 3070 · CUDA 12.9 · Windows 10 |
| 계산 | FP32 정방행렬 곱셈 `C = A × B` |
| 비교 대상 | CPU 3중 반복문 · 전역 메모리 기반 CUDA · 공유 메모리 타일링 |

[구현 비교](#세-구현의-차이) · [실험 결과](#당시-실험-결과) · [실행 방법](#빌드와-실행) · [측정 기준](docs/benchmark.md) · [커널 설계](docs/kernels.md)

## 세 구현의 차이

| 구현 | 계산 방식 | 살펴본 점 |
| --- | --- | --- |
| Serial CPU | 행·열·내적의 3중 반복문 | 직렬 기준선과 크기에 따른 연산량 증가 |
| Naive CUDA | 스레드 하나가 출력 원소 하나 계산 | 단순 병렬화의 효과와 반복적인 전역 메모리 접근 |
| Tiled CUDA | 입력 타일을 공유 메모리에 올려 블록 내에서 재사용 | 데이터 재사용과 블록 동기화의 비용 |

Tiled 커널은 두 입력 타일의 공유 메모리를 커널 실행 시 동적으로 할당. 타일을 읽은 뒤와 다음 타일로 넘어가기 전에 `__syncthreads()` 수행. 행렬 경계 밖 입력은 0으로 채워 타일 크기의 배수가 아닌 행렬도 처리.

```text
전역 메모리의 A·B 타일
        ↓ 블록 내 스레드가 함께 로드
공유 메모리 [A tile | B tile]
        ↓ 동기화 → 타일 내적 누적 → 동기화
다음 타일 반복 → 출력 C의 원소 기록
```

## 당시 실험 결과

RTX 3070에서 타일 크기 16, 20회 반복으로 작성한 [제출 보고서](docs/reports/matmul-report.pdf)의 결과. 아래 GPU 시간은 메모리 전송을 제외한 커널 실행 시간이며, 현재 실행 코드의 새 측정 결과와는 구분.

![행렬 크기에 따른 평균 실행 시간 비교](docs/figures/coursework-execution-time.png)

| 행렬 크기 | Serial CPU (ms) | Naive CUDA (ms) | Tiled CUDA (ms) |
| --- | ---: | ---: | ---: |
| 64 × 64 | 0.75 | 0.06 | 0.06 |
| 256 × 256 | 46.53 | 0.23 | 0.27 |
| 512 × 512 | 376.39 | 11.05 | 1.77 |
| 1024 × 1024 | 3720.72 | 23.24 | 11.15 |

보고서의 출력 화면에 표시된 반올림 값. CPU 기준선의 성능은 컴파일 옵션과 환경에 영향을 받으므로, 가속 비율을 일반적인 CPU 대비 성능으로 해석하지 않음.

- 작은 행렬에서는 커널 실행 비용으로 CPU가 더 빠른 구간을 관찰.
- 중간 크기에서는 Naive와 Tiled의 차이가 작거나 Naive가 앞서는 경우도 관찰.
- 512 크기에서 Naive의 실행 시간이 크게 증가했고, Tiled에서는 증가 폭이 상대적으로 작았음.
- 타일 8·16·32와 400·440·480·500 크기도 비교. 캐시 스래싱과 점유율을 원인 후보로 검토했으나, 하드웨어 카운터로 확정한 원인은 아님.

[전체 분석과 실험 조건](docs/benchmark.md) · [당시 실행 화면](docs/figures/coursework-terminal.png)

## 빌드와 실행

Linux 또는 WSL에서 **NVIDIA GPU 드라이버, CUDA Toolkit의 `nvcc`, GCC/G++, GNU Make, Python 3** 필요. 기본 빌드는 RTX 3070의 Compute Capability 8.6을 대상으로 구성.

```bash
nvcc --version
nvidia-smi
make -j2
./build/matmul --sizes 4,16,32,64,128,256,512 --tiles 8,16,32 --runs 20
```

기본 `./build/matmul`은 타일 16, 크기 4~1024의 8개 입력, 각 20회 반복. 직렬 CPU 계산을 포함하므로 큰 입력은 실행 시간이 길어질 수 있음.

```bash
# 결과를 CSV로 저장
./build/matmul --sizes 16,64,128,256,512 --tiles 16 --runs 20 --seed 42 --output results.csv

# GPU에서 경계 크기·타일 조합 검증
make test-gpu

# GPU 없이 CPU 기준 구현·오차 판정 검증
make test-cpu
```

다른 GPU 아키텍처는 해당 장치의 Compute Capability에 맞춰 `make clean` 후 `make CUDA_ARCH=숫자`로 빌드. 예: `8.6 → 86`. `nvidia-smi`의 CUDA 표시는 드라이버 지원 버전이며, 컴파일러 설치 여부는 `nvcc --version`으로 확인.

## 측정과 결과 저장

```bash
python3 scripts/run_experiment.py --sizes 4,16,32,64,128,256,512,1024 --tiles 8,16,32 --runs 20
```

실행별 디렉토리에 `measurements.csv`, `environment.json`, `run.log` 저장. 난수 시드, 명령, GPU·드라이버·컴파일러 정보와 실행 상태를 함께 기록.

| CSV 항목 | 측정 범위 |
| --- | --- |
| `compute_ms` | CPU 반복문 시간 또는 CUDA Event로 측정한 커널 시간 |
| `transfer_inclusive_ms` | GPU의 H2D + 커널 + D2H 시간. 메모리 할당은 제외 |
| `gflops` | `2N³ / compute 시간`으로 산출한 처리량 |
| `speedup_vs_cpu_compute` | CPU 계산 시간 / 해당 계산 시간 |
| `verified` · `max_absolute_error` | CPU 결과와 비교한 통과 여부·최대 절대 오차 |

그래프 생성 시에만 Matplotlib 설치.

```bash
python3 -m pip install -r scripts/requirements.txt
python3 scripts/plot_results.py results/runs/<실행 디렉토리>/measurements.csv --tile 16 --out results/figures
```

## 검증 구성

- **CPU 검사:** 알려진 2×2 곱셈, 17×17 단위행렬, 난수 시드 재현성, 절대·상대 오차, NaN·무한대 실패 처리.
- **GPU 검사:** `--verify-only`에서 크기 1·4·15·16·17·31·32·33·65, 타일 8·16·32, Naive·Tiled 조합 **54개**를 CPU 결과와 비교.
- **GitHub Actions:** CUDA 12.9.1 개발 이미지에서 CUDA·C++ 컴파일, CPU 검사, CLI·Python 구문 검사. GPU 런타임 검증은 NVIDIA GPU가 있는 환경에서 별도 실행.

## 코드 구성

| 경로 | 역할 |
| --- | --- |
| [src/cpu.cpp](src/cpu.cpp) | 직렬 행렬곱, 입력 생성, 부동소수점 결과 비교 |
| [src/kernels.cu](src/kernels.cu) | Naive·Tiled 커널과 실행 구성 |
| [src/benchmark.cu](src/benchmark.cu) | 옵션, 워밍업, 반복 측정, CSV 출력 |
| [include/cuda_support.cuh](include/cuda_support.cuh) | CUDA 오류 처리와 버퍼·이벤트 수명 관리 |
| [scripts/](scripts/) | 실험 기록과 그래프 생성 |
| [coursework/matmul.cu](coursework/matmul.cu) | 당시 코드 원본 |
| [docs/reports/matmul-report.pdf](docs/reports/matmul-report.pdf) | 당시 제출 보고서 |

## 배운 점

- **병렬화와 데이터 재사용의 차이:** 스레드를 늘리는 것과 전역 메모리 접근을 줄이는 것은 다른 최적화 과제. 공유 메모리의 이점은 입력 크기와 재사용량에 따라 달라짐.
- **타일 크기의 절충:** 타일을 키우면 재사용량이 늘지만, 블록당 스레드·공유 메모리 사용량과 동기화 비용도 함께 고려해야 함.
- **성능 비교의 기준:** 커널 실행 시간과 메모리 전송 포함 시간, CPU 빌드 조건을 구분해야 가속 비율의 의미를 설명할 수 있음.
- **측정과 원인 분석의 구분:** 성능이 급격히 달라지는 구간을 찾아 추가 실험으로 범위를 좁히고, 측정하지 않은 내부 동작은 가설로 남기는 태도.
