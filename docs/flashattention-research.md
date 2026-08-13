# FlashAttention 조사 정리

> 작성일: 2026-08-13

## 1. 개요

**FlashAttention**은 Tri Dao 등이 2022년에 발표한 **IO-aware(메모리 입출력 인지형) 정확한(exact) 어텐션 알고리즘**입니다. 근사(approximation) 없이 표준 어텐션과 수치적으로 동일한 결과를 내면서도, GPU 메모리 계층 간 데이터 이동을 최소화하도록 계산 순서를 재구성하여 속도와 메모리 효율을 크게 개선했습니다. 현재 GPT류 LLM 학습/추론의 사실상 표준 어텐션 커널로 자리잡았습니다.

## 2. 배경: 왜 필요한가

- Transformer의 셀프 어텐션은 시퀀스 길이 N에 대해 **시간·메모리 복잡도가 O(N²)** 입니다. 긴 시퀀스에서 느리고 메모리를 많이 소모합니다.
- 기존 최적화 연구들은 FLOPs(연산량) 감소에 집중했지만, 실제 병목은 연산이 아니라 **GPU HBM(고대역폭 메모리) ↔ 온칩 SRAM 간의 읽기/쓰기(IO)** 였습니다.
  - 표준 구현은 N×N 크기의 어텐션 행렬 S = QKᵀ와 softmax(S)를 HBM에 통째로 저장했다가 다시 읽습니다.
- FlashAttention의 핵심 통찰: **어텐션 알고리즘을 IO-aware하게 설계**하면, 연산량은 같아도 메모리 접근 횟수를 줄여 실질 속도를 크게 높일 수 있다는 것입니다.

## 3. FlashAttention v1 (2022) — 핵심 원리

논문: [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)

### 3.1 핵심 기법

1. **타일링(Tiling)**
   - Q, K, V 행렬을 블록 단위로 쪼개서 온칩 SRAM에 올려 계산합니다.
   - 외부 루프에서 K, V 블록을 SRAM에 로드하고, 내부 루프에서 Q 블록을 로드해 어텐션을 계산한 뒤 결과만 HBM에 씁니다.
   - N×N 어텐션 행렬 전체를 HBM에 구체화(materialize)하지 않습니다.

2. **온라인 소프트맥스(Online Softmax)**
   - softmax는 원래 전체 행을 봐야 정규화가 가능하지만, 블록별로 최대값과 정규화 상수를 **누적 갱신(rescaling)** 하는 방식으로 한 번의 순회로 정확하게 계산합니다.

3. **재계산(Recomputation)**
   - 역전파(backward) 시 필요한 어텐션 행렬을 저장하지 않고, softmax 정규화 통계량만 저장했다가 SRAM에서 다시 계산합니다.
   - 추가 FLOPs가 들지만 HBM 접근이 줄어 오히려 더 빠릅니다.

4. **커널 융합(Operator Fusion)**
   - matmul → softmax → matmul을 하나의 CUDA 커널로 융합해 중간 결과의 HBM 왕복을 제거합니다.

### 3.2 효과

- 표준 어텐션 대비 **HBM 접근 횟수가 이론적으로 최적** 수준으로 감소.
- 일반적인 시퀀스 길이에서 **5~7배 빠른 어텐션**, 메모리 사용량은 O(N²) → **O(N)** (시퀀스 길이에 선형).
- BERT 학습 15% 가속, GPT-2 학습 최대 3배 가속 등 end-to-end 학습 속도 개선.
- 근사 기법(Sparse/Linear Attention)과 달리 **정확도 손실이 전혀 없음**.

## 4. FlashAttention-2 (2023) — 병렬화·작업 분배 개선

논문: [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691)

### 4.1 문제의식

v1은 A100에서 이론 최대 FLOPs/s의 **25~40%** 밖에 활용하지 못했습니다. 원인은 스레드 블록/워프 간 작업 분배가 비효율적이어서 점유율(occupancy)이 낮거나 공유 메모리 읽기/쓰기가 불필요하게 많았기 때문입니다.

### 4.2 개선 사항

1. **비-matmul FLOPs 감소** — GPU의 Tensor Core는 matmul에 특화되어 있으므로, rescaling 등 비-matmul 연산을 알고리즘 차원에서 줄임.
2. **시퀀스 길이 방향 병렬화** — 배치·헤드 수가 작은 긴 시퀀스에서도 SM(멀티프로세서)을 충분히 활용하도록 시퀀스 차원까지 스레드 블록을 분배.
3. **워프 간 작업 분배 개선** — 워프 간 통신·동기화를 줄여 공유 메모리 접근 감소 (K/V 분할 → Q 분할 방식으로 변경).

### 4.3 효과

- v1 대비 **약 2배 속도 향상**, A100에서 이론 최대치의 **50~73%** 도달 (GEMM 효율에 근접).
- PyTorch 2.2부터 `scaled_dot_product_attention`(SDPA)의 백엔드로 통합됨.

## 5. FlashAttention-3 (2024) — Hopper(H100) 특화

논문: [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv:2407.08608)](https://arxiv.org/abs/2407.08608)

### 5.1 문제의식

FA-2는 H100에서 이론 최대치의 **35%** 활용에 그쳤습니다. Hopper 세대의 신기능(TMA, WGMMA, FP8)을 쓰지 않았기 때문입니다.

### 5.2 3대 핵심 기법

1. **워프 특화(Warp-specialization)를 통한 비동기 실행** — 워프 그룹을 생산자(TMA로 데이터 프리페치)와 소비자(matmul·softmax 연산)로 역할 분리하여 메모리 전송과 연산을 2단계 파이프라인으로 중첩.
2. **블록 단위 matmul-softmax 인터리빙(핑퐁 스케줄링)** — Tensor Core(matmul)와 특수 함수 유닛(exp) 연산을 교차 배치해 유휴 시간 제거.
3. **FP8 저정밀 지원** — 블록 양자화(block quantization)와 비간섭 처리(incoherent processing)로 FP8의 수치 오차를 억제.

### 5.3 효과

- H100에서 FA-2 대비 **1.5~2.0배 속도 향상**, BF16 기준 최대 **840 TFLOPs/s (75~85% 활용률)**.
- FP8에서는 **약 1.2 PFLOPS**에 근접하며, 기존 FP8 어텐션 대비 수치 오차 **2.6배 감소**.

## 6. FlashAttention-4 (2026) — Blackwell(B200) 특화

논문: [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv:2603.05451)](https://arxiv.org/abs/2603.05451) (2026년 3월 발표)

### 6.1 핵심 혁신

- **핑퐁 파이프라인**으로 MMA(행렬곱)와 softmax를 중첩.
- **지수함수(exp)의 소프트웨어 에뮬레이션** — 다항식 근사로 MUFU(특수함수유닛) 병목을 우회.
- Blackwell의 **TMEM(텐서 메모리)** 과 **2-CTA MMA 모드**로 backward 시 공유 메모리 트래픽 감소.
- **조건부 온라인 softmax rescaling** — rescaling을 크리티컬 패스에서 제거.
- 인과 마스킹·가변 시퀀스 길이를 위한 **LPT(최장처리시간 우선) 타일 스케줄러**.
- **CuTe-DSL**(CUTLASS의 Python 커널 DSL)로 구현되어 C++ 템플릿 대비 컴파일 시간 20~30배 단축.

### 6.2 효과

- B200(BF16)에서 최대 **1,605 TFLOPs/s (71% 활용률)** — cuDNN 9.13 대비 1.3배, Triton 대비 2.7배 빠름.
- PyTorch **FlexAttention** API가 Hopper/Blackwell에서 FA4를 백엔드로 지원 — 커스텀 어텐션 변형을 Python 함수로 작성하면 FA4 커널로 JIT 컴파일 (기존 Triton 백엔드 대비 1.2~3.2배 가속).

## 7. 버전별 요약 비교

| 구분 | FA-1 (2022) | FA-2 (2023) | FA-3 (2024) | FA-4 (2026) |
|---|---|---|---|---|
| 주 타깃 GPU | Ampere(A100) | Ampere/Ada | Hopper(H100) | Blackwell(B200) |
| 핵심 기법 | 타일링, 온라인 softmax, 재계산 | 병렬화·작업분배 개선 | 비동기(TMA/WGMMA), FP8 | 핑퐁 파이프라인, exp 에뮬레이션, TMEM |
| 하드웨어 활용률 | 25~40% (A100) | 50~73% (A100) | 75~85% (H100) | ~71% (B200) |
| 대표 처리량 | — | ~230 TFLOPs/s급 | 840 TFLOPs/s (BF16), ~1.2 PFLOPS (FP8) | 1,605 TFLOPs/s (BF16) |
| 정밀도 | FP16/BF16 | FP16/BF16 | +FP8 | FP16/BF16 (FP8 계승) |

## 8. 실무 활용 방법

### 8.1 PyTorch 내장 SDPA (가장 간단)

```python
import torch.nn.functional as F
# PyTorch 2.2+ 는 내부적으로 FlashAttention-2 백엔드를 자동 선택
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

### 8.2 flash-attn 라이브러리 (공식 구현)

```python
from flash_attn import flash_attn_func
out = flash_attn_func(q, k, v, causal=True)
```

- 요구사항: Linux, PyTorch 2.2+, CUDA 12+, NVIDIA Ampere/Ada/Hopper GPU, head dim ≤ 256 (FP16/BF16).
- 2026년 기준 안정판은 v2.8.x 계열이며, FlashAttention-4는 베타(prerelease) 배포 중.
- AMD GPU는 ROCm용 Flash Attention 포팅으로 지원.

### 8.3 상위 프레임워크

- Hugging Face Transformers: `attn_implementation="flash_attention_2"` 옵션.
- vLLM, TensorRT-LLM 등 주요 추론 엔진에 기본 내장.
- 커스텀 어텐션 변형이 필요하면 PyTorch **FlexAttention** 사용 권장.

## 9. 한계 및 주의점

- **GPU 세대 종속성**: 각 버전이 특정 아키텍처에 최적화되어 있어, 세대가 바뀌면 커널을 다시 설계해야 함 (FA-3는 Hopper 전용 기능, FA-4는 Blackwell 전용 기능 사용).
- **정확도는 동일하지만 결정성은 아님**: 부동소수점 누적 순서가 달라 표준 구현과 비트 단위로 같지는 않음 (수학적으로는 동일).
- head dimension, 마스크 형태 등 지원 범위 제약이 버전별로 존재.
- 시퀀스 길이에 대한 **계산 복잡도 자체는 여전히 O(N²)** — IO를 최적화한 것이지 연산량을 줄인 것이 아님 (연산량 감소는 Sparse/Linear Attention 등 별도 계열).

## 10. 참고 자료

- [FlashAttention 논문 (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 논문 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) / [Hazy Research 블로그](https://hazyresearch.stanford.edu/blog/2023-07-17-flash2)
- [FlashAttention-3 논문 (arXiv:2407.08608)](https://arxiv.org/abs/2407.08608) / [Tri Dao 블로그](https://tridao.me/blog/2024/flash3/) / [PyTorch 블로그](https://pytorch.org/blog/flashattention-3/)
- [FlashAttention-4 논문 (arXiv:2603.05451)](https://arxiv.org/abs/2603.05451) / [Lambda 블로그](https://lambda.ai/blog/flashattention-4-gives-the-nvidia-blackwell-platform-its-most-optimized-attention-kernel-yet)
- [PyTorch SDPA 튜토리얼](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)
- [PyTorch 2.2 릴리스 노트 (FlashAttention-2 통합)](https://pytorch.org/blog/pytorch2-2/)
- [Hugging Face: FlashAttention 해설](https://huggingface.co/blog/garg-aayush/flash-attention)
