# HI-MGN-V 논문 진행 상황

최종 갱신: 2026-12-04 저녁 (숫자 출처 정책 변경과 표 대응표 추가; 실행 상태 표는 09:20 aarl 확인 기준)

## 현재 위치

```
M0 설계 ─ M1 contribution ─ M2 실행 기반 ─ [M3 epoch 수 결정] ─ M4 본 학습 ─ M5 채점 ─ M6 결과 섹션 ─ M7 인용·공개 ─ M8 투고
   ✅            ✅               ✅                ▲ 지금                대기          대기          대기          일부 완료       대기
```

**지금 하는 일은 두 가지다.**

1. **epoch 수는 120으로 정했다 (M3, 12-04 사용자).** B300 r17이 모두 120 epoch 체크포인트를 쓰므로 aarl의 그림용 실행(seed 42)도 120 epoch로 돌린다. 남은 일은 B300 r16/r17 결과로 표를 채우는 것이다.
2. **baseline이 실패하는 원인 확인 (M5b).** 같은 데이터를 약 1k 노드로 줄여, local latent 모델이 메쉬 크기 때문에 실패하는지 본다.

## 돌고 있는 것

| 작업 | 위치 | 진행 | 끝나는 예상 시점 |
| --- | --- | --- | --- |
| hybrid_base_s42, hybrid_base_e240_s42 | aarl | **12-04 17:21 사용자 지시로 삭제** (aarl scheduler 세션이 출력과 `.resume`를 지움). 12-02 13:10에 69/120, 68/240 epoch에서 멈춰 있었음 | 그림용 hybrid seed 42는 120 epoch를 처음부터 다시 돌려야 함. 시작 시점과 카드는 aarl scheduler 세션이 사용자와 정함 |
| 1k 실행 7개 | aarl, 로컬 2080S | **모두 끝남** (aarl 큐 12-02 10:32 비었음, SAR long은 로컬에서 끝남) | 결과는 아래 표 |
| sar_s42 (본 크기, 원 논문 Wing 설정 그대로) | aarl GPU 1 (큐) | **12-04 09:13 처음부터 다시 시작.** epoch 상한을 원 논문대로 바꿈: VAE·SAR 모두 상한 없음(1e6), LR 기준으로만 멈춤. 이전 실행(상한 3000/2000, SAR 단계 ~300 epoch까지)은 `output/aarl_3090/backup_1204/sar_s42_cap3000` | LR이 언제 내려갈지 몰라 끝을 예상할 수 없음. VAE 약 17초/epoch, SAR 단계 약 5.3분/epoch |
| ldgn_s42 (본 크기, 원 논문 Wing 설정 그대로) | aarl GPU 2 (수동 실행, 큐 상태 manual) | **12-04 09:11 처음부터 다시 시작.** 상한을 원 논문대로 VAE 5000, LDGN 50000으로 바꿈(LR 기준 정지는 그대로). GPU 2는 SDFFlow와 같이 써서 여유가 약 13 GB라 큐 기준(20 GB)에 못 미쳐 `/data/Lee/lee_scratch/prof_1204/run_ldgn_s42_wing.sh`로 직접 돌림. activation checkpointing으로 약 9 GB. 이전 실행(VAE ~1000/3000)은 `backup_1204/ldgn_s42_cap3000` | VAE 5000 × 약 83초 ≈ 4.8일, LDGN 단계 약 8시간 이상 → 빨라도 12-09 무렵 |
| sar_s43, ldgn_s43, sar_s44, ldgn_s44 | aarl 큐 | **12-04 큐에서 뺌** (aarl은 seed 42만 돌린다는 정책; sar_s43은 17:21에 중단). s43, s44는 B300 r17에서 돌림 | - |
| **B300 r16** | B300 135 | **설정만 만듦, 실행 전** | 120 epoch 약 33시간, 240 약 47시간, 전체 약 70시간 (추정) |

- B300 r16은 aarl과 같은 설정을 B300에서 seed 3개씩, 18개를 한꺼번에 돌린다 (대기열 없음).
  - hybrid를 60, 120, 240, 360 epoch로 학습한다.
  - global과 local은 120 epoch로 학습한다.
  - aarl이 붐벼서 epoch 결정(결정 1)도 이제 r16 결과로 한다.
- aarl 큐에는 LDGN·SAR의 s42–44만 풀어 두었다. 나머지 13개는 결정 1을 기다린다.
- (12-04 변경) r16/r17 결과는 논문 표의 숫자로 쓴다 (아래 "숫자 출처" 절). 결과는 사용자가 타이핑해서 보내준다.
- 실행 순서: push → B300에서 pull → `bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r16/run_135.sh`

## 1k 데이터 결과 (모두 끝남, seed 42 하나, inference set 16형상)

| 모델 | W₂^QoI (RMS) | 𝓡 (1 = FE 수준) | W₂^joint (FE끼리 0.90) | 형상 156 W₂^joint (FE 1.11) |
| --- | --- | --- | --- | --- |
| **SAR long** (HI-MGN-V와 같은 학습량) | **0.68** | **0.87** | **0.96** | 1.17 |
| HI-MGN-V local | 0.85 | 0.95 | 1.06 | 1.85 |
| HI-MGN-V hybrid | 0.97 | 1.52 | 1.02 | 1.30 |
| SAR (원 논문 방식) | 0.98 | 2.02 | 1.36 | 3.97 |
| LDGN (원 논문 방식) | 1.15 | 2.12 | 1.24 | 2.50 |
| LDGN long (같은 학습량) | 1.24 | 1.97 | 1.22 | 2.36 |
| HI-MGN-V global | 1.63 | 1.45 | 1.68 | 5.79 |

W₂^QoI와 W₂^joint는 낮을수록 좋다. 𝓡(sample realism)은 낮을수록 좋은 값이 아니라 **1에 가까울수록** 좋다. 1보다 작으면 생성 결과가 FE 결과끼리보다 더 가깝게 붙어 있다는 뜻이고, 평균장으로 뭉개진 경우에도 이렇게 나온다. 그래서 W2와 함께 읽는다. 형상별 값은 각 실행의 `field_scores.txt`에 있다. 정의는 `configs/MeshGraphNets_Variational/hyperparameter_sweep/field_scores.py` 맨 위 설명에 있다.

- 원 논문 방식은 LR이 더 내려가지 않으면 멈춘다. SAR와 LDGN은 이 방식으로 HI-MGN-V 학습량의 약 1/5만 보고 멈췄다.
- **1k에서 나온 사실:**
  - local latent 모델(SAR long, HI-MGN-V local)이 가장 좋고, global이 가장 나쁘다.
  - SAR는 학습량을 맞추면 크게 좋아진다 (필드 W2 1.36 → 0.96). LDGN은 거의 그대로다 (1.24 → 1.22).
  - 형상 156은 거의 모든 모델에서 가장 나쁘다. SAR long과 hybrid만 FE 수준에 가깝다.
- **해석:** "local만 쓰는 모델은 메쉬가 크기 때문에 실패한다"는 쪽과 맞는다. 1k에서는 local이 잘 된다.
  - "global이 크기 문제를 없앤다"는 문장은 쓸 수 없다. 1k에서 global이 가장 나쁘다.
  - 크기 때문이라는 것은 본 크기 결과(M5)와 비교해야 확정된다.

## 정해야 할 것

### 결정 1. 본 학습의 epoch 수 — **12-04 정함: 120 epoch** (사용자: "r17은 120epoch니깐 우리 aarl에서도 120epoch돌리면 되겠다")

아래는 결정 전의 검토 기록이다. r16의 60/240/360 epoch 결과는 이제 참고용이다.

- **다른 논문들은 학습량을 숫자 하나로 고정하고 그 숫자를 적는다.**
  - TurbDiff: seed 3개, 10 epoch
  - EPNS: 과제마다 고정 epoch (180, 40000)
  - Graph-EFM: 단계별 epoch 표
  - GenCFD: 데이터셋마다 고정 gradient step, 모델 하나에 72–120시간
- 모델마다 따로 조정한 논문은 찾지 못했다.
- **추천: 120 epoch.**
  - r16의 120 epoch 결과(seed 3개)의 held-out 150–157 W2가 r15 base의 seed 범위(45–69, 평균 59) 안에 들면 120으로 간다.
  - r16의 240 epoch 결과가 120보다 분명히 좋으면 240으로 간다.
  - r16 시작 후 약 33시간이면 120 결과가, 약 47시간이면 240 결과가 나온다.
- 이유: 240이면 본 학습이 약 20일 걸리고, 120이면 약 10일이다.
- 주의: 120으로 시작한 뒤 240이 분명히 낫다고 나오면 다시 돌려야 한다.

### 결정 2. 본 실험에서 LDGN과 SAR의 학습량 — **12-04 정함: 원 논문 Wing 설정 그대로 (epoch 상한도 원 논문 값)**

아래는 정하기 전에 쓴 기록이다. s42는 이 설정으로 다시 시작했고 s43, s44를 같은 설정으로 큐에 넣었다.

**12-04 저녁 다시 확인: SAR는 상한 없이 그대로 둔다 (사용자: "C").** aarl scheduler 세션이 알려 준 상황은 다음과 같다.

- sar_s42의 VAE 단계가 1931 epoch인데 LR이 아직 1e-4다. 학습 loss가 250 epoch마다 15–20%씩 계속 내려가서 (999 epoch 2.63e-4 → 1913 epoch 1.19e-4) LR을 낮추는 조건이 한 번도 걸리지 않았다.
- 멈추려면 조건이 두세 번 걸려야 하므로 VAE 단계만 며칠에서 몇 주가 더 걸릴 수 있고, 그 뒤에 SAR 단계가 있다.
- 선택지는 A (HI-MGN-V와 같은 학습 샘플 수 = 7680 epoch에서 멈춤), B (LDGN 원 코드의 VAE 상한 5000 epoch), C (상한 없음)였고 C로 정했다.
- 따라서 SAR 행은 aarl과 B300 r17 모두 언제 채워질지 모른다. 표는 SAR 행을 비워 둔 채 먼저 채운다.

지금 본 크기 LDGN/SAR 설정은 원 논문 방식이라 HI-MGN-V보다 훨씬 적게 학습한다. 선택지는 둘이다.

- (a) 원 논문 방식 그대로 둔다.
- (b) HI-MGN-V와 같은 샘플 수로 학습한다. 1k의 `_long`과 같은 방식이다.

**다른 논문들이 한 방식:**
- SAR 논문: 자기 학습 방식(LR이 내려가지 않으면 멈춤)을 Transolver baseline에도 그대로 적용했다.
- EPNS: baseline PNS를 자기 모델과 같은 180 epoch, 같은 KL 일정으로 학습했다.
- GenCFD: 결정론적 baseline을 자기 모델과 같은 샘플 수로 학습했다.
- LDGN: baseline을 같은 층 수, 비슷한 파라미터 수로 맞췄다.

모두 baseline을 자기 모델과 같은 조건으로 돌렸다.

**추천: (b) 같은 샘플 수.**
- 원 논문 방식 결과는 appendix에 한 줄로 남긴다.
- 1k 결과(12-04): SAR는 `_long`이 분명히 낫고 (필드 W2 1.36 → 0.96), LDGN은 차이가 거의 없다 (1.24 → 1.22). (b)를 뒷받침한다.
- 결론: (a)를 골랐다. 단, 원 논문의 epoch 상한(LDGN VAE 5000 / LDGN 50000, SAR 1e6)까지 그대로 쓴다.

### 결정 3. baseline 실패 원인을 논문에 어떻게 쓸지 (1k 결과가 모두 나온 뒤, 12-04 무렵)

- 1k에서 global이 local보다 나쁘면 "global이 크기 문제를 없앤다"는 문장은 쓸 수 없다.
- 그때 쓸 수 있는 문장은 "local만 쓰는 모델은 메쉬가 커지면 실패한다"까지다.
  - 이것도 전체 크기 결과(M5)와 비교해야 확정된다.
- **추천:** 1k hybrid 결과까지 보고, 사실로 나온 만큼만 쓴다.
- **12-04 합의 (사용자 "ㅇㅇㅇ"):** 본 크기 LDGN/SAR s42 결과(빨라도 12-09)와 Table 2를 본 뒤 정한다. 그때까지의 방침은 아래와 같다.
  - 1k 결과는 appendix 표 하나로 넣는다.
  - 본문에는 "작은 메쉬에서는 local latent 모델도 FE 산포를 재현한다"는 관찰까지만 쓴다.
  - 원인을 단정하는 문장은 본 크기 결과가 뒷받침할 때만 넣는다.
  - 주의 1: SAR는 학습량에 민감하다 (1k에서 1.36 → 0.96). 원 논문 상한으로 다시 돌린 본 크기 SAR가 잘 되면 "크기 때문"이라는 설명은 약해진다.
  - 주의 2: 1k에서 hybrid는 local보다 낫지 않다 (W₂^joint 1.02 vs 1.06, 𝓡 1.52 vs 0.95). contribution (2)는 본 크기 Table 2로 보여야 한다.

## 숫자 출처 (12-04 변경)와 표 대응표

사용자 결정(12-04, 다른 세션에서): "논문에서 결과를 가시화할필요 없는것들은 다 돌리면 될것같은데". 근거 기록은 `configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/README.md`.

| 논문에 들어가는 것 | 출처 |
| --- | --- |
| tab:main, tab:ablation의 점수 (seed 42/43/44 평균) | B300 r16 (hybrid/global/local, 120 epoch), r17 (no prior, det, det ensemble, SAR, LDGN, 필드 점수) |
| 그림 (형상별 히스토그램, 필드 그림) | aarl, seed 42 |
| tab:cost (속도, VRAM) | aarl RTX 3090 |

brief 출력과 표의 칸 (값은 모두 ×100으로 타이핑되어 온다). 12-04 17:39 기준 `r16/brief.py`, `r17/brief.py`:

| 표의 칸 | 어디서 오는가 | 상태 |
| --- | --- | --- |
| W₂^QoI, hybrid / global / local | r16 line 2의 `e120`, `g`, `l`: 범위 밖 150–157 / 범위 안 200–207 / seed max−min 밖 / 안 | 반영됨 |
| W₂^QoI, no prior / det / SAR / LDGN / ensemble | r17 line 2의 `np`, `det`, `sar`, `ldgn`, `ens` | 반영됨 |
| W₂^QoI, FE results alone | r17 line 2의 `fq` (128 대 128, 밖 / 안) | 반영됨 |
| 𝓡, W₂^joint, 모든 행 | r17 line 4: 설정마다 𝓡 밖 / 안 / W₂ 밖 / 안. `hyb`만 `~` 뒤에 seed max−min | 반영됨 |
| W₂^joint, FE results alone | r17 line 4의 `fe` (밖 / 안) | 반영됨 |
| HI-MGN ensemble, 𝓡 / W₂^joint | r17 line 4의 `ens` | 반영됨 |
| **표에 넣는 W₂^QoI (같은 표본 수)** | 각 항목의 `\|a/b` (밖 / 안): 분할마다 생성 128개를 무작위로 골라 나머지 FE 128개와 비교. hybrid/global/local은 r16 line 2 (`e120`은 `~` 뒤에 seed max−min), 나머지는 r17 line 2. SAR/LDGN은 `fields_sar/ldgn` 작업(형상당 256개)에서 온다. `fq`와 같은 조건 | 스크립트 반영됨 (요청 5). B300에서 다시 채점해야 값이 나옴 |
| **Latent from the posterior encoder** | r17 line 2의 `post a/b` (QoI, 128 대 128), line 4의 `post` (𝓡 밖 / 안 / W₂ 밖 / 안, `field_scores.py --paired`). 완벽한 encode/decode면 𝓡 = 100, W₂ = `fe` | 스크립트 반영됨 (요청 6). 새 실행 `r17/run_135_c.sh` (GPU 5/6/7, 추론만) 필요. 실행 시점은 r17 세션이 사용자와 정함 |

각 항목의 앞 숫자 넷(전체 표본 W₂^QoI와 seed 편차)은 r9–r15와 이어 보는 용도이고 표에는 넣지 않는다.

**표 채우기 도구:** `python paper/HI-MGN-V/fill_tables.py typed.txt` (타이핑된 두 블록을 그대로 넣은 파일). 두 표의 LaTeX 행을 안 → 밖 순서로 찍고, tab:main의 굵게/밑줄, hybrid의 seed 편차, 빈 칸을 함께 알려 준다. brief 예시 줄로 시험함.

**B300에서 해야 숫자가 나오는 것 (r17 세션 안내, 12-04):**

1. pull 뒤 다시 채점: `$MGNV_PYTHON configs/MeshGraphNets_Variational/hyperparameter_sweep/plots.py r16 --no-loss`, 같은 것을 `r17`로, 그 다음 `r17/ensemble.py`. 그 전에는 `|-/-`로 찍힌다.
2. posterior encoder 행: `r17/run_135_c.sh`.
3. `fields_sar/ldgn`: 아직 시작 전이면 pull만 하면 되고, 이미 끝났으면 다시 돌려야 `|a/b`가 나온다.
4. 세 lane(a: `run_135.sh`, b: `run_135_b.sh`, c)이 모두 끝난 뒤 `r16/brief.py`와 `r17/brief.py`를 찍어 둘 다 타이핑해 보낸다. 1번 다시 채점은 pull 전에 끝난 작업(r16 전부, r17 noprior 등)에 필요하고 여러 번 돌려도 된다.

표의 열 순서는 범위 안 → 범위 밖이고 brief는 밖 → 안이다. 채울 때 순서를 바꿔 넣는다.

요청 1–4(범위 분리, FE alone, seed 편차, ensemble 필드 점수)는 r17을 만든 세션(ai-cae4all-51)이 12-04 17:27에 반영했다. 요청 5–7도 같은 날 17:39에 반영됐다 (git 반영과 B300 pull은 사용자 몫).

표를 채울 때 논문에서 같이 고칠 것:

- **집계 방식.** 𝓡은 형상 평균, 두 W₂는 형상에 대한 RMS, 분할 200개의 중앙값, seed 평균이다. tab:main 캡션은 지금 "mean over geometries"라고만 쓴다.
- **draw 수.** 표의 세 점수 모두 생성 128개와 FE 128개를 비교한 값이 된다 (𝓡은 생성 256개 전부를 기준 절반 128개와 비교). 생성 수는 HI-MGN-V와 HI-MGN이 QoI용으로 FE 한 건당 4개, 필드용으로 1개이고 SAR/LDGN은 FE 한 건당 1개다. Metrics 문단의 "For every FE analysis, 4 fields are generated"는 이에 맞게 고친다.
- **HI-MGN과 ensemble의 채점 (요청 7).** HI-MGN은 imperfection을 받지 않으므로 한 형상의 답이 하나다. 생성 128개가 모두 같은 필드이고, 평균장 모델로 채점된다. ensemble은 형상당 서로 다른 답이 3개(seed당 하나)이고, 분할마다 합친 집합에서 128개를 무작위로 고른다. 캡션이나 Compared models 문단에 한 문장으로 적는다.
- **posterior encoder 행의 설명.** FE 결과 절반을 encode/decode한 필드를 나머지 절반과 비교한 값이라는 것을 ablation 문단에 적는다.
- **epoch 수.** 120으로 정했다 (결정 1). r17과 aarl 그림용 실행이 모두 120 epoch이므로 tex의 `TODO(decision)`은 표를 채울 때 지운다.
- **장비 이름.** B300의 GPU 모델명은 논문에 넣지 않는다 (12-04 사용자: "안넣어도돼"). B300은 `use_checkpointing False`, aarl은 True이고 그 밖의 학습 설정은 같다.
- tex 주석 "No B300 number may be used in this paper", "fill from the aarl runs"는 표를 채울 때 함께 고친다.

### 그림과 tab:cost 자료 (aarl, seed 42; aarl scheduler 세션 답, 12-04 저녁)

- **실행 상태:** himgn_det_s42는 GPU 0에서 9/120 epoch (12-06 02:00 무렵 끝날 예정), sar_s42는 GPU 1, ldgn_s42는 GPU 2 (VAE 단계 12-10 무렵까지). global → local → hybrid (120 epoch)는 카드에 20 GB 이상 비면 이 순서로 시작한다.
- **12-05 밤 변경 (aarl scheduler 세션):** 사용자가 gdo case 2 SDFFlow 실행(약 10 GiB, 3.5~4일)에 먼저 비는 카드를 주기로 했다. 그 카드는 himgn_det_s42가 끝나는 GPU 0일 가능성이 높다 (12-05 23:40 무렵, 이어서 필드 추론은 자동). global → local → hybrid는 그 뒤에 20 GB 이상 비는 첫 카드를 기다리므로 case 2가 끝나는 12-09 무렵이나 sar_s42·ldgn_s42가 끝날 때까지 밀릴 수 있다. 그림이 더 일찍 필요하면 사용자가 배치를 바꿔야 한다.
- **12-05 밤 우선순위 (사용자):** "global, local, hybrid 이게 최우선이야 HI-MGN-V가 우선, GDO가 후순위". 먼저 비는 카드는 global → local → hybrid (모두 120 epoch) 순으로 주고 gdo case 2는 그 뒤로 미루도록 aarl scheduler 세션에 전했다. 이미 도는 작업은 건드리지 않는다.
- **새 일정 (aarl scheduler 답, 12-05 23:07):** 셋 다 GPU 0에서 차례로 돈다 (GPU 1·2는 sar_s42·ldgn_s42 때문에 며칠간 20 GB가 비지 않는다). global 12-06 00:00~00:30 시작 → 12-07 06:00 무렵 끝, local → 12-08 12:00 무렵 끝, hybrid → 12-09 18:00 무렵 끝. 각 실행 뒤 필드 추론은 자동 (`KEEP_ROLLOUTS=1`). gdo case 2는 GPU 3만 바로 쓸 수 있고 GPU 0~2는 이 셋이 모두 시작한 뒤에 쓴다. 추론 config의 `training_epochs 240`은 추론 코드가 읽지 않아 그대로 뒀다.
- **12-06 00:48:** himgn_det_s42 학습과 주 추론이 끝났다 (`output/aarl_3090/himgn_det_s42/infer/`; 16개 형상의 W₂^QoI RMS 3.33, 표본 전체 기준이며 산포는 0). 필드 추론은 곧 자동으로 돈다 (/data 386 GB 여유, rollout 모두 보존). global_base_s42가 GPU 0에서 시작했다 (12-07 06:00~07:00 끝 예상).
- **12-06 02:47:** himgn_det_s42 필드 추론 완료 (`output/aarl_3090/himgn_det_s42/infer_fields`, `field_scores.txt`와 rollout 전부, 8.7 GB). global_base_s42는 첫 두 epoch가 1883초, 1727초로 계획(약 900초)의 두 배다 (VRAM 최대 18.5 GB). 이대로면 120 epoch에 약 60시간이라 global이 12-08 13:00 무렵, 셋 모두는 12-13 무렵에 끝난다. 필드 추론과 gdo_T2/T3가 카드를 같이 쓴 영향이 섞여 있어, scheduler가 epoch 2 뒤에 다시 재서 예상 시각을 보내기로 했다.
- **12-06 새벽, 고친 예상 (aarl scheduler):** epoch 2는 1618초 (필드 추론 없이). GPU 0의 연산을 gdo_T2/T3와 나눠 쓰는 것이 원인이고 (SM 100%, CPU는 80 중 16.6이라 데이터 로더는 아님), T2/T3가 12-06 19~21시에 끝나면 빨라질 것으로 본다 (단독 속도는 아직 못 쟀고 1200~1600초/epoch로 가정). 끝 예상: global 12-07 23:00 ~ 12-08 08:00, local 12-09 15:00 ~ 12-10 13:00, hybrid 12-11 07:00 ~ 12-12 18:00 (hybrid는 더 느릴 수 있다). 다른 카드는 그 전에 20 GB가 비지 않는다. T2/T3가 끝난 뒤 다시 잰다.
- **12-06 낮 (aarl scheduler):** 사용자가 GPU 3을 local/hybrid에 쓰도록 승인했다. gdo t1024가 끝나고 (12-09 오후 ~ 12-10) GPU 3에 20 GB가 비면 대기 중인 local/hybrid 중 첫 번째가 거기서 시작한다. GPU 0~2 큐는 그대로라 먼저 비는 카드가 다음 작업을 받는다. 예상: local은 global 뒤 GPU 0 (12-08 아침 무렵 시작), hybrid는 t1024 뒤 GPU 3. global은 11/120, 약 1650초/epoch, 끝 예상 12-08 09:30 (T2/T3가 12-06 16:30, 19:00 무렵 끝나면 더 이를 수 있음). sar_s43 출력과 `*_aborted*` 디렉터리 9개는 사용자 승인으로 지웠다.
- **히스토그램 자료:** 각 실행의 `output/aarl_3090/<job>/infer/`에 spread 결과가 남는다.
- **필드 그림 자료:** 필드 추론(`run_infer_fields.sh`)은 채점 뒤 rollout을 지우므로 `KEEP_ROLLOUTS=1`로 돌려 4096개(실행당 약 25 GB)를 남기기로 했다. 디스크가 모자라면 형상당 scene id가 낮은 32개만 남긴다. 그림을 만든 뒤 지워도 된다고 알려 줘야 한다.
- **시간과 VRAM 기록:** `output/aarl_3090/<job>/train.log`의 epoch마다 누적 `Elapsed`와 `VRAM peak`, 분 단위 `vram.log`. 지금 실행은 모두 카드를 다른 작업과 같이 쓰므로 (himgn_det_s42 약 888초/epoch, 14.1 GB) 시간은 상한으로만 쓴다.
- **tab:cost:** 빈 카드에서 모델마다 몇 epoch 학습과 추론 시간을 따로 재야 한다. 아직 요청하지 않았다 (사용자 지시 후 aarl scheduler에 보냄).

## 다음 일정

| 날짜 | 할 일 |
| --- | --- |
| 12-02 (오늘) | LDGN·local 필드 채점, n1k_hybrid 학습과 채점 완료. B300 r16 실행 (사용자) |
| 12-03 | SAR long 결과 |
| r16 시작 +33h / +47h | 120 epoch / 240 epoch 결과 → **결정 1**. 정해지면 M4 보류 해제 |
| 12-04~05 | LDGN long 결과 → **결정 2**, **결정 3** |
| 이후 약 10일 (120 기준) | (12-04 변경) aarl은 그림용 seed 42만: hybrid, global, local, det을 120 epoch로 처음부터 (hybrid의 `.resume`는 삭제됨), LDGN·SAR s42는 진행 중. seed 3개 통계는 B300 r16/r17 |
| M4 이후 | M5 채점 → M6 결과 섹션 재작성 (표는 B300 r16/r17, 그림과 속도·VRAM은 aarl 3090) → M8 투고 |

## 이미 끝난 것

- **M0–M2**
  - 실험 설계: Table 1은 산포를 재현하는가, Table 2는 latent를 어디에 둘 것인가.
  - contribution 3개를 tex에 반영했다.
  - aarl 실행 큐와 필드 채점 도구를 만들었다.
- **M7 일부:** 인용 5개(Schreck 2025, EPiC-GAN, CaloClouds, CaloPointFlow II, EPNS)를 원문으로 확인하고 넣었다.
- 아직 남은 것:
  - 저장소 URL과 라이선스
  - (12-04 해결) 16개 형상(각 256회)의 이름은 "inference set" (사용자 지정). 모든 점수는 inference set에서 계산하고, 15개 test geometry(각 64회)는 학습 중 모니터링에만 쓴다고 Test case 문단에 명시. 본문·표·`eval_sets_aug.png` 범례(`figures/gen_eval_sets.py`로 다시 그림)에서 "held-out geometries" 표현 제거; "held-out half B"(한 설계의 FE 결과를 반으로 나눈 것)만 남김
  - Table 1(tab:main) 캡션의 "mean over geometries"가 실제 집계 방식과 같은지 표를 채울 때 확인
- 12-04 서론·본문 검토 반영: Table 1 채점 기준을 부록 A로 옮김, LDGN/SAR 학습 예산(원 논문 wing 일정)을 3절과 부록 E에 적음, "latent state" → node/edge state, FM gradient 문단 축약

## 규칙

- (12-04 변경) 그림이 필요 없는 숫자(표, seed 평균·편차)는 B300 r16/r17에서 가져온다. 그림은 aarl의 seed 42로 그리고, 속도와 VRAM은 3090에서 잰다. aarl s42 점수가 B300 seed 범위 안에 들어야 한다.
- aarl의 HI-MGN-V 작업은 GPU 0과 2를 쓴다. 12-02 15:17부터는 사용자 허락으로 GPU 1도 쓴다 (큐: CARDS "0 1 2", NEED_MIB 20000).
- 프로세스는 PID로만 종료한다.
- git은 사용자가 직접 한다.
