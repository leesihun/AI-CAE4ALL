# 생성형 설계 최적화 논문: 진행 보고

최종 업데이트 2026-12-04 오전 (빠른 디코딩·독립 풀 모드 코드 끝, 2.5 보간 명시, 사례 2 다운로드·격자 사다리 끝). 12-03 오후: 사례 1 생성 모델을 무조건 생성으로, 토큰 수 A/B 학습 시작, CMA-ES 제외 — 전역 선별만. 12-02: 사례 1 전면 재시작. 이전 기록은 `junk/PROGRESS_gdo_before_case1_restart_1202.md`, `junk/PROGRESS_gdo_before_1202_rewrite.md`에 있습니다.

**지금 단계: 논문 초안 검토.** `gdo.tex` 전체를 새 계획으로 다시 썼고, 사례 1의 결과는 모두 빨간 빈칸(`\pend{XX}`)입니다. 흐름을 확인하고 고친 뒤에 그대로 실행합니다. **승인 전에는 학습이나 실험을 시작하지 않습니다.** 예외: SDFFlow 토큰 수 A/B (256 vs 1024, 무조건 생성)는 12-03에 승인되어 aarl에서 학습합니다.

## 1. 우리의 목표

**문제 (사례 1, DeepJEB 브래킷).** 수직 하중 35.6 kN을 받을 때, 아래 두 조건을 모두 만족하는 브래킷 중 **가장 가벼운 것**을 찾습니다.

| 조건 | 값 | 근거 |
|---|---|---|
| 수직 처짐 max\|u_z\| | ≤ 0.25 mm | 우리 문제 정의 |
| 최대 응력 (von Mises) | ≤ 451.5 MPa | Ti-6Al-4V 항복 903 MPa ÷ 안전계수 2 |

- **생성 모델은 무조건 생성 (12-03 결정).** DeepJEB에는 치수 같은 설계 변수가 없고, 부피·면적 조건도 쓰지 않습니다. 질량과 처짐·응력은 어차피 생성된 메쉬에서 재므로, 조건은 미리 정한 영역으로 샘플을 묶을 뿐입니다. 설계 하나 = 노이즈 하나이고, 노이즈는 설계마다 D차원 전체에서 새로 뽑습니다 (D = 토큰 수 × 32: 256이면 8,192, 1024면 32,768). 즉 "생성 모델이 배운 브래킷 분포에서 많이 뽑아 골라내는" 방식이며, 논문에도 그렇게 씁니다.
- **방법:** 풀 1만 개 생성 → 대리모델(HI-MGN)로 전부 평가 → 조건 만족 중 가벼운 순으로 후보 → **FEA로 확인**. 최종 답은 항상 FEA 값입니다.
- 응력과 처짐은 **노드 최댓값** (12-03 결정). 예측과 FEA 확인 모두 같은 방식입니다.

## 2. 우리가 보여줄 것

| # | 보여줄 것 | 어떻게 | 논문 위치 |
|---|---|---|---|
| ① | 고른 설계가 FEA로도 조건을 만족하고, 학습 데이터의 가장 가벼운 합격 설계보다 가볍다 | 풀 10개 (생성 모델 2개 × 5)에서 각각 고르고 FEA | 표 global, 그림 best |
| ② | **학습 증강**이 대리모델 오차를 줄인다 | Orig (원본만) / Remesh-size (원본 + 크기 재메쉬 3개) / Remesh-grid (원본 + 0.8 mm 격자 위치 재메쉬 3개). 대조 모델은 하지 않음 | 4.1절, 표 heldout |
| ③ | **추론 증강**(고른 후보를 새 위치의 메쉬로 다시 예측해 평균)이 선택 편향을 없애고 FEA 횟수를 줄인다 | 각 대리모델에서 I0 / I1, 재메쉬 수 R = 1, 2, 4, 8, 16 | 4.3–4.4절, 그림 remesh_count |
| ④ | 선택 편향은 풀이 클수록 커진다 | 같은 풀을 100 / 1,000 / 1만 개로 잘라 비교 | 4.4절 그림 poolsize |
| ⑤ | 결과가 모델 하나에 기대지 않는다 | SDFFlow 2개 (G1, G2), HI-MGN은 모델마다 seed 1개 (앙상블 비교용으로 가장 좋은 모델만 seed 3개) | 모든 표 |
| ⑥ | 남은 오차는 학습 범위 밖 (외삽) | 후보 오차 vs 학습 데이터 경계와의 거리 | 4.5절 |

탐색은 **전역 선별 하나뿐**입니다 (12-03 결정). CMA-ES 같은 국소 탐색은 비교용으로도 하지 않습니다.

결과는 모두 히스토그램(분포)으로도 보여줍니다.

## 3. 실험 계획 (사례 1, 승인 후 실행)

**모델 (전부 처음부터 새로 학습)**

| 모델 | 내용 | 시간 (추정, GPU 공유) |
|---|---|---|
| SDFFlow 토큰 A/B | 256 vs 1024 토큰, 나머지 동일 (VAE 1500 에폭 배치 8 + 흐름 매칭 250 에폭). 이긴 쪽이 G1 | 측정 후 기입 |
| SDFFlow G2 | G1과 같은 설정, seed만 다름 | 〃 |
| HI-MGN **Orig** (aarl `gdo_T0`) | `ex10_deepjeb_ver.h5`, 학습 1,365개, **160 에폭** (warmup 4, 검증 4 에폭마다), 처음부터 | GPU 1 (SAR과 공유) 에폭당 ~27분 → 약 3일 |
| HI-MGN **Remesh-size** (aarl `gdo_T2`) | `ex10_deepjeb_ver_mcaug.h5`, 학습 5,460개 (원본 + 재메쉬 0.8 / 1.29 / 1.6 mm, 라벨은 FEA 표면에서 보간), **40 에폭** (warmup 1, 검증 매 에폭), 처음부터 | Orig와 같은 업데이트 수 (218,400), GPU 0 |
| HI-MGN **Remesh-grid** (aarl `gdo_T3`) | `ex10_deepjeb_ver_mcseed08.h5`, 학습 5,460개 (원본 + 0.8 mm 재메쉬 3개, 격자 위치만 다름 = 탐색 때 쓰는 메쉬와 같은 분포), **40 에폭**, 처음부터 | Remesh-size와 같음, 시작 때 가장 빈 카드 |

12-03 결정: 대조 모델 (예전 T1)은 하지 않음. 세 모델 모두 처음부터, seed 42, 업데이트 수를 같게 맞춤 (1,365 × 160 = 5,460 × 40 = 218,400). 에폭을 500/125에서 160/40으로 줄인 근거: 같은 설정의 scratch_s101 검증 오차가 에폭 50 0.0464, 100 0.0404, 135 0.0394 (학습률 아직 최고의 84%)로, 예전 500 에폭 완성 모델 (약 0.0405)과 100 에폭 근처에서 같아짐. 500 에폭의 뒤쪽은 학습 오차만 낮춤 (미세조정에서 학습 0.001, 검증 0.040). Remesh-grid 재메쉬는 `scripts/mc_aug.py --reps 1,2` (rep 0 = mcaug의 0.8 mm 그대로, rep k의 seed = md5(item|h|k)), 묶기는 `pack_aug.py ... 0.8,0.8r1,0.8r2`. 재메쉬는 5,000 노드로 줄인 뒤 중앙 간선 길이가 원본과 같아서 (원본 3.38, 0.8 mm 3.30, 1.29 mm 3.36, 1.6 mm 3.41 mm), Remesh-size도 사실상 "다른 격자 위치로 다시 만든 메쉬" 증강임.

**풀과 검증**
- 풀: 생성 모델마다 1만 개 × 5 (seed 다름) = 총 10만 개. 한 번 만든 풀을 Orig, Remesh-size, Remesh-grid가 채점합니다.
- 추론: I0 = 탐색 메쉬 하나, I1 = 새 위치 재메쉬 R개 평균 (탐색 메쉬는 뺌). 후보마다 재메쉬 16개를 한 번만 만들고, 앞에서부터 1 / 2 / 4 / 8 / 16개를 써서 R의 효과를 봅니다 (메쉬를 더 만들 필요 없음). 표에 쓰는 R은 이 결과로 정합니다.
- FEA: 설정마다 가벼운 순으로, 첫 합격까지. 여러 설정에 겹치는 후보는 한 번만 계산합니다.

**전체 시간: 약 2.5–3주** (GPU를 나눠 쓰는 상황, FEA 하루 약 140회 기준).

**실행 순서 (승인 후)**
1. ~~빠른 디코딩을 코드에 넣고 테스트~~ **끝 (12-04)**: `opt_decode_stride 5` (`opt_decode_band 1.5`). 합성 SDF에서 메쉬가 dense와 같고, 256³에서 점의 약 22%만 계산 (계산량 약 4.5배 감소). **실제 디코더에서의 시간 (20초 → ?초)은 GPU에서 재야 함** → aarl scheduler 세션에 맡김
2. ~~노이즈 전체를 새로 뽑는 풀 모드~~ **끝 (12-04)**: `opt_noise_mode full` + `opt_budget 0`. 설계 i의 노이즈 = `default_rng([opt_seed, i])`의 D차원 정규분포, 풀 seed가 다르면 겹치는 모양 없음. SDFFlow 테스트 전체 통과, `--audit-configs` 오류 0
3. SDFFlow 토큰 A/B (aarl) → 이긴 쪽을 G1으로, 같은 설정 다른 seed로 G2. 그동안 HI-MGN Orig (160 에폭), Remesh-size, Remesh-grid (40 에폭)를 처음부터 학습
4. 풀 생성 → Orig, Remesh-size, Remesh-grid 채점 → I1 재채점 → FEA
5. 논문 빈칸 채우기

**예전 결과는 쓰지 않습니다.** 1,000개 풀 5개 (pool_aug0_p*), CMA-ES 264회 (search_025–028), fea_027/028은 보관만 합니다. 예전 풀은 모두 같은 seed (42, 부분공간 0)를 써서 서로 독립이 아니었고, 14차원 차트를 설계 변수처럼 다뤘습니다.

## 4. 논문 초안 구조 (gdo.tex, 12-02)

| 절 | 내용 | 상태 |
|---|---|---|
| 초록, 서론 | 오차 예산 (a) 이산화 이동 (b) 선택 편향 (c) 외삽 (d) 솔버 차이, 기여 (a)(b)(c) | 숫자 빈칸 |
| 2.1 문제 | 처짐 0.25 mm, 응력 451.5 MPa | 완료 (노드 최댓값, 12-03) |
| 2.2 SDFFlow | **자세히 새로 씀**: 데이터 (원본 해상도, 표면 점 16,384개 저장 / 8,192개 사용, SDF 풀 81,920개), 인코더 (FPS 토큰 256 또는 1024개 × 32차원), 디코더, VAE 손실·스케줄, 흐름 매칭 DiT, 샘플링, 빠른 디코딩. 흐름 매칭은 무조건 (12-03), 차량 생성 모델만 조건 임베딩 추가 | 빠른 디코딩 코드 끝, 실제 시간은 GPU 측정 대기 |
| 2.3 HI-MGN | 인용으로 짧게 | 완료 |
| 2.4 설계 공간과 선별 | 설계 = 노이즈 (조건 없음), 노이즈 전체, 전역 선별, FEA 검증, 알고리즘 (CMA-ES 문단·식 삭제, 12-03) | 완료 |
| 2.5–2.7 | 학습 증강 (크기 vs 위치), 추론 증강과 선택 편향 이론, 솔버 보정 | 완료 (보간 = FEA 표면 최근접점, 그 삼각형의 무게중심 좌표로 선형 보간; 12-04) |
| 3 설정 | 데이터, G1/G2, Orig/Remesh-size/Remesh-grid, I0/I1, 풀·FEA 예산, 사례 2 | 빈칸 |
| 4.1–4.5 | 대리모델 정확도, 생성 모델 품질, 전역 선별, 선택 편향, 외삽 | 표·그림 모두 빈칸 |
| 4.6 | 사례 2 (그대로) | 빈칸 |
| 5, 6 | 논의 (5.1 오차 예산 (a)–(d) + 표 budget, 5.2 대리모델이 바꾸는 것, 5.3 일반성, 5.4 한계 5개), 결론 (사례 1·2 문단, 일반성 한 문장) | **초안 끝 (12-04)**, 숫자는 빈칸 |
| 부록 | 학습 설정 (12-03: VAE 1500·배치 8 / 흐름 매칭 250, 토큰 수 빈칸), 데이터 분할, 사례 2 설정 | 일부 빈칸 |

## 5. 사례 2: DrivAerNet++ 차량 (백그라운드에서 천천히)

### 정한 것 (12-02)
- **직접 비교하지 않음:** GANO, TripOptimizer와는 인용만 합니다. 각 논문의 출발 차 Cd가 라벨과 −12…+19% 다르고, 최적 형상이 공개되지 않았습니다.
- **목적함수와 라벨:** 총 C_D(압력 + 마찰). 라벨 Cd를 압력 + 벽 전단으로 재현하면 4대에서 −0.6…−2.3%.
- **가족:** F_D_WM_WW 3,956대, E_S_WWC_WM 688대, E_S_WW_WM 698대 (5,342대). 최저 Cd 0.2192 (E_S_WWC_WM_202), 중앙값 약 0.27.
- **설계 변수:** 사례 1과 달리 생성 모델이 조건부 (낮은 Cd 조건 샘플링), 설계 변수 = 조건, 노이즈는 설계마다 새로.
- **DrivAerML:** 폐기, 데이터 삭제. CFD 교훈 (STL 틈 누설, 위치 4개 평균)은 그대로 씀.

### 단계

| 단계 | 내용 | 상태 |
|---|---|---|
| 0 다운로드 | 메쉬·압력 (kasvii), 벽 전단 (ModelScope 공식) | **끝 (12-03 03:20)**: 5,350대 모두 메쉬 + 압력 + 벽 전단 (메쉬 44대는 공식에서 보충), 약 573 GB |
| 1a 격자 사다리 | 최저 Cd 차 1대, 5단계 | **끝 (12-02 19:52)**, 라벨과 23% 차이 원인 가리기 남음 (아래) |
| 1b 보정 세트 | 34대 × 위치 4개, 우리 CFD vs 라벨 (상관 ≥ 0.9) | 1a 뒤 |
| 2 데이터셋 | SDF + 조건, 표면 p·τ + 재메쉬 증강 | **닫힌 면 빌드 끝 (12-05 12:03, 20.6시간)**: 5,336대 성공, 6대 제외 (부품 수 틀림 3: F_D_WM_WW_2378/2771, E_S_WWC_WM_078; 면 없음 3: F_D_WM_WW_0978/3641, E_S_WWC_WM_485, 모두 학습 분할). 공식 분할 3,729/808/805 → 학습+검증 4,531, 테스트 805. 4,978대 Cd 오차 평균 −1.79% (표준편차 2.59%). 고정 좌표계 `1.5132,0,0.8809,0.33776` (도달 x 0.9). 치수 범위: 길이 4.32–5.24, 폭 1.85–2.39, 높이 1.32–1.76, 휠베이스 2.62–2.99, 트랙 1.36–1.92, 지상고 0.024–0.147 m. 라벨 Cd 0.219–0.320 (중앙값 0.273). 기준 차 정면 면적 2.346 m². **16:20 h5 만들기 시작** (HI-MGN `dataset/deterministic/ex11_drivaernetpp{,_infer}.h5`, SDFFlow `dataset/geometry_generation/ex4_drivaernetpp{,_infer}.h5`, 로그 `D:/CAE_datasets_raw/drivaernetpp_build/out/{pack,sdf_build}_log.txt`) |
| 3 학습 | SDFFlow 조건부 (조건 11개: cd, 정면 면적, 길이·폭·높이·휠베이스·트랙·지상고, 가족 3; 항목별 드롭아웃 0.2; VAE 560 / 흐름 매칭 100 에폭), HI-MGN (p + τ, 입력 법선, Voronoi 4096/256, 60 에폭 = 217,440 업데이트) | 설정 `configs/SDFFlow/geometry_generation/ex4/gdo_case2/`, `configs/MeshGraphNets/deterministic/ex11/gdo_case2/`. h5 끝 (12-05 17:50), aarl로 올리는 중; 올라가는 대로 aarl scheduler 세션에 보냄 (사용자 승인 12-05). HI-MGN은 50k 노드라 먼저 200 스텝 시간·VRAM 측정 |
| 4 최적화 | 낮은 Cd 조건으로 약 1만 개 생성 → 치수 필터 → 전역 선별 → 재채점 → 상위 k개 CFD (위치 4개) | 아래 결정 필요 |

### 결정 (12-04, 사용자 채택)

| 항목 | 결정 | 이유 | gdo.tex |
|---|---|---|---|
| 목적함수 | 기준 면적을 기준 차 (E_S_WWC_WM_202) 정면 면적으로 고정한 C_D (= 항력에 비례). 설계마다의 C_D와 C_D·A도 함께 보고 | 정면 면적을 키워 C_D를 낮추는 꼼수를 막음 | 3.4 식 drag, 결론, 부록 표 |
| 치수 제약 | 길이·폭·높이·지상고·정면 면적은 학습 차들의 범위 안 (벗어나면 버림). 바퀴 중심 4개는 기준 차 ± δ (δ 값은 빈칸) | 같은 플랫폼의 차체로 유지 | 3.4, 부록 표 |
| CFD 확인 수 | seed 3–5 × 상위 3–5개 = 설정마다 15–25대 (위치 4개 → 60–100회) | 다른 논문 최대치(20)와 비슷 | 3.4, 한계 4번, 부록 표 |

남은 빈칸: δ (mm). 기준 차 정면 면적은 2.346 m² (12-05 채움).

### 1a 격자 사다리

차 E_S_WWC_WM_202, 라벨 Cd 0.2192. simpleFoam k-ω SST, 30 m/s, 반 도메인.

| 단계 | 셀 (반 도메인) | Cd | 다음 단계로 바뀐 양 | 코어·시간 (16코어) |
|---|---|---|---|---|
| L0 | 13.3만 | 0.3100 | −4.9% | 0.9 |
| L1 | 34.4만 | 0.2950 | −4.1% | 2.0 |
| L2 | 86만 | 0.2828 | −3.6% | 5.5 |
| L3 | 271만 | 0.2725 | −1.3% | 26 (1.6시간) |
| L4 | 972만 | 0.2691 | – | 117 (7.3시간) |

- L3 → L4 변화는 −1.3%로 작아졌습니다. 외삽하면 무한히 촘촘한 격자에서 약 0.267 → **라벨(0.2192)과의 23% 차이는 격자 탓이 아닙니다.** gdo.tex 표 gridladder에 채움 (12-04).
- 다음: 도메인을 키운 계산 1회 (L3 격자 기준)로 원인을 가린 뒤 운영 격자를 정함 (L3이면 분석 1회 약 1.6시간).
- 라벨과 다른 점: 바퀴 회전 없음, 도메인 작음, 프리즘 층 2.1–2.3층 (라벨은 5층).
- 운영 규칙: aarl CPU 한 번에 하나, 16랭크, nice 19.

## 6. 지금 돌고 있는 작업

| 작업 | 위치 | 상태 |
|---|---|---|
| HI-MGN Orig / Remesh-size / Remesh-grid (처음부터; aarl 폴더 `gdo_T0` / `gdo_T2` / `gdo_T3`) | aarl GPU 1 / 0 / 시작 때 가장 빈 카드 | **12-03 17:20 160/40 에폭으로 다시 시작: Orig GPU 1 (PID 1724340), Remesh-size GPU 0 (PID 1724341).** 16:47에 시작한 500/125 에폭 실행은 20분 만에 멈추고 `gdo_T0.stopped_500ep`, `gdo_T2.stopped_125ep`로 보관. Remesh-grid 재메쉬는 로컬에서 (aarl에는 FEA 필드 파일이 없고, 학습 1,365개분이 56.5 GB라 올리는 데 며칠 걸림) 2,730개 생성 (18:02 완료, 오류 0) → 묶기 (5,792개, 빠진 것 0) → aarl 업로드 (md5 일치) → **18:45 Remesh-grid GPU 0에서 시작 (PID 1988749)**, 계층 캐시 만든 뒤 학습. 재시작/이어 학습: `mgn_ft/methods/MeshGraphNets/run_gdo.sh gdo_T{0,2,3} GPU` |
| HI-MGN scratch_s101 (예전 T0 후보) | aarl | 쓰지 않음 (12-03 사용자: "기존꺼 빼고 다시"). 에폭 135에서 멈춘 채 보관 |
| DeepJEB SDF 데이터 복사 (예전 6,144점 데이터) | 로컬 → aarl | 끝 (12-02), 12-03 새 데이터로 대체 |
| DeepJEB 원본 STL 다운로드 → 원본 해상도 SDF 데이터 | 로컬 | 끝 (12-03): 1,713 / 424개 |
| SDFFlow 토큰 A/B (256 / 1024, 무조건) | aarl | **12-04 정책: 표 fullres 숫자는 B300 r17 (seed 42/43/44, `configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/README.md`), aarl 실행은 seed 42 그림용만 (사용자 확인). aarl A/B 설정이 이미 seed 42라 그대로 그림용으로 씀, 멈추지 않음.** **12-03 16:24 둘 다 처음부터 다시 시작 (사용자 지시).** 256: GPU 2에서 학습 중 (PID 1605963, 약 10 GB). 1024: geogen 스케줄러 GPU 3 대기열 (vecset이 끝나면 자동 시작, 16 GB). 17:00 기준 vecset 흐름 매칭 106/154 에폭, 에폭당 약 8분 → 오늘 23:30쯤 끝남. 지금 1024가 들어갈 카드가 없음 (가장 많이 남은 GPU 0도 약 12 GB, 1024는 11.5 GiB 제한에서 OOM). 16:15에 멈춘 예전 256 폴더는 `sdfflow_fullres_t256_uncond.stopped_1203_1615`로 보관. VRAM: 256 = 9.8 GiB, 1024 > 11.5 GiB. 평가 기준 점군 `gdo_search/pc_fullres` (참조 424) |
| 사례 2 CFD 격자 사다리 L4 | aarl CPU | 끝 (12-02 19:52) |
| DrivAerNet++ 다운로드 | 로컬 | 끝 (12-03 03:20), 5,350대 |

## 7. 파일 위치

| 항목 | 위치 |
|---|---|
| 원고 | `gdo.tex`, `gdo_refs.bib` (빌드: pdflatex + bibtex). 이전 원고 `junk/gdo_before_case1_restart_1202.tex` |
| 그림 / 표 / 스크립트 | [figures/](figures/), [data/](data/), [scripts/](scripts/) |
| 사례 1 예전 결과 (보관, 인용 안 함) | 로컬 `output/geometry_generation/pool_aug0_p*`, `search_02{5..8}*`. aarl `/data/Lee/lee_scratch/gdo_search/`, `fea_027/`, `fea_028/` |
| 사례 1 새 결과 (예정) | aarl `/data/Lee/lee_scratch/gdo_search/repo/output/gdo_c1/` |
| HI-MGN 모델 (aarl) | `/data/Lee/lee_scratch/mgn_ft/output/gdo_T{0,2,3}/` (설정 `methods/MeshGraphNets/gdo_T*_config.txt`). 예전 `scratch_s101, ft0, aug0, aug_s1..s3`은 보관 |
| CFD (aarl) | `/data/Lee/drivaer_cfd/` (chroot), 1a는 `work/dnpp/` |
| DrivAerNet++ 원자료 (로컬) | `D:/CAE_datasets_raw/drivaernetpp/`, `drivaernetpp_kasvii/`, `drivaernetpp_official/` |

kasvii의 `lta/` 폴더에는 유출된 개인 키가 있어 받지 않습니다.

## 8. 변경 기록

- 12-12: **잡 3개를 aarl scheduler 세션에 맡김. 대기열 맨 끝 (사용자 지시: "맨 끝 순위로"). 기존 HI-MGN-V/SAR/LDGN 잡이 모두 끝난 뒤 실행.** 토큰 수 T=256은 원고 §2.2에 이미 반영됨.
  - **J1. 밴드 디코딩 시간 (약 30분):** `junk/gdo_search/band_bench.py`. t256 무조건 모델로 50개 생성, 256³에서 dense와 banded (stride 5, band 1.5)를 같은 latent로 시간 비교. 메쉬가 같은지도 확인 → `output/dataset_matrix/geometry_generation/ex1/sdfflow_fullres_t256_uncond/band_bench/band_bench.json`. 원고 §2.2.6 `\pend` 자리에 들어감.
  - **J2. 차량 대량 생성과 평가 (약 12-16시간):** `junk/gdo_search/veh_eval.py`. 사례 2 모델, test 791대 × 3세트: recon (VAE 복원, VAE+MC의 바퀴 분리 바닥값), cond (각 차의 조건 11개), uncond.
    - **MC 설정:** 학습 셸과 같게 맞춤 (`dnpp_car.py::shell`). 512³ 격자, banded 디코딩 (stride 7, band 1.5). 세트마다 처음 3대는 dense로도 풀어서 결과가 같은지 확인.
    - **부품 유지 규칙:** dnpp 규칙. 면의 0.2% 이상이고 부피가 양수인 부품만 남김. 정상 차는 5개 (차체 + 바퀴 4개).
    - **기록:** 부품별 면 비율, 부피, bounds.
    - **STL:** 약 5만 노드로 줄여서 저장 (fast_simplification, aarl `gdo_search/pylib`).
    - **출력:** `output/geometry_generation/gdo_case2/sdfflow_t256_cond/veh_eval/{recon,cond,uncond}/`. 세트마다 `gen_metrics.py --train_ratio 0.8`도 실행.
    - **로컬 128³ 시험 (2대):** cond는 5/5 부품 그대로 남음, recon은 9개 중 7개 남음, 밴드 결과는 dense와 같음 (sign_diff 0).
  - **J3. G2 학습 (약 90시간):** 브래킷 t256을 seed 43으로 학습. 분할은 G1과 같은 80/10/10 (`train_ratio 0.8`, split_seed 42). 설정 `configs/SDFFlow/geometry_generation/ex1/aarl_tokens/t256_s43/config_train_sdfflow.txt` → `sdfflow_fullres_t256_uncond_s43/`. 끝나면 G1과 같은 절차:
    - 1000개 생성;
    - `gen_metrics --train_ratio 0.8`;
    - held-out 424개 evaluate. 브래킷은 탐색 256³, 평가 128³로 G1과 같음.
  - **aarl repo 코드:** 로컬 최신으로 갱신 (228개 파일, md5 확인).
    - 옛 코드 백업: `/data/Lee/lee_scratch/gdo_search/repo_code_backup_1212.tgz`.
    - 스크립트는 repo `general_modules`에서 바로 import함.
    - aarl에서 SDFFlow 테스트를 돌리면 실패 5건이 나옴. 모두 pyamg/gmsh가 aarl에 없어서 나는 것이고, 코드 문제는 아님.
  - 64³ 로컬 시험에서 recon에서도 바퀴가 떨어져 나옴 (예: 몸체 7개 중 3개 유지, 바퀴 몸체의 면 비율 3.3%). 그래서 recon 세트가 비교 기준이 됨.
- 12-09: **gdo_C2와 토큰 A/B 학습 결과를 로컬로 가져옴, 평가 잡을 scheduler에 요청.**
  - **gdo_C2:** 59/60 에폭, 검증 손실 9.67e-02 → `output/gen_design_opt/gdo_C2/` (model.pth, 로그, dumps, 1.5 GB).
  - **t256 / t1024:** VAE 1500 + 흐름 매칭 250 에폭 끝 (12-07) → `output/dataset_matrix/geometry_generation/ex1/sdfflow_fullres_t{256,1024}_uncond/`.

    | 토큰 | VAE 검증 SDF | 검증 부호 정확도 | 활성 단위 | 흐름 매칭 검증 |
    |---|---|---|---|---|
    | 256 | 9.50e-4 | 0.9959 | 8192/8192 | 0.750 |
    | 1024 | 7.12e-4 | 0.9989 | 32765/32768 | 0.798 |

  - **scheduler에 요청한 평가:**
    - (A) gdo_C2로 차 805대 추론 (라벨 표면).
    - (B) 토큰마다:
      1. held-out 424개 재구성 (`overfit_all_shapes`로 infer 파일 전체);
      2. 샘플 1000개;
      3. `scripts/gen_metrics.py`.
    - 빠른 디코딩 측정 상태도 물음.
  - **새 스크립트 `scripts/score_cd.py`** (사례 2 C_D 채점): `dnpp_car.cd_graph`와 같은 적분이고, 자기 정면 면적과 기준 2.346 m² 두 가지로 냄. 참값 필드로 계산한 값이 저장된 cd_node와 일치함 (5대 확인).
  - **(A) 결과 (13:14 끝, 26분):** `score_cd.py`를 aarl에서 돌려 `output/gen_design_opt/gdo_C2/heldout_cd.csv`와 `heldout_cd_hist.png`를 만듦. 롤아웃 3.2 GB는 로컬 `gdo_C2/infer/`로 받는 중. 시험 차 805대 결과:

    | 비교 | 평균 | 평균 절대 오차 | 상관 |
    |---|---|---|---|
    | 예측 vs 라벨 | −1.73% | 3.37% (92 카운트) | 순위 0.67, Pearson 0.70, R² 0.27 |
    | 메쉬 참값 vs 라벨 (바닥) | −1.78% | 2.49% | R² 0.62 |
    | 예측 vs 메쉬 참값 | +0.10% | 3.50% | R² 0.42 |

    - 가족별 평균 절대 오차 (라벨 기준): F_D 3.0%, E_S_WWC 4.3%, E_S_WW 4.4%.
    - 최저 Cd 10대 중 예측도 상위 10대에 든 것은 1대뿐 → **선별용으로 순위가 약함.** gdo.tex 4.7.2에 넣었고 (label 3.4%, 표 base 라벨 열), 이 약점은 빨간 빈칸으로 남김.
  - **(B) 결과 (12-09 14:21):**
    - **재구성 424개는 성공.** 그림 `output/dataset_matrix/geometry_generation/ex1/tokens_ab_recon_hist.png`. 정규화 좌표 기준 중앙값:

      | 항목 | 256 | 1024 |
      |---|---|---|
      | Chamfer (양방향 평균) | 4.52e-3 | 4.37e-3 |
      | 표면 거리 평균 | 7.4e-4 | 5.1e-4 |
      | 표면 거리 p95 | 2.35e-3 | 1.63e-3 |
      | 부호 정확도 | 0.9970 | 0.9992 |
      | 닫힌 면 | 97.9% | 96.5% |
      | 한 덩어리 | 96.5% | 96.7% |

    - **샘플 1000개는 실패** (rc=0으로 찍혔으나 STL 0개). sample 모드가 1000개를 한 ODE 배치로 돌려 OOM (SAR 15 GB 옆).
    - **gen_metrics도 실패:** aarl repo에 `scripts/gen_metrics.py`가 없었음. 로컬 파일을 올렸음 (md5 c9569647).
    - **scheduler에 재실행 요청:** 200개 × seed 42–46, 같은 폴더, 그 뒤 gen_metrics.
    - **어느 토큰 수를 쓸지는 생성 지표를 본 뒤 정함.** gdo.tex `tab:gen`은 G1/G2 (이긴 설정의 seed 2개) 표라서, A/B 결과는 2.2절 문장과 부록에만 들어감.
  - **gdo.tex 확인 필요:** 생성 모델 표가 재구성 지표로 volume IoU를 적었으나 SDFFlow evaluate에는 IoU가 없음 (Chamfer·표면 거리·부호 정확도만). 결과가 오면 표 항목을 있는 지표로 맞춤. → 12-09 저녁 처리 (아래).
  - **(B) 재실행 결과 (12-09 18:56, scheduler) → T = 256으로 결정.** 두 T 모두 seed 42–46 × 200 = 1000개, 모두 유효. 로컬 `sdfflow_fullres_t{256,1024}_uncond/samples_1000/` (STL 1000개 + meta 5개 + gen_metrics.json). 그림 `output/dataset_matrix/geometry_generation/ex1/tokens_ab_samples_hist.png` (부피·면적·덩어리 수, 보류 424 복원 부피 겹침).

    | 항목 | 256 | 1024 |
    |---|---|---|
    | 1-NNA, 보류 424 (%) | 60.7 | 58.4 |
    | COV / MMD, 보류 424 | 51.4% / 2.46e-3 | 53.8% / 2.44e-3 |
    | 1-NNA, val+test 342 (%) | 56.1 | 62.9 |
    | COV, val+test 342 | 50.3% | 48.8% |
    | 학습 형상 최근접 중앙값 | 2.04e-3 | 2.07e-3 |
    | 근사 복제 비율 (보류 424 기준) | 6.3% | 5.8% |
    | 닫힌 면 / 한 덩어리 (gen_metrics) | 98.1% / 89.5% | 97.5% / 89.6% |
    | 정리 전 덩어리 1개 (meta) | 82.4% | 77.1% |
    | 잠재 적분 시간 200개 (SAR와 GPU 공유) | 25 s | 135 s (5.4배) |

    - 생성 지표는 두 기준 집합에서 방향이 반대 (1-NNA 표준오차 약 1.7–1.9%p) → 일관된 차이 없음. 재구성은 1024가 표면 거리 약 30% 좋지만 둘 다 탐색 메쉬 셀 7.8e-3 (256³)보다 훨씬 작음. 생성 비용은 1024가 5.4배 (디코더도 T에 비례). → **T = 256.** 학습 시간: 파이프라인 330 ks (256) / 313 ks (1024), 다른 잡과 GPU 공유라 논문에 안 씀.
    - gdo.tex: 2.2절 D = 8192와 선택 근거 문장 (빨간 글씨 삭제), 부록 표 256 / 32 / 8192, 4.2절 재구성 지표 정의를 evaluate 실제 정의로 (128³ MC, 표면 거리 평균·p95, Chamfer = 두 방향 평균의 평균), `tab:gen` IoU 행 → 표면 거리 평균 / p95. PDF 다시 빌드 (49쪽, 오류 없음).
    - 12-10 10:41 scheduler: **사례 2 SDFFlow 학습 시작됨** (follower8, GPU 3, 12-09 18:31부터, 10.5 GB). gdo_C2와 t256/t1024는 모두 끝, 로컬에 있음. aarl samples_1000 삭제는 SSH 재인증 뒤 scheduler가 처리.
    - **12-11 06:22 사례 2 SDFFlow (T = 256, 조건부) 학습 끝** (rc=0, 129 ks ≈ 35.8 h, GPU 3). 로컬 `output/geometry_generation/gdo_case2/sdfflow_t256_cond/` (901 MB, vae/fm/fm_best md5 aarl과 같음: ee6c0d86 / 3aeaf77e / 616aa134). VAE 560 에폭 valid 6.47e-4, 부호 0.9994, 활성 단위 8192/8192. FM 100 에폭 valid 0.632 (75 에폭부터 평탄). 학습 중 그림 (MC 저해상도, 8k 면): 복원·생성 모두 차 모양 정상이지만 **생성 1개에서 바퀴 하나가 떨어진 덩어리** (bodies 3, 빨강). 2.2.6절대로 "가장 큰 덩어리만 남김"이면 바퀴 없는 차가 되어 C_D가 틀림 → 차량 샘플은 바퀴 4개가 붙어 있는지 검사해서 버리는 규칙 필요 (3.4절 기하 조건 검사에 포함). 아직 샘플 대량 평가 없음 (GPU 필요, 사용자 승인 대상).
    - 다음: `tab:gen`의 G1 = 이 t256 run (seed 42)으로 쓸 수 있음. G2 (다른 seed, T = 256)는 학습 필요 → 사용자 승인 후 scheduler.
- 12-07: **사례 1에서 응력 제약 뺌 (St. Venant 검토 결과).** `scripts/st_venant.py` → `output/gen_design_opt/st_venant/{st_venant.csv,st_venant_hist.png}`, FEA 2120개 (학습 1697 + 보류 423). 볼트 구멍 지름 D = 10.14 mm (4개, 전 형상 동일). 표면 절점 최대응력은 2120개 모두 451.5 MPa 초과 (고정 구멍 벽 특이점). 구멍 벽에서 r 바깥 최대: r = 0.5D / 1D / 1.5D에서 중앙값 310 / 295 / 285 MPa, 한계 이하 82 / 85 / 86%. 변위 만족 384개 중 응력 탈락 **8개 (2%)**, r = 2 mm–1.5D에서 같은 8개, 가장 가벼운 것이 가벼운 순 26번째. 기준 설계 (변위 만족 최경량 학습 형상) = 38_77, 1.124 kg, u_z 0.243 mm, 1D 바깥 249 MPa → 응력 제약 유무와 무관. 5000절점 보존율 (1D 바깥) 중앙값 0.92, 하지만 탈락 8개는 0.27–0.95이고 8개 모두 메쉬 위에서는 한계 이하 → 대리모델로 판정 불가. 미리 정한 기준 (수렴 + 실제로 걸림) 불충족 → 제거. gdo.tex: 식 (1) u_z만, 2.1절에 제외 근거 단락, 초록·서론·2.3·2.4·알고리즘에서 σ 조건 삭제, 3.1절 구속 조건을 실제 데이터대로 수정 (볼트 구멍 4개 벽 고정, 러그 구멍 RBE3 하중; 이전 문장 "패드 바닥면 고정"은 틀림), 기준 설계 채움, 4.1절 응력 단락 한 문장으로, 부록 표 heldout_vm 삭제, 4.3·5.3절 정리. PDF 다시 빌드 (48쪽).
- 12-07 08:10: **보류 423개 평가 끝 → gdo.tex 표 heldout, 그림 heldout, 부록 표 heldout_vm, 4.1절 문장, 285행 채움, PDF 다시 빌드 (49쪽).** 새 0.8 mm 위치 16개 재메쉬 6768/6768 성공 (12-06 21:31), `dataset/deterministic/ex10_heldout_fresh08/` 16파일, 추론 48개 실패 없음. u_z (MAE %, 편향): 새 위치 1개 Orig 8.30 (+6.02) / Remesh-size 4.02 (+1.38) / Remesh-grid 3.92 (+1.38); 16개 평균 7.46 (+5.75) / 3.44 (+1.56) / 3.31 (+1.42); 위치 간 퍼짐 중앙값 4.61 / 2.90 / 2.87%. 평균은 흩어짐만 줄이고 편향은 못 줄임 (Orig +5.8 그대로). 정답 u_z는 메쉬 사이에서 평균 0.15% (최대 1.1%)만 변함, Orig 예측은 6.2% (편향 +2.3%p). σ_max: 16개 평균도 FEA 대비 −36% (메쉬 탓), 위치 간 퍼짐 5.0–5.5%. 남은 결정: 응력 제약 처리 (4.1절 빨간 글씨). 그림 파일 `figures/heldout_uz.pdf`.
- 12-06 18:55: **보류 423개 평가 1단계 (고정 메쉬 4종) 끝.** 로컬 GPU 추론, 모델 3개 × {FEA 경계, MC 0.8, 1.29, 1.6}, 실패 없음. 집계 `scripts/heldout_table.py` → `output/gen_design_opt/eval/heldout_{table.txt,rows.csv,hist.png}`. 결과 (MAE %, 괄호는 편향):
  - u_z vs FEA: Orig 6.49 (+3.36) / 8.04 (+5.64) / 8.34 (+6.00) / 8.88 (+6.57); Remesh-size 4.03 (+1.88) / 4.13 (+1.47) / 4.24 (+1.58) / 4.52 (+2.17); Remesh-grid 4.09 (+1.55) / 4.15 (+1.20) / 4.12 (+1.68) / 4.86 (+2.65).
  - σ_max vs FEA 표면 절점 최대 (논문 정의, = 메쉬 정답 최대 / peak_retention): 세 모델 모두 −28 ~ −36% (편향 = MAE). **원인은 모델이 아니라 메쉬**: 5000절점 메쉬가 FEA 표면 최대 응력의 약 70%만 담음 (peak_retention). 메쉬 위 정답 대비로는 모델 오차 4.3–8.4%, 편향 −0.8 ~ −6.1%. → 응력 제약을 예측 최대로 판정하면 FEA보다 약 1/3 낮게 봄. 논문 §2 (160행 "prediction and FEA alike")와 §4.3에서 다뤄야 함.
  - 새 0.8 mm 위치 16개 재메쉬는 18:28 시작, 22:10쯤 끝 예정 (8 workers, BelowNormal).
- 12-06 16:24: **사례 1 HI-MGN Remesh-grid (gdo_T3) 학습 끝** (40/40, 오류 없음) → **사례 1 대리모델 세 개 모두 끝.** 마지막 줄: 학습 7.46e-3, 검증 2.71e-2. 로컬 `output/gen_design_opt/gdo_T3/` (md5 b05dc5f83aaa0d9baf02b2d0de13be0f). 다음: 보류 423개로 표 heldout (FEA 메쉬, MC 0.8 / 1.29 / 1.6 mm, 새 0.8 mm 위치 R개 평균과 퍼짐). 새 위치 재메쉬 (형상마다 16개)는 아직 없음.

- 12-06 14:38: **사례 1 HI-MGN Remesh-size (gdo_T2) 학습 끝** (40/40 에폭, 오류 없음). 마지막 줄: 학습 7.72e-3, 검증 2.66e-2 (약 3.4배). 로컬 `output/gen_design_opt/gdo_T2/{model.pth,train.log,stdout.log}` (md5 506c25f4643a41e97c9d303a0cdda7d8, aarl과 같음). 주의: 검증 손실은 데이터셋마다 메쉬와 정규화가 달라 Orig 4.15e-2와 바로 비교할 수 없음 → 같은 시험 형상에서 평가해야 함. Remesh-grid (gdo_T3) 38/40, 끝 예상 오늘 18:30–19:00.

- 12-06: scheduler가 HI-MGN-V 검증 잡 6개 (Wing, EllipseFlow, GPU 0–2만)를 대기열에 넣음. 순서 ex3 → 이 6개 → gdo라서, **SDFFlow 사례 2는 GPU 0–2를 이 6개까지 자리 잡은 뒤에야 씀.** GPU 3은 그대로 (ex3 global/local/hybrid가 자리 잡은 뒤 사례 2 가능). follower4 → follower5 (pid 2600216).

- 12-06 07:57: **사례 1 HI-MGN Orig (gdo_T0) 학습 끝** (160/160 에폭, 오류 없음). 마지막 줄: 학습 손실 3.79e-3, 검증 4.15e-2 (약 11배 차이). 로컬로 가져옴: `output/gen_design_opt/gdo_T0/{model.pth,train.log,stdout.log}` (model.pth md5 d4616914320912e0b7c456f80fad574d, aarl과 같음). GPU 1에 8.7 GB 비었지만 HI-MGN-V 대기열은 20 GB가 필요해 새로 올린 것 없음.

- 12-06 새벽: **사례 2 업로드 4개 모두 끝 (md5 일치), HI-MGN 잡 사양을 aarl scheduler 세션에 보냄.** 명령 `bash /data/Lee/lee_scratch/mgn_ft/methods/MeshGraphNets/run_gdo_c2.sh <GPU> <CAP_GB>` (기본 12 GB, seed 42). 50k 노드라 VRAM·시간을 모르므로 먼저 200 스텝 측정 (s/스텝, 최대 VRAM, 멀티스케일 캐시 시간), 설정은 바꾸지 않음; 전체 60 에폭 = 업데이트 217,440. 배치 순서 (사용자 결정, scheduler 경유): HI-MGN-V global/local/hybrid_base_s42가 먼저, 사례 2는 그 뒤, 돌던 것은 멈추지 않음; GPU 3은 13,000 MiB 이상 비면 언제든 (follower3, pid 1042898). SDFFlow 사례 2는 대기 중, 시작은 12-08 낮 (GPU 2) ~ 12-09 (GPU 3) 예상.
  - 200 스텝 측정 (GPU 3, t1024와 같이): 1.2 s/스텝, 최대 VRAM 2.9 GB, 전체 ≈ 72.5 h (~3.1일). 시작~첫 스텝 38분 (mscache 549 s, 36.0 GB `ex11_drivaernetpp.mscache.4b3a7ab632.h5`, 전체 학습이 다시 씀). 측정 중 t1024 VAE 에폭 174 → 220 s.
  - 학습 샘플 20개에 자기 루프 간선 1개씩 (893만 2개), 간선 ~150,000개 중 하나, 보통 노드 (차수 6–10). MC512 감축의 흔적, 영향 무시할 만해서 다시 만들지 않음.
  - 배치: (a) 지금 GPU 3, CAP 6.5 GB로 요청 (사례 2 규칙 "먼저 비는 카드", t1024 20–25% 느려짐은 감수). **전체 학습 시작 12-06 01:00:10, GPU 3, PID/PGID 1317733**, 끝 예상 12-09 03:00–04:00. 로그 `/data/Lee/lee_scratch/mgn_ft/output/gdo_C2/{stdout,train}.log` (측정 줄 뒤에 이어 씀).
  - 12-06 사용자 결정 (scheduler 경유): **SDFFlow 사례 2는 HI-MGN-V global/local/hybrid_base_s42가 모두 자리 잡은 뒤, GPU 3 포함 모든 카드에서.** t1024가 끝난 GPU 3은 HI-MGN-V local 또는 hybrid가 먼저 씀. follower3 → follower4 (pid 2215205). 예상 (12-06 기준): Orig 158/160 → 오늘 09:00, Remesh-size 35/40 → 14:30–16:30, Remesh-grid 34/40 → 17:00–19:00, gdo_C2 3/60 (~4,380 s/에폭) → 12-09 03:00–04:00, t256·t1024 VAE 끝 12-07 07:00–08:00 후 FM.

- 12-05 밤: **사례 2 h5 4개 끝, aarl로 올리는 중.** HI-MGN 4,531/805대 (노드 50,008), SDFFlow 4,458/791대. SDFFlow에서 87대 빠짐 (71 F_D, 16 E_S): 차체와 바퀴가 닿는 곳에 면 4개가 공유하는 모서리 1–2개가 있어 닫힘 검사에서 떨어짐 (부품 하나하나는 닫혀 있음). MeshFix는 가장 큰 덩어리만 남겨 바퀴를 지울 수 있어 고치지 않음. gdo.tex 부록 차량 표에 한 줄 추가, PDF 다시 빌드 (48쪽). aarl 경로: SDFFlow `gdo_search/repo/dataset/geometry_generation/ex4_drivaernetpp{,_infer}.h5`, HI-MGN `mgn_ft/dataset/ex11_drivaernetpp{,_infer}.h5`, 설정 `mgn_ft/methods/MeshGraphNets/gdo_C2_config.txt` + `run_gdo_c2.sh`, `repo/configs/SDFFlow/geometry_generation/ex4/gdo_case2/`. md5: SDF e762a4b6…/edb2b09d…, MGN 51fc62ca…/baab34a0….

- 12-05 오후: **사례 2 닫힌 면 빌드 끝, h5 만들기 시작.** gdo.tex: 공식 분할 3,729/808/805와 제외 6대, 라벨 Cd 최대 0.320 (중앙값 0.273), 기준 정면 면적 2.346 m², 부록 차량 표 (분할, 제외, 노드 50,000, 같은 좌표계, 조건 11개, 항목별 드롭아웃, VAE/흐름 매칭 560/100, HI-MGN 입력 법선·Voronoi 4096/256·4,6,8,6,4·60 에폭). PDF 다시 빌드 (48쪽). SDFFlow 조건에 치수 6개 추가 (`add_drivaernetpp_conditions.py --dims_csv`, 치수 파일 `D:/CAE_datasets_raw/drivaernetpp_build/out/dims.csv`).

- 12-04 저녁: **사례 2 라벨 옮기기 검증 (차 5대).** 노드마다 가장 가까운 원본 값 → Cd 오차 평균 −3.2%; L2 투영 → −1.3% (−2.7…+1.6%), 감축 안 한 닫힌 면 −1.4%와 같음. 즉 옮기기 오차는 없어졌고 남은 차이는 닫힌 면·원본 데이터 자체의 바닥. 노드 수 50k (25k도 Cd는 같지만 필드가 거침). E_S 원본 면은 닫혀 있지 않아 원본 적분 Cd는 기록 안 함. gdo.tex 부록 사례 2 문단에 반영, PDF 다시 빌드. SDFFlow: `build_dataset.py --fixed_frame` (모든 차 같은 좌표계 → 크기와 Cd 연결 유지), `scripts/add_drivaernetpp_conditions.py` (cd, 정면 면적, cd·A, 가족 one-hot), 테스트 통과.

- 12-04 오후: **사례 2 결정 3개 채택** (5절 표). gdo.tex 3.4 설계 문제를 새 식으로 (고정 기준 면적의 C_D, 치수 범위 + 바퀴 중심 ± δ, k 3–5 × seed 3–5), 부록 차량 표 줄 추가. **5·6절 초안**: 표 budget (항목·원인·재메쉬끼리 공유 여부·대응), (a)–(d) 문단, 대리모델이 바꾸는 것, 일반성, 한계 5개 (CFD 확인 수, 치수 제약 추가), 결론 사례 1 문단을 빈칸 숫자 문장으로. PDF 다시 빌드 (48쪽). 빠른 디코딩 GPU 측정은 aarl scheduler 세션에 맡김 (결과 대기); 로컬 CPU 측정은 코어를 너무 써서 멈춤. 사례 2 데이터셋: 빌더 `D:/CAE_datasets_raw/drivaernetpp_build/src/{dnpp_car,batch_build,pack_h5}.py`, 노드 수 시험 중.

- 12-04 오전: **코드: 빠른 디코딩 (`opt_decode_stride`, `opt_decode_band`)과 독립 풀 모드 (`opt_noise_mode full`) 구현**, 테스트 통과. gdo.tex: 2.5 재메쉬 라벨 보간 방법 명시 (최근접 삼각형 무게중심 보간, 감축은 기존 노드를 남기므로 추가 보간 없음), 2.2 빠른 디코딩 빈칸 문구를 현재 상태로, 4.7.1 격자 사다리 표·본문 채움 (G1–G4 → L0–L4, 생성 모델 G1/G2와 이름 겹침 피함). 4절 표의 2.1 상태 바로잡음. 사례 2 다운로드 끝 확인.
- 12-04: **gdo.tex를 새 설계로 고침.** T0–T3 → Orig / Remesh-size / Remesh-grid, T1(대조) 삭제, 미세조정 → 처음부터 학습 (lr 1e-4, 업데이트 218,400, 160/4 · 40/1 에폭), 표 heldout/global/bias/budget 행·열 정리, 한계 2·3번 → "모델마다 seed 1개" 하나로, 사례 2의 control 행도 삭제. 같은 날부터 aarl GPU 잡은 "aarl scheduler" 세션이 관리하고, 이 세션은 논문·브레인스토밍만.
- 12-03 17:20: **이름 변경 T0 → Orig, T2 → Remesh-size, T3 → Remesh-grid** (aarl 폴더/설정 이름 `gdo_T*`는 그대로). **에폭 500/125 → 160/40** (업데이트 수 같음, 근거는 3절). Remesh-size는 GPU 0으로 옮김. gdo.tex는 아직 예전 이름과 T1.
- 12-03 16:47: **HI-MGN 세 모델로 확정: T0 (원본) vs T2 (크기 재메쉬) vs T3 (0.8 mm 격자 위치 재메쉬).** 모두 처음부터 새로 (scratch_s101은 쓰지 않음), aarl GPU 1. 아래 16:45 항목의 "T3 제외"는 취소. gdo.tex의 T1 부분은 아직 그대로.

- 12-03 16:45: **HI-MGN은 일반 (T0)과 증강 (T2) 두 모델만.** T1, T3 제외. 둘 다 처음부터, T0 500 에폭, T2 125 에폭 (업데이트 수 같음). gdo.tex의 T1/T3 부분은 아직 그대로.

- 12-03 16:30: **HI-MGN 보류 세트 424 → 423.** 잘린 STL `131_561` (data/30)을 `ex10_deepjeb_ver_infer.h5`와 `_infer_mc{0.8,1.29,1.6}.h5`에서 뺌 (원본 백업 `D:/CAE_datasets_raw/deepjeb_ver_fea/heldout_backup_1203_with_131_561/`; aarl `mgn_ft/dataset/old_with_131_561/`). 부모 54개 그대로. SDF 보류 세트는 424 그대로 (`611_428`은 FEA 정답이 없어 대리모델 평가에는 안 씀). gdo.tex: 데이터 분할 문단, 4.1 본문·표·그림 설명, 부록 데이터 표 (보류 423, 합계 2120, "5460 (training split)").

- 12-03 오후: **응력 = 노드 최댓값, 추론 재메쉬 수 R 여러 개.** gdo.tex 2.1 열린 결정 삭제 (노드 최댓값, 예측·FEA 동일), 3.2 I1: 후보마다 재메쉬 16개를 만들고 R = 1/2/4/8/16을 앞에서부터 잘라 평가, 표의 R은 결과로 정함. 그림 remesh_count 설명과 부록 표 맞춤.
- 12-03 오후: **CMA-ES 완전히 제외, 전역 선별만.** gdo.tex에서 삭제: 초록의 CMA-ES 비교 문장, 서론의 CMA-ES 문장과 목차의 '국소 탐색 비교', 기여 (c)를 "풀 크기에 따른 최적 설계"로, 2.4 '국소 탐색' 문단과 식 chart·penalty, 3.3 CMA-ES 설정 문단, 4.5절 전체 (그림 cmaes, 표 cmaes; 뒤 절 번호가 하나씩 당겨짐), 사례 2의 'CMA-ES 선택' 괄호, 논의 항목 (→ 풀 크기 논의로), 결론 항목 (4), 부록 CMA-ES 두 줄, 참고문헌 Hansen. 2.6의 "풀 최댓값이든 국소 탐색이든"도 풀 최댓값만으로.
- 12-03 오후: **사례 1 생성 모델을 무조건 생성으로.** 질량 조건 생성이 아니라 어차피 분포에서 뽑아 고르므로 부피·면적 조건을 뺌. gdo.tex: 초록·서론·기여, 2.2 (흐름 매칭 v(z,t), G(z0); 2.2.7 '조건의 한계' 삭제, 질량은 생성 메쉬에서 잰다는 문장은 2.4에 유지; 차량 생성 모델만 조건 임베딩·드롭아웃 0.2를 쓴다는 문단 추가), 2.4 (설계 = 노이즈; CMA-ES는 같은 날 따로 전부 삭제), 4.2 생성 모델 표 (조건 오차 → 1-NNA, COV/MMD; PointFlow 인용 추가), 그림 설명, 논의, 결론, 부록 표. 차량 (사례 2)은 Cd 조건부 그대로. A/B 설정 (`configs/SDFFlow/geometry_generation/ex1/aarl_tokens/t{256,1024}`): `use_conditions False`, 실행 폴더 `sdfflow_fullres_t{256,1024}_uncond`, `fm_cond_hidden 128` 유지 (시간 임베딩·AdaLN 폭이기도 함). 평가는 geogen_bench 방식 (1-NNA 주 지표, COV/MMD, 학습 데이터 최근접 거리, watertight) + VAE 재구성.
- 12-03: **SDFFlow 설정 확정 (토큰 수만 남음).** DeepJEB 원본 STL을 새로 받아 감축 없이 다시 만듦: 표면 점 16,384개 저장 중 매 스텝 8,192개 인코더 입력, SDF 풀 81,920개 (표면 근처 65,536 + 균일 16,384) 중 매 스텝 8,192개. 분할은 예전과 같은 1,713 / 424개 (잘린 STL 131_561 제외). 토큰은 256 vs 1024를 같은 레시피로 학습해 정함 (시간 분포 중심 −ln√(T/32)). 학습 레시피는 dataset_matrix ex1 설정 (VAE 1500 에폭 배치 8, 흐름 매칭 250 에폭)으로 바꿈. gdo.tex 2.2절·부록, sdfflow_framework.pptx (8,192점, 256토큰으로 표기) 고침.
- 12-02 저녁: **사례 1 전면 재시작.** 설계 변수 = 조건 2개, 노이즈는 설계마다 전체에서 새로, 모든 모델 새로 학습. gdo.tex 전체를 다시 씀: SDFFlow를 2.2절에 자세히, 결과 절은 모두 빈칸, 부록의 에폭 수를 바로잡음 (VAE 500 / 흐름 매칭 200). 참고문헌 5개 추가 (Fourier features, eikonal, logit-normal, classifier-free, PointNet++). 예전 사례 1 결과는 보관만 함.
- 12-02 14:00: 방법을 전역 선별로, CMA-ES를 비교로 바로잡음.
- 12-02 11:00: 보고서를 새로 씀.
- 12-02 09:45: 사례 2를 DrivAerNet++로 다시 설계, 오차 예산에 (d) 추가, DrivAerML 삭제.
- 12-01: 분석 A, F, search_028 끝 (이제 보관용).
