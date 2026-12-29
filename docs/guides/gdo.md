# GDO 실행 가이드 (생성형 설계 최적화)

GDO는 생성 모델 **SDFFlow**가 만든 설계를 대리모델 **HI-MGN**으로 거르고,
남은 후보를 FEA로 확인하는 설계 최적화입니다. 이 문서는 데이터 준비부터
Studio 배치, GUI에서 config 바꾸기, 학습, 선별과 FEA 확인까지의 순서를
정리합니다. 같은 내용을 그림과 함께 담은 편집 가능한 PPT와 Studio에 바로
불러올 수 있는 파이프라인 파일은 로컬 전용 폴더 `Claude outputs/GDO_guide/`
(git에 없음)에 있습니다: `GDO_guide.pptx`, `GDO_guide.pdf`, `gdo_pipeline.json`.

키와 기본값의 기준은 `ai_cae4all/specs/` 입니다. 이 문서와 코드가 다르면
코드가 맞습니다.

## 1. 동작 방식과 6단계

1. 기존 FEA 해를 같은 표면의 새 메쉬 3개에 옮겨(재메쉬 증강) HI-MGN을 학습합니다.
2. 노이즈 → SDFFlow → 새 설계 N = 10⁴개를 만들고, HI-MGN이 처짐을 예측합니다.
3. 조건 근처에서 가벼운 후보를 골라, 후보마다 새 메쉬 16개로 다시 예측해
   평균(재메쉬 평균)한 뒤 가벼운 순서로 FEA를 돌립니다. **최종 값은 항상 FEA입니다.**

| 단계 | 입력 | 출력 | 어디서 |
| --- | --- | --- | --- |
| 1 데이터 준비 | STL, FEA 결과 | SDF HDF5, 메쉬 HDF5 | 스크립트 |
| 2 생성 모델 학습 | SDF HDF5 | `vae.pth`, `fm_best.pth` | Studio |
| 3 대리모델 학습 | 메쉬 HDF5 | `model.pth` | Studio |
| 4 풀 생성·선별 | 두 체크포인트 | `screening.csv`, `designs.h5` | Studio |
| 5 재메쉬 평균 | 후보 목록 | 후보별 예측 평균 | 스크립트 |
| 6 FEA 확인 | 후보 STL | FEA 질량·처짐 | 스크립트 |

예제 문제(DeepJEB 브래킷): 질량 최소, 조건 max|u_z| ≤ 0.25 mm, 러그 구멍
+z 35.6 kN, 볼트 구멍 4개 고정, Ti-6Al-4V (E 113.8 GPa, ν 0.342,
ρ 4470 kg/m³). 기준 설계는 학습 데이터 중 조건을 만족하는 최경량 1.124 kg.

## 2. 데이터셋 양식

### SDF HDF5 (SDFFlow가 읽음)

```text
ex1_deepjeb_fullres.h5
└─ shapes/00000/ … 01712/
   ├─ surface_points   [16384, 3]   표면 점 (학습 때 8,192개씩 새로 뽑음)
   ├─ surface_normals  [16384, 3]
   ├─ sdf_points       [81920, 3]   표면 근처 65,536 + 공간 균일 16,384
   ├─ sdf_values       [81920]      내부 음수, 외부 양수
   └─ cond             [5]          bbox_x, bbox_y, bbox_z, volume, area
```

형상마다 [-0.9, 0.9]³ 안으로 옮기고 줄입니다 (attrs `center`, `scale`로 되돌림).
브래킷 생성 모델은 무조건 생성이라 `cond`는 쓰지 않습니다 (`use_conditions False`).

### 메쉬 HDF5 (HI-MGN이 읽음)

`data/{id}/nodal_data` = `[8, 1, N≈5000]`, `mesh_edge` = `[2, E]`, 샘플 attrs
`parent`. 행 순서가 계약입니다 (단위 mm, MPa):

| 행 | 이름 | 역할 |
| --- | --- | --- |
| 0–2 | x, y, z | 좌표 (입력, 예측 안 함) |
| 3–6 | u_x, u_y, u_z, von_mises | 예측 대상 (`input_var 4`, `output_var 4`, `cond_var 0`) |
| 7 | node_type | 0 자유 표면, 1 볼트 구멍 (고정), 2 러그 구멍 (하중) |

### 파일

| 파일 | 내용 | 개수 | 쓰는 곳 |
| --- | --- | --- | --- |
| `geometry_generation/ex1_deepjeb_fullres.h5` | SDF 학습 형상 | 1,713 | SDFFlow 학습 |
| `geometry_generation/ex1_deepjeb_fullres_infer.h5` | SDF held-out | 424 | 생성 모델 평가 |
| `deterministic/ex10_deepjeb_ver.h5` | 원본 메쉬 + FEA 해 | 1,697 | HI-MGN Orig |
| `deterministic/ex10_deepjeb_ver_fxcl.h5` | 원본 + 재메쉬 3개 (5000 노드) | 5,792 | Remesh-seed |
| `deterministic/ex10_deepjeb_ver_fxmx.h5` | 원본 + 재메쉬 3개 (3500–7000 노드) | 5,792 | Remesh-nodes |
| `deterministic/ex10_deepjeb_ver_infer.h5` | held-out 원본 메쉬 | 423 | 대리모델 채점 |
| `…_infer_fxcl.h5`, `…_infer_fxmx.h5` | held-out 원본 + 재메쉬 16개 | — | 메쉬를 바꿨을 때 채점 |

모두 `dataset/` 아래 (git에 없음). config에서는 `../../dataset/...`로 씁니다.
5,792 = 학습 1,365 × 4 + 검증 146 + 테스트 186.

## 3. 데이터셋 만들기

**STL → SDF HDF5** (Studio 블록 없음):

```bash
cd methods/SDFFlow
OUT=../../dataset/geometry_generation
python scripts/build_dataset.py \
  --mesh_dir <STL 폴더> \
  --output $OUT/ex1_deepjeb_fullres.h5 \
  --infer_output $OUT/ex1_deepjeb_fullres_infer.h5 \
  --infer_fraction 0.2 --split_groups <stem,group CSV> \
  --repair --num_surface 16384 --num_near 65536 \
  --num_uniform 16384 --workers 8
```

`--split_groups`는 같은 부모 시드를 학습/held-out 한쪽에만 둡니다.
`--fixed_frame`은 크기·위치가 설계값일 때 모든 형상을 한 좌표계로 둡니다.

**FEA → 메쉬 HDF5**: OpenRadioss 선형 정적 (tet4 0.7 mm) → 경계면과 노드별
u, von Mises 추출 → 군집으로 5,000 노드 (원래 노드만 남으므로 해 보간 없음) →
기하 규칙으로 노드 타입 → 8행 HDF5. 스크립트는
`methods/SDFFlow/design_loop/build_deepjeb_mgn.py` (행 구성, 분할, 표면 decimate)와
`paper/generative_design_optimization/scripts/pack_fea.py` (OpenRadioss 결과 → 같은
8행 형식)입니다. FEA 원본(npz)은 `D:/CAE_datasets_raw/deepjeb_ver_fea`.

**재메쉬 증강** (형상은 그대로, 메쉬만 새로): FEA 경계면의 SDF를 0.8 mm 격자에서
계산해 marching cubes로 표면 하나를 만들고, 해를 가장 가까운 점에서 선형 보간해
옮긴 뒤, 군집 시작 위치(`cl`) 또는 시작 위치와 노드 수(`mx`)만 바꿔 메쉬 3개를
만듭니다.

```bash
cd paper/generative_design_optimization/scripts
python -B fixed_remesh.py build OUT --workers 8
python -B fixed_remesh.py pack_train OUT cl ex10_deepjeb_ver_fxcl.h5
python -B fixed_remesh.py pack_eval OUT cl ex10_deepjeb_ver_infer_fxcl.h5
```

## 4. Studio에 배치하기

`cd studio && python start_studio.py` → `http://127.0.0.1:8080/index.html`.
가장 빠른 길은 캔버스 툴바의 **Import**로 `gdo_pipeline.json`을 불러와
경로만 내 PC에 맞게 고치는 것입니다. 템플릿에서 시작하려면 *SDFFlow train
(DeepJEB)*을 고르고 MeshGraphNets, HDF5 Dataset 블록을 추가합니다
(*Design optimization* 템플릿은 SDFFlow 체크포인트가 생기기 전까지 빨간색이고
대리모델 블록이 없습니다).

블록 10개, 연결 10개:

| 보내는 블록 · 포트 | 받는 블록 · 포트 |
| --- | --- |
| HDF5 Dataset ① (`ex1_deepjeb_fullres.h5`) · configured dataset | SDFFlow · training data |
| HDF5 Dataset ② (`ex10_deepjeb_ver_fxcl.h5`) · configured dataset | MeshGraphNets · training data |
| SDFFlow · saved model | CAD Generator · SDFFlow model |
| MeshGraphNets · saved model | CAD Generator · HI-MGN surrogate |
| HDF5 Dataset ③ (`ex10_deepjeb_ver_infer.h5`) · configured dataset | Inference Run · dataset |
| MeshGraphNets · saved model | Inference Run · saved model |
| Inference Run · predictions | Evaluate Predictions · predictions |
| HDF5 Dataset ③ · configured dataset | Evaluate Predictions · ground truth |
| CAD Generator · CAD candidates | Optimization · candidate |
| Optimization · Pareto designs | Export Results · artifact |

HI-MGN을 *HI-MGN surrogate* 포트에 꽂으면 CAD Generator가 `mode optimize`,
`opt_analysis surrogate`가 되고, `opt_surrogate_checkpoint`는 연결된 블록의
modelpath로, `opt_surrogate_config`는 Validate·Run 때 자동으로 채워집니다.
ex10 계약이면 `opt_load_cases vertical`, `opt_length_scale 0.102323`,
`opt_material_rho 4470`, `opt_fea_verify False`가 고정됩니다 (회색 칸).

## 5. GUI에서 config 바꾸기

블록 값은 어디서 바꾸든 같은 config 하나에 들어가고, Validate/Run 때
`studio/runtime/configs/`에 .txt로 저장된 뒤 launcher preflight를 거쳐
실행됩니다.

1. **인스펙터**: 블록을 클릭하면 오른쪽에 핵심 설정이 나옵니다. 입력 즉시
   반영됩니다. `auto` 표시는 연결에서 온 값이며, 직접 입력하면 수동 값이 되고
   지우면 다시 연결을 따릅니다. CAD Generator는 나머지 `opt_*` 키를
   *More optimization settings*를 펼쳐서 바꿉니다.
2. **Full config 창** (인스펙터의 Full config 버튼): 모든 키를 섹션별로
   보여줍니다. 왼쪽 위 검색창에 키 이름 일부(예: `voronoi`)를 치면 그 키만
   남습니다. 오른쪽 FLAT .TXT 칸을 고쳐 쓰고 *Parse & apply*로 적용할 수도
   있습니다. *Run preflight*는 이 블록만 검사하고, *Save file & close*로 닫습니다.
   상태 표시: REQUIRED 필수, SET 내가 넣음, defaulted 기본값, inactive 이 모드에서 안 씀.
3. **프리셋** (Full config 위쪽 목록 → *Apply preset*): MeshGraphNets와 SDFFlow에
   있습니다. 경로, `opt_*`, seed, epoch 수, 데이터 계약은 바꾸지 않습니다.
   GDO 브래킷 설정은 프리셋이 아니라 아래 .txt에 있습니다.
4. **Load .txt** (권장): 논문 설정을 그대로 씁니다.
   - `configs/SDFFlow/geometry_generation/ex1/aarl_tokens/t256/config_train_sdfflow.txt`
   - `configs/MeshGraphNets/hyperparameter_sweep/gdo/config_train_{orig,seed,nodes}_s42.txt`
     (Orig / Remesh-seed / Remesh-nodes)
5. **Validate**: 실행 없이 preflight만 돌립니다. `CFG-DEFAULT-001`(기본값 사용),
   `CFG-REC-001`(권장 키 비어 있음), `SDF-OPT-SCREEN-001`(`opt_budget 0` = 선별만)은
   안내입니다. 빨간 오류는 *Fix now*로 그 칸으로 이동합니다. CLI로는
   `python AI_CAE4ALL_main.py --config <cfg> --check`.

## 6. config 인자

**SDFFlow 학습**: `mode train` (VAE 1,500 epoch → 흐름 매칭 250 epoch 연속),
`split_by_parent True`, `latent_tokens 256`, `latent_dim 32`,
`num_encoder_points 8192`, `num_query_points 8192`, `kl_weight 1e-8`,
`use_conditions False`, `vae_batch_size 8`, `fm_batch_size 64`, `fm_hidden 512`,
`fm_blocks 12`, `fm_time_logit_mean -1.04` (= -ln √(토큰/32)), `fm_latent_draws 8`,
`seed 42` (두 번째 생성기는 43).

**HI-MGN 학습**: `model meshgraphnets`, `input_var 4`, `output_var 4`,
`cond_var 0`, `use_node_types True`, `positional_features 4`,
`time_integration ar_ot`, `infer_timesteps 1`, `use_multiscale True`,
`multiscale_levels 2`, `voronoi_clusters 512, 64`, `mp_per_level 4, 6, 8, 6, 4`,
`message_passing_num 28`, `latent_dim 128`, `batch_size 1`, `learningr 1e-4`,
`use_amp True`, `use_ema True`, `ema_decay 0.99`, `train_ratio 0.8`,
`split_group_attr parent`, `split_seed 42`, `write_preprocessing False`,
`training_seed 42` (43, 44 반복). 세 대리모델은 업데이트 수를 218,400으로 맞춥니다:

| | Orig | Remesh-seed | Remesh-nodes |
| --- | --- | --- | --- |
| dataset_dir | `_ver.h5` | `_fxcl.h5` | `_fxmx.h5` |
| 학습 샘플 | 1,365 | 5,460 | 5,460 |
| training_epochs | 160 | 40 | 40 |
| warmup_epochs / val_interval | 4 / 4 | 1 / 1 | 1 / 1 |

**CAD Generator (mode optimize)**: `opt_analysis surrogate`, `opt_budget 0`
(CMA-ES 없이 한 번 선별), `opt_baseline_size 10000` (시험용 1000),
`opt_noise_mode full` (`opt_budget 0`일 때만 허용), `opt_seed` 풀마다 다르게,
`opt_vertical_disp_max 0.25`, `mc_resolution 256`, `ode_steps 50`,
`opt_decode_stride 3`, `opt_decode_band 1.5`, `opt_screen_batch 200`,
`opt_surrogate_target_nodes 5000`. SDFFlow 환경에 torch_geometric이 없으면
`opt_surrogate_python`에 MGN 환경 python을 지정합니다.

## 7. 학습과 실행

SDFFlow와 HI-MGN은 서로 기다리지 않습니다. 따로 학습하고 (블록마다 GPU 하나),
둘 다 끝나면 CAD Generator를 돌립니다. Studio에서는 각 블록의 Train 또는
*Run pipeline*, CLI에서는:

```bash
python AI_CAE4ALL_main.py --config <sdfflow cfg> --check
python AI_CAE4ALL_main.py --config <sdfflow cfg>
python AI_CAE4ALL_main.py --config <himgn cfg>
```

끊긴 학습은 `resume_training True`로 이어 합니다.

**논문 규모 선별과 FEA 확인**은 `paper/generative_design_optimization/scripts/c1/`
스크립트로 돌립니다 (aarl 경로가 들어 있으니 `C1_ROOT`, `MGN`, `PY` 환경변수로
바꿔 씁니다):

```bash
bash c1_job.sh S GEN GPU 10000      # 풀 하나 (seed S), GEN = vae.pth, fm_best.pth 폴더
python c1_fea.py ROOT --nproc 2     # FEA 레인, 여러 개 동시 가능
```

`c1_pool.py` (풀 생성) → `c1_score.sh` (세 대리모델 채점) → `c1_select.py`
(u_z ≤ 0.25 × 1.06인 설계 중 가벼운 30개) → `c1_remesh.py` (후보마다 새 메쉬 16개
+ FEA용 STL) → `c1_score.sh` (16개 평균, 탐색 메쉬는 뺌) → `c1_fea.py` (평균
예측이 조건을 만족하는 후보를 가벼운 순으로 OpenRadioss, 1회 약 17분).
논문 설정은 생성기 2개 × 풀 5개 = 10만 설계, 확인 여유 μ = 0 / 0.05.

**재메쉬 평균이 필요한 이유**: 1만 개 중 예측이 좋은 설계를 고르면, 탐색 메쉬에서
우연히 낮게 예측된 설계가 함께 뽑힙니다 (선택 편향). 고른 뒤 만든 새 메쉬의
오차는 선택과 무관하므로, 16개 평균이 이 낙관을 지웁니다. 탐색 메쉬를 평균에
넣으면 낙관의 1/(R+1)이 다시 들어옵니다. Studio의 CAD Generator 선별은 탐색 메쉬
예측 하나만 쓰므로, `screening.csv`의 후보는 FEA 전에 재메쉬 평균으로 다시
걸러야 FEA 횟수가 줄어듭니다.

## 8. 결과 파일

| 파일 (CAD Generator `output_dir`) | 내용 |
| --- | --- |
| `screening.csv` | 설계별 한 줄: id, mass_kg, vertical_displacement_mm, vertical_limit_met, feasible, num_nodes, error |
| `designs.h5` | 선별한 모든 설계의 표면과 예측 필드 (Optimization 화면의 View design) |
| `optimized.stl` / `typical.stl` | 조건을 만족한 가장 가벼운 설계 / 질량 중간 설계 |
| `summary.json`, `report.md` | 한계값, 선별 요약, 백엔드 기록 |

스크립트 풀 폴더 `pool_<seed>/`: `meta/`, `graphs/`, `latents.npy`,
`scores/<T0|T4|T5>/` (대리모델별 u_z), `sel/shortlists.csv`, `fea_list.csv`,
`rm/` (재메쉬), FEA 결과는 `ROOT/fea/<seed>_<i>.json`.

## 9. 자주 막히는 곳

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| Design optimization 템플릿이 빨간색 | SDFFlow 체크포인트가 없음 | SDFFlow 학습을 먼저 |
| held-out 없이 학습됨, 최신 체크포인트만 남음 | `train_ratio` 기본값 1.0 | `train_ratio 0.8` + `split_group_attr parent` |
| `PATH-MUTATE-002` | `write_preprocessing` 기본값 켜짐 | `write_preprocessing False` |
| `opt_noise_mode` 오류 | `full`인데 `opt_budget`이 0이 아님 | `opt_budget 0` |
| HI-MGN 호출에서 torch_geometric 없음 | SDFFlow 환경으로 MGN을 부름 | `opt_surrogate_python`에 MGN 환경 python |
| spec을 고쳤는데 GUI가 예전 값 | Studio는 시작할 때 spec을 한 번 읽음 | Studio 서버 재시작 |
| 학습이 갑자기 느려짐 | 다른 작업과 GPU 공유 | 카드 하나에 하나씩 |
| 선별 후보가 FEA에서 자주 탈락 | 선택 편향 | FEA 전에 재메쉬 16개 평균 |
