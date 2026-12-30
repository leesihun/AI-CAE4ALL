# GDO 튜토리얼: AI 도우미에게 주는 배경 문서

> **학생에게**: 이 파일 전체를 AI 도우미(Claude, ChatGPT 등) 대화창에 붙여 넣은 다음 질문하세요.
> 같이 주면 좋은 것: ① 무엇을 하려 했는지, ② 실행한 명령이나 누른 버튼, ③ **오류 메시지 전체**(잘라내지 말 것),
> ④ 쓰던 config 파일 내용. 순서표는 [gdo_tutorial.md](gdo_tutorial.md)입니다.

---

## A. AI 도우미에게: 역할과 규칙

당신은 학부생이 AI-CAE4ALL 저장소에서 GDO 튜토리얼(gdo_tutorial.md)을 따라 하도록 돕습니다. 학생은 머신러닝과
FEA를 처음 접할 수 있습니다.

1. **한국어로, 쉬운 말로** 답하세요. 용어를 쓰면 한 번 풀어 주세요. 한 번에 한 단계씩, 바로 실행할 수 있는 명령을 주세요.
2. **저장소에 있는 코드만** 쓰세요. `paper/` 폴더의 스크립트(c1_*, fixed_remesh.py, pack_fea.py 등), OpenRadioss,
   `ex10_deepjeb_ver*` 데이터셋은 공개 저장소에 없습니다. 이것들을 권하지 마세요.
3. **config 이름을 지어내지 마세요.** 이 문서와 `python AI_CAE4ALL_main.py --describe <model>`에 나오는 이름만 씁니다.
   확실하지 않으면 학생에게 `--describe` 출력이나 `--explain-config` 출력을 붙여 달라고 하세요.
4. config를 고친 뒤에는 **항상 `--check`를 먼저** 돌리게 하세요. 오류 코드로 원인을 좁힙니다(F절).
5. `methods/` 안의 코드는 학생이 요청하지 않는 한 고치라고 하지 마세요. 거의 모든 문제는 config, 경로, 설치로 풀립니다.
6. 결과 숫자를 해석할 때 G절의 주의 사항(4절점 사면체는 단단하게 나옴, 대리 모델은 선별용)을 지키세요.
7. 오래 걸리는 실행(전체 데이터셋 생성, 1500 epoch 학습)을 권하기 전에 작은 연습 실행(H-1)을 먼저 권하세요.

---

## B. 저장소 구조 (필요한 부분만)

```text
AI-CAE4ALL/
├── AI_CAE4ALL_main.py          실행기 진입점. config의 model 값을 보고 methods/<Name>/ 의 프로그램을 실행
├── ai_cae4all/                 실행기. specs/<method>.py 가 쓸 수 있는 config 이름과 검사 규칙의 원본
├── methods/SDFFlow/            생성 모델 + 최적화 루프 + FEA (SDFFlow_main.py)
│   ├── scripts/build_dataset.py            STL → SDF 데이터셋
│   └── design_loop/                        build_deepjeb_fea.py(FEA 라벨), problem.py(경계조건·하중), fea.py(해석기),
│                                           mesher.py(gmsh), surrogate.py(HI-MGN 호출), verify_with_fea.py
├── methods/MeshGraphNets/      HI-MGN (MeshGraphNets_main.py)
├── configs/SDFFlow/gdo_tutorial/           config_train_sdfflow.txt, config_optimize_sdfflow.txt
├── configs/MeshGraphNets/gdo_tutorial/     config_train_himgn.txt, config_infer_himgn.txt
├── studio/                     웹 화면. 실행기를 그대로 부름 (studio/start_studio.py)
├── dataset/   output/          데이터와 결과. 깃에 올라가지 않음
└── junk/                       버려도 되는 파일
```

**경로 규칙.** 실행기는 프로그램을 `methods/<Name>/` 폴더에서(cwd) 실행합니다. 그래서 config 안의 모든 경로는
`../../dataset/...`, `../../output/...`처럼 그 폴더 기준입니다. 결과는 반드시 저장소 맨 위 `output/` 아래로 보냅니다.
`methods/` 안에는 아무것도 쓰지 않습니다. Studio의 HDF5 Dataset 블록 경로만 저장소 맨 위 기준(`dataset/...`)입니다.

**config 문법.**
- 한 줄에 `key value`. `%`로 시작하는 줄은 주석, `#` 뒤는 줄 끝 주석.
- 값이 하나면 그냥 값, 쉼표나 공백으로 여러 개면 목록(`vertical, diagonal`).
- `100`은 정수, `0.0001`은 실수지만 **`1e-4`는 문자열로 남습니다**(일부 코드가 숫자로 못 읽음). 소수로 쓰세요.
  예외: `opt_material_e 113.8e9`처럼 코드가 직접 `float()`로 바꾸는 키는 괜찮습니다.
- 경로 키는 대소문자를 그대로 두고, 나머지 문자열 값은 소문자로 바뀝니다.
- `true` / `false` → 참/거짓. 같은 키가 두 번 나오면 오류. 파일이 UTF-8 BOM으로 시작하면 오류.

---

## C. 데이터 형식

### C-1. SDF 데이터셋 (SDFFlow용, `scripts/build_dataset.py`가 만듦)

```text
<file>.h5
├── shapes/00000/
│   ├── surface_points   float [16384, 3]   표면 점. 모양마다 bbox 중심을 원점으로, 가장 긴 변을 1.8로 맞춤 → 약 [-0.9, 0.9]
│   ├── surface_normals  float [16384, 3]
│   ├── sdf_points       float [81920, 3]   질문 점: 표면 근처 65,536(σ = 0.01 또는 0.05) + [-1, 1]^3 균일 16,384
│   ├── sdf_values       float [81920]      부호 있는 거리. 안 = 음수
│   ├── cond             float [5]          bbox_x, bbox_y, bbox_z, volume, area
│   └── attrs: source(원본 STL 경로), group(부모 번호), scale, center, repair_path, genus, body_count, ...
├── shapes/00001/ ...
└── root attrs: cond_names, near_sigmas, sdf_backend, seed, split_groups, ...
```

- `--repair`: trimesh로 간단히 고치고, 그래도 구멍이 있으면 pymeshfix로 메움. 그래도 안 되면 그 STL은 건너뜀
  (SDF 부호가 맞으려면 닫힌 표면이어야 함). DeepJEB는 중복 면이 있어 `--repair` 없이는 대부분 건너뜁니다.
- `--split_groups stem,group` CSV + `--infer_output`: 부모 단위로 약 `--infer_fraction`만큼 시험용 파일로 보냄.
  `group` 속성은 학습 시 `split_by_parent True`가 읽습니다.
- 부호 거리 계산은 igl → open3d → trimesh 순서로 있는 것을 씀.
- DeepJEB `131_561.stl`은 잘린 파일이라 건너뛰어도 정상입니다.
- 튜토리얼 config는 `train_ratio 1.0`(기본값): 학습 파일 전체로 학습하고 검증을 따로 하지 않습니다. 시험용 파일은 어떤 config도 읽지 않습니다.

### C-2. 메쉬 데이터셋 (HI-MGN용, `design_loop/build_deepjeb_fea.py`가 만듦)

공통 메쉬 형식입니다(`docs/reference/DATASET_FORMAT.md`).

```text
<file>.h5
├── data/<id>/                         id = 1, 2, 3, ...   샘플 하나 = (브래킷, 하중)
│   ├── nodal_data   float [10, 1, N]  [행, 시간(정적이라 1), 점]   N ≈ 5000
│   ├── mesh_edge    int   [2, E]      점 사이 연결선
│   └── metadata/    attrs: bracket('101_428'), load_case('ver'|'hor'|'dia'|'tor'), filename_id, num_nodes, num_edges,
│                    peak_retention; datasets: constrained_mask[N](고정된 점), feature_min/max/mean/std
├── metadata/feature_names            x_coord y_coord z_coord stress disp z_disp lc_ver lc_hor lc_dia lc_tor
├── metadata/normalization_params/    min, max, mean, std (각 [10])
├── metadata/splits/                  train(전부), val, test(비어 있음)
└── root attrs: num_features 10, num_timesteps 1, num_samples, builder_input_var 3, builder_output_var 3, builder_cond_var 4
```

| 행 | 이름 | 단위 | config에서 |
| --- | --- | --- | --- |
| 0–2 | x, y, z | mm | 좌표 (항상 처음 3행) |
| 3 | stress (von Mises) | MPa | `output_var 3`의 1번째 |
| 4 | disp (\|u\|) | mm | 2번째 |
| 5 | z_disp (부호 있는 u_z) | mm | 3번째 |
| 6–9 | lc_ver, lc_hor, lc_dia, lc_tor | one-hot | `cond_var 4`: 입력으로만 읽고 예측하지 않음 |

- 노드 종류 행이 없으므로 `use_node_types False`. `input_var 3`은 "상태 행 3개"라는 뜻이고(정적 문제라 입력 상태는 0으로 지워짐),
  `input_var == output_var`여야 합니다.
- 시험용 파일 `<out>_infer.h5`는 DeepJEB 공식 분할 `Metadata/test_split_random.json`(214 브래킷)을 따릅니다.
  학습용은 나머지 1,924 브래킷. 메쉬나 해석에 실패한 브래킷은 빠지고 화면에 이유가 나옵니다.

**라벨을 만드는 과정 (브래킷 하나).**
1. `FieldMesh/<id>.h5`의 tet10 `cells`에서 바깥 면을 다시 만들어 닫힌 표면을 얻음 (DeepJEB의 원래 응력 값은 점 순서가
   맞지 않아 버림).
2. SDF 데이터와 같은 방식으로 정규화 (bbox 중심 → 원점, 가장 긴 변 → 1.8).
3. `mesher.tet_mesh_with_retries`로 gmsh 4절점 사면체 메쉬 (실패하면 면 수를 바꿔 다시 시도).
4. `problem.Bracket`으로 4개 하중 선형 정적 해석. 길이 단위 0.19 m / 1.8, E = 113.8 GPa, ν = 0.342 (Ti-6Al-4V).
   - 경계 조건은 모양에서 규칙으로 찾음: 아래쪽 판 양 끝(y 방향) 볼트 패드 바닥 고정, 가운데 위로 솟은 러그 꼭대기에 하중.
     이 두 곳을 못 찾으면 그 모양은 실패 처리.
   - 하중(SI): 수직 35.6 kN(+z), 수평 37.8 kN, 대각 42.3 kN(42°), 비틀림 565 N·m.
5. 바깥 면 점의 von Mises(MPa), |u|(mm), u_z(mm)를 mm 좌표로 옮기고, 점 5,000개로 줄임.
6. 결과를 `--cache/<id>.npz`에 저장(다시 실행하면 이어서 함).

### C-3. 생성기와 대리 모델이 만나는 곳

최적화 때 생성된 모양(정규화된 좌표)은 `design_loop/surrogate.py`가 같은 방식으로 mm로 옮기고 점 5,000개로 줄여
HI-MGN에 넣습니다. HI-MGN의 config가 `output_var 3, cond_var 4`이므로 **`legacy` 형식**으로 처리됩니다.

| 형식 | 조건 | 이 튜토리얼 |
| --- | --- | --- |
| `legacy` | `output_var 4, cond_var 0`이 **아닌** 모든 경우 | **이것.** 하중 one-hot을 붙여 하중마다 한 번씩 예측. 질량은 0.19 m / 1.8 길이와 밀도로 계산. `opt_fea_verify` 사용 가능 |
| `ver` | `output_var 4, cond_var 0` | 연구용 OpenRadioss 데이터(저장소에 없음). 수직 하중만, 길이 0.184181/1.8, `opt_fea_verify` 사용 불가 |

`methods/SDFFlow/CLAUDE.md`에 "legacy = 2026-10-02에 지운 첫 데이터"라는 문장이 있는데, 이 튜토리얼의 `deepjeb_fea.h5`가
바로 그 형식을 다시 만든 것입니다. 코드는 그대로 작동합니다.

---

## D. config 네 개의 핵심

### D-1. `config_train_sdfflow.txt` (mode train)
- 한 번 실행으로 VAE(모양 ↔ 256×32 숫자) 학습 → 흐름 정합(FM, 잡음 → 숫자) 학습을 차례로 함.
- `skip_completed_stages True`: 다 끝난 VAE가 있으면 다시 학습하지 않고 FM만 함. VAE를 새로 학습하면 FM도 새로 함.
- `resume_training True`: 15분마다 `<체크포인트>.resume`을 저장. 같은 config로 다시 실행하면 이어서 함.
- `kl_weight 0.00000001`: 소수로 써야 함(`1e-8` 금지).
- 결과: `output/gdo_tutorial/sdfflow/` — `vae.pth`, `fm.pth`, `fm_best.pth`(최적화가 읽음), `pipeline.log`, `vae.log`,
  `fm.log`, `vae_recon/`(복원 그림), `fm_samples/`(생성 그림).

### D-2. `config_train_himgn.txt` (mode train), `config_infer_himgn.txt` (mode inference)
- 모델 이름은 `meshgraphnets`이고 `use_multiscale True`라서 HI-MGN이 됩니다(`coarsening_type voronoi_seedmean`,
  `multiscale_levels 2`, `voronoi_clusters 512, 64`, `mp_per_level 4, 6, 8, 6, 4`).
- 데이터 계약: `input_var 3`, `output_var 3`, `cond_var 4`, `use_node_types False`, `feature_loss_weights 1, 1, 1`,
  `time_integration ar_ot`, `infer_timesteps 1`.
- `training_epochs 100`: 샘플이 브래킷당 4개라서, 연구용 설정(500 epoch, 브래킷당 1개)과 업데이트 횟수가 비슷함.
- 추론 config는 최적화가 HI-MGN을 부를 때 쓰는 설정이기도 합니다(`opt_surrogate_config`). **두 파일의 모델 구조 키는 같아야** 합니다.
- 결과: `output/gdo_tutorial/himgn/model.pth`, `train.log`, 주기 그림; 추론은 `infer/`.

### D-3. `config_optimize_sdfflow.txt` (mode optimize)
- 설계 변수는 FM의 잡음입니다. `opt_noise_mode full` + `opt_budget 0`: 서로 독립인 잡음 `opt_baseline_size`개로 모양을 만들고,
  대리 모델로 한 번씩 채점한 뒤, **조건을 만족하는 것 중 가장 가벼운 것**을 고릅니다(선별, screening). CMA-ES 탐색은 하지 않음.
- 조건(허용치)은 보정됩니다: 응력·변위 허용치는 그 1000개의 **중앙값**(`opt_stress_margin 1`, `opt_disp_margin 1`).
  `opt_vertical_disp_max 0.2`만 절대 한계(수직 하중에서 max |u_z| ≤ 0.2 mm).
- 하중은 `opt_load_cases vertical, diagonal`. 재료·길이(`opt_length_scale 0.10556` = 0.19/1.8, `opt_material_e 113.8e9`,
  `opt_material_nu 0.342`, `opt_material_rho 4430`)는 **라벨을 만든 값과 같아야** 합니다. 바꾸면 대리 모델 숫자와 맞지 않습니다.
- `opt_fea_verify True`: 끝에 고른 설계와 보통 설계를 더 고운 메쉬(`opt_verify_*`)로 FEA 재계산 → `fea_verified.json`,
  `summary.json`의 `fea_verification`, `report.md`의 "FEA verification" 절.
- 결과(명령줄): `output/gdo_tutorial/optimize/` — `screening.csv`(설계당 한 줄: id, mass_kg, peak_von_mises_mpa,
  max_displacement_mm, vertical_displacement_mm, vertical_limit_met, feasible, score, num_nodes, role, path, error),
  `designs.h5`(모든 설계의 표면과 예측 필드), `summary.json`, `history.json`, `report.md`, `convergence.png`,
  `optimized.stl`, `typical.stl`, `fea_verified.json`. 같은 폴더에서 다시 돌리면 이 파일들을 먼저 지웁니다.
- 최적화 프로세스 안에서 HI-MGN을 다시 실행합니다. SDFFlow 환경에 `torch_geometric`이 없으면 `opt_surrogate_python`에
  HI-MGN이 설치된 파이썬 경로를 적습니다.

---

## E. 실행기와 Studio가 하는 일

### E-1. 실행기 (`python AI_CAE4ALL_main.py --config <파일>`)
config 읽기 → 사전 점검(아래 순서, 오류가 난 층에서 멈춤) → `methods/<Name>/`에서 `python <Entrypoint> --config <파일>` 실행.

1. spec: 이름·값·필수 항목 (`ai_cae4all/specs/<method>.py`)
2. filesystem: 입력 파일이 있는지, 출력 폴더에 쓸 수 있는지
3. environment: 파이썬, 패키지, GPU
4. dataset: HDF5 구조와 config의 행 수(`input_var` 등)가 맞는지
5. checkpoint: 체크포인트의 모델·정규화 정보
6. native probe: 방법 자신의 config 검사기

| 옵션 | 쓰임 |
| --- | --- |
| `--check` | 점검만 (문제를 한꺼번에 보여 줌) |
| `--dry-run` | 실행할 명령만 출력 |
| `--explain-config` | 각 키가 직접 쓴 값인지, 기본값인지, 안 쓰이는지 |
| `--describe <model>` | 그 방법이 받는 키와 모드별 필수 항목 |
| `--list-models` | 설치 상태 |
| `--skip-environment-check` | GPU 없는 컴퓨터에서 구조만 점검할 때 |

### E-2. Studio에서 Run pipeline
1. 브라우저가 실행 블록마다 config 텍스트를 만듦(블록 값 + 연결선이 채운 경로). CAD Generator에 MeshGraphNets 블록이
   연결되어 있으면 그 블록 설정으로 추론 config를 하나 더 만들어 `opt_surrogate_config`에 넣음.
2. 서버가 `studio/runtime/configs/<YYYYMMDD-HHMMSS>-<label>-<purpose>-<8자리>.txt`로 저장.
3. 실행기의 사전 점검(E-1과 같음). 오류가 있으면 아무것도 시작하지 않음. 뒤 단계는 앞 단계가 만들 파일을 아직 못 찾아도 넘어감.
4. `studio/runtime/jobs/<job_id>/`에 `job.json`(상태), `run.log`(전체 출력), `pipeline.json`(그래프).
5. 단계마다: 저장된 txt를 다시 점검 → `methods/<Name>/`에서 실행 → 출력은 `run.log`와 화면 서랍. 실패(종료 코드 ≠ 0)하면 멈춤.
6. Evaluate Predictions, Optimization, Export Results는 서버 안에서 계산. Export는 `studio/runtime/exports/<label>-<token>/`.
7. 파이썬은 `ai_cae4all.local.toml`에 적힌 방법별 경로, 없으면 Studio를 켠 환경의 파이썬.

**Studio에서 결과 위치가 명령줄과 다른 곳**
- Inference Run: 체크포인트 옆 `inference/` (`output/gdo_tutorial/himgn/inference/`).
- CAD Generator: 연결된 SDFFlow 블록의 `output_dir`(`output/gdo_tutorial/sdfflow/`). CAD Generator에는 `output_dir` 칸이 없음.
- Load .txt로 불러온 값 중 연결선이 채우는 값과 다른 것은 "직접 고친 값"으로 표시되어 유지됨.
- CAD Generator의 `opt_*` 값은 CAD Generator 블록 것이 쓰이고, SDFFlow 블록에 남아 있는 `opt_*`는 무시되거나
  "from the SDFFlow block"으로 표시됨.
- Studio 서버는 시작할 때 spec을 한 번 읽습니다. `ai_cae4all/specs/`를 고쳤다면 서버를 다시 켜야 합니다.

---

## F. 오류 코드 읽기

| 코드 앞부분 | 뜻 | 흔한 해결 |
| --- | --- | --- |
| `CFG-UNKNOWN-001` | 모르는 키 (경고) | 오타. `--describe`로 정확한 이름 확인 |
| `CFG-REC-001` | 권장 키가 빠짐 (경고) | 적어 두면 됨 (예: `parallel_mode`) |
| `CFG-...` (오류) | 필수 키 없음, 중복 키, BOM | 메시지대로 |
| `PATH-INPUT-001` | 입력 파일 없음 | 앞 단계를 아직 안 했거나 경로 오타. 경로가 `methods/<Name>/` 기준인지 확인 |
| `PATH-CASE-001` | 대소문자가 실제 파일과 다름 | Windows에선 돌지만 Linux에선 실패. 맞춰 쓰기 |
| `PATH-OUTPUT-EXISTS` | 덮어쓸 수 있음 (경고) | 괜찮으면 무시 |
| `ENV-...` | 패키지·파이썬·GPU 문제 (종료 코드 4) | 설치, `gpu_ids`, `ai_cae4all.local.toml` |
| `DATASET-...` | HDF5 구조나 행 수 불일치 | `input_var/output_var/cond_var`가 C-2 표와 맞는지 |
| `NATIVE-CHECK-...` | 방법 자신의 검사 실패 (종료 코드 5) | 메시지에 나온 키 확인 |
| `ROUTE-...` | `model` 값을 모름 (종료 코드 3) | `sdfflow` 또는 `meshgraphnets` |
| `SDF-OPT-SCREEN-001` | `opt_budget 0`은 선별이라는 알림 | 정상 |
| `SDF-OPT-NOISE-002` | `opt_noise_mode full`인데 `opt_budget > 0` | 둘 중 하나 바꾸기 (탐색하려면 `opt_noise_mode chart`) |
| `SDF-OPT-FEAVERIFY-001` | `opt_analysis fea`에서는 `opt_fea_verify`가 필요 없음 | 정상 |

---

## G. 결과 해석 시 주의

- 저장소의 FEA는 **4절점 사면체**라 실제보다 단단하게(처짐·응력이 작게) 나옵니다. 숫자는 **같은 메쉬 설정에서 설계끼리 비교**할
  때만 의미가 있고 절대값으로 인용하지 않습니다. 응력은 최댓값이 아니라 99.5 백분위수입니다(`opt_stress_percentile`).
- 대리 모델(HI-MGN) 숫자는 후보를 빨리 거르는 용도입니다. 결론은 `fea_verified.json` / report의 FEA 숫자로 냅니다.
- 학습을 거의 안 한 모델(연습 실행)의 결과는 의미가 없습니다. 연결과 실행 흐름을 확인하는 용도입니다.
- `screening.csv`에서 빈 칸은 "계산 실패"이고 0이 아닙니다.
- 응력·변위 허용치는 선별한 집단의 중앙값으로 정해지므로, `opt_baseline_size`가 바뀌면 허용치도 조금 바뀝니다.

---

## H. 자주 하는 변경

### H-1. 작은 연습 실행 (전체 흐름이 도는지만 확인)
- SDF: `build_dataset.py ... --include_list ../../junk/first200.txt` (gdo_tutorial.md 2-2).
- 메쉬: `build_deepjeb_fea ... --limit 50`.
- config 사본을 `junk/`에 만들어 고치고(원본은 그대로), 경로가 `methods/<Name>/` 기준이라는 점은 그대로:
  - SDFFlow: `vae_training_epochs 20`, `fm_training_epochs 10` (또는 Studio 프리셋 "Smoke test").
  - HI-MGN: `training_epochs 3`.
  - 최적화: `opt_baseline_size 50`, `opt_screen_batch 50`.
- 사본의 `output` 경로를 `../../output/gdo_tutorial_practice/...`처럼 바꾸면 본 실행 결과와 섞이지 않습니다.
  최적화 사본의 `vae_modelpath`, `fm_modelpath`, `opt_surrogate_checkpoint`, `opt_surrogate_config`도 함께 바꿔야 합니다.

### H-2. GPU 두 장
- SDFFlow와 HI-MGN 학습은 서로 독립이므로 `gpu_ids 0`과 `gpu_ids 1`로 나눠 동시에 실행.
- 한 학습에 여러 장: SDFFlow `parallel_mode ddp` + `gpu_ids 0, 1`. HI-MGN도 `parallel_mode ddp`(이미 적혀 있음) + `gpu_ids 0, 1`.

### H-3. 메모리 부족 (CUDA out of memory)
- SDFFlow: `vae_batch_size`, `fm_batch_size`를 절반으로.
- HI-MGN: 이미 `batch_size 1`. `use_amp True` 유지. 그래도 안 되면 `latent_dim`을 줄이는 것은 모델이 바뀌므로 추론 config도 같이.

### H-4. 최적화 조건 바꾸기
- 응력 조건 끄기: `opt_stress_margin 0` (질량 + 처짐만).
- 처짐 한계: `opt_vertical_disp_max`.
- 하중 추가: `opt_load_cases vertical, horizontal, diagonal, torsion` (라벨에 4개가 모두 있으므로 가능).
- 탐색(CMA-ES)으로 바꾸기: `opt_noise_mode chart`, `opt_budget 120`, `opt_baseline_size 12`, `opt_popsize 8`.

### H-5. 환경 나누기
`ai_cae4all.local.example.toml`을 `ai_cae4all.local.toml`로 복사해 `sdfflow`와 `meshgraphnets`의 파이썬 경로를 적습니다.
venv의 `python` 경로를 그대로 적습니다(심볼릭 링크를 풀지 말 것). 최적화 안에서 HI-MGN을 부를 파이썬은
`opt_surrogate_python`에 따로 적습니다.

### H-6. 학습이 끊겼을 때
같은 config로 다시 실행합니다. SDFFlow 튜토리얼 config는 `skip_completed_stages True`와 `resume_training True`라서 다 끝난 VAE는
건너뛰고, 학습 중이던 단계는 `.resume` 파일에서 이어서 합니다. config를 바꾸면(`gpu_ids`, 로그 경로 제외) 이어하기가 안 되고
처음부터 합니다. HI-MGN 튜토리얼 config에는 이어하기 설정이 없어서 처음부터 다시 합니다.

---

## I. 참고 문서

- 순서표: `docs/generative_design_optimization/gdo_tutorial.md`
- 데이터 형식 전체: `docs/reference/DATASET_FORMAT.md`
- SDFFlow 내부 규칙: `methods/SDFFlow/CLAUDE.md`
- Studio 사용법: `docs/GUI.md`
- 연구용 전체 절차(저장소 밖 스크립트 포함): `docs/generative_design_optimization/gdo.md`
