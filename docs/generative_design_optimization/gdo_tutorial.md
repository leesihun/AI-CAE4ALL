# GDO 따라하기: 깃허브 코드만으로 처음부터 끝까지

이 문서는 GDO(생성형 설계 최적화)를 **처음 해 보는 사람**을 위한 순서표입니다. 깃허브 저장소에 있는 코드만 씁니다.
어려운 내용(데이터 구조의 세부 사항, 오류 해석, config를 안전하게 고치는 법)은
[gdo_ai_context.md](gdo_ai_context.md)에 따로 모아 두었습니다. 막히면 그 문서를 AI 도우미(Claude, ChatGPT 등)에게 통째로 붙여 넣고
질문하세요.

> 이미 GDO를 해 본 사람을 위한 자세한 설명(연구에서 쓴 데이터, 재메쉬 증강 등)은 [gdo.md](gdo.md)에 있습니다.
> 그 문서는 저장소에 없는 연구용 스크립트도 다룹니다. 이 문서는 저장소에 있는 코드만 씁니다.

---

## 0. 한 장으로 보는 전체 흐름

```text
 DeepJEB 원본 (인터넷에서 받음)
   ├─ SurfaceMesh/*.stl ──► [1] SDF 데이터셋 (.h5) ──► [3] SDFFlow 학습 ──► "모양 생성기"
   └─ FieldMesh/*.h5    ──► [2] 메쉬 데이터셋 (.h5) ──► [4] HI-MGN 학습 ──► "빠른 응력 예측기"
                                                                               │
              [5] 생성기로 브래킷 1000개 생성 → 예측기로 응력·변위 채점 → 가장 가볍고 조건을 지키는 것 선택
                                                                               │
                                          [6] 고른 설계를 진짜 FEA로 다시 계산해서 확인
```

| 단계 | 하는 일 | 쓰는 코드 (저장소 안) | 결과물 |
| --- | --- | --- | --- |
| 1 | STL → SDF 데이터셋 | `methods/SDFFlow/scripts/build_dataset.py` | `dataset/geometry_generation/ex1_deepjeb_fullres.h5` (+ `_infer.h5`) |
| 2 | 브래킷마다 FEA를 풀어 메쉬 데이터셋 만들기 | `methods/SDFFlow/design_loop/build_deepjeb_fea.py` | `dataset/deterministic/deepjeb_fea.h5` (+ `_infer.h5`) |
| 3 | 모양 생성기 학습 | `configs/SDFFlow/gdo_tutorial/config_train_sdfflow.txt` | `output/gdo_tutorial/sdfflow/` |
| 4 | 응력 예측기 학습 | `configs/MeshGraphNets/gdo_tutorial/config_train_himgn.txt` | `output/gdo_tutorial/himgn/` |
| 5–6 | 생성, 채점, 선택, FEA 확인 | `configs/SDFFlow/gdo_tutorial/config_optimize_sdfflow.txt` | `output/gdo_tutorial/optimize/` |

3–6단계는 **Studio(웹 화면)에서 블록을 연결하고 Run 한 번**으로도 할 수 있고, 명령줄로 하나씩 해도 됩니다. 둘은 같은
프로그램을 실행합니다(7절).

### 용어 다섯 개

| 용어 | 뜻 |
| --- | --- |
| **SDF** | "이 점이 물체 안에서 얼마나 깊은가/밖에서 얼마나 먼가"를 숫자로 적은 것. 안은 음수, 밖은 양수, 표면은 0 |
| **SDFFlow** | SDF를 배워서 새 브래킷 모양을 만들어 내는 생성 모델 |
| **HI-MGN** | 메쉬 위에서 응력·변위를 예측하는 그래프 신경망. FEA보다 수천 배 빠른 대리 모델(surrogate) |
| **config** | 실행 설정 파일. 한 줄에 `이름 값` 하나씩 적힌 텍스트 |
| **FEA** | 유한요소해석. 진짜 물리 계산. 느리지만 정확함 |

---

## 1. 준비

### 1-1. 저장소와 파이썬 환경

```bash
git clone <저장소 주소> AI-CAE4ALL
cd AI-CAE4ALL
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
```

PyTorch는 그래픽카드(CUDA) 버전에 맞춰 먼저 설치합니다(<https://pytorch.org> 의 설치 명령을 그대로 복사).
그다음:

```bash
python -m pip install -e .                                  # 실행기(launcher)
python -m pip install -r studio/requirements.txt            # Studio
python -m pip install -r methods/SDFFlow/requirements.txt   # SDFFlow + FEA (gmsh, pyamg, cma)
python -m pip install pymeshfix matplotlib pyvista          # STL 수리, 그림
python -m pip install torch_geometric torch_cluster         # HI-MGN (설치가 까다로우면 AI 문서 참고)
```

확인:

```bash
python AI_CAE4ALL_main.py --list-models     # sdfflow, meshgraphnets 옆에 OK 가 나오는지 본다
```

> 이 문서의 명령은 bash 기준입니다. 여러 줄 명령의 줄 끝 `\`는 Windows PowerShell에서는 `` ` ``(백틱)으로 바꾸거나,
> 한 줄로 이어 쓰면 됩니다. `DEEPJEB`는 실제 폴더 경로(예: `D:/data/deepjeb`)로 바꿔 씁니다.

> 한 환경에 모두 설치하는 것이 가장 쉽습니다. 환경을 나누고 싶으면 `ai_cae4all.local.example.toml`을
> `ai_cae4all.local.toml`로 복사해 방법별 파이썬 경로를 적습니다(AI 문서 참고).

### 1-2. DeepJEB 원본 데이터 받기

DeepJEB(Hong et al., ASME JMD 2025, 라이선스 ODC-By 1.0)는 <https://dataset.narnia.ai/deepjeb.html> 에서 받습니다.
아래 세 폴더가 필요합니다. 저장소 **밖** 아무 곳에 두고, 그 위치를 `DEEPJEB`라고 부르겠습니다.

```text
DEEPJEB/
├── SurfaceMesh/   101_428.stl, 101_431.stl, ...   (2,138개, SDF 데이터셋용)
├── FieldMesh/     101_428.h5, ...                 (사면체 메쉬, 메쉬 데이터셋용, 하나에 약 40 MB)
└── Metadata/      test_split_random.json          (공식 시험용 분할: 214개)
```

`SurfaceMesh`는 `SurfaceMesh.tar.gz`로 받아지니 압축을 풀어 STL 파일들이 바로 들어 있는 폴더를 `DEEPJEB/SurfaceMesh`로 씁니다.
파일 이름 `101_428`에서 앞의 `101`이 **부모 모양 번호**입니다. 같은 부모에서 나온 형제 모양은 서로 아주 닮았습니다.

---

## 2. SDF 데이터셋 만들기 (모양 생성기용)

### 2-1. 무엇이 들어가나

`.h5` 파일 하나에 모양이 하나씩 `shapes/00000`, `shapes/00001`, ... 으로 들어갑니다.

| 항목 | 크기 | 뜻 |
| --- | --- | --- |
| `surface_points` | [16384, 3] | 표면 위의 점 (모양을 [-0.9, 0.9] 상자 안으로 줄여 둔 좌표) |
| `surface_normals` | [16384, 3] | 그 점의 바깥 방향 |
| `sdf_points` | [81920, 3] | 공간 속 질문 점 (표면 근처 65,536 + 상자 전체 16,384) |
| `sdf_values` | [81920] | 각 질문 점의 SDF 값 (안 = 음수) |
| `cond` | [5] | 크기 정보: bbox_x, bbox_y, bbox_z, volume, area |
| 속성 `source`, `group` | | 원본 STL 경로, 부모 번호 |

### 2-2. 만들기 (두 명령)

**① 부모 번호 표 만들기.** 형제 모양이 학습용과 시험용에 나뉘어 들어가지 않게 하려고 씁니다.

```bash
python -c "import glob,os,sys; d=sys.argv[1]; open('junk/deepjeb_groups.csv','w').write('stem,group\n'+''.join(f'{s},{s.split(\"_\")[0]}\n' for s in sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(d,'*.stl')))))" DEEPJEB/SurfaceMesh
```

(`junk/`는 버려도 되는 파일을 두는 폴더입니다. 없으면 만드세요.)

**② 데이터셋 만들기.** `methods/SDFFlow` 폴더에서 실행합니다.

```bash
cd methods/SDFFlow
python scripts/build_dataset.py \
    --mesh_dir DEEPJEB/SurfaceMesh \
    --output        ../../dataset/geometry_generation/ex1_deepjeb_fullres.h5 \
    --infer_output  ../../dataset/geometry_generation/ex1_deepjeb_fullres_infer.h5 \
    --infer_fraction 0.2 \
    --split_groups ../../junk/deepjeb_groups.csv \
    --repair --workers 8
cd ../..
```

| 인자 | 뜻 |
| --- | --- |
| `--mesh_dir` | STL 폴더 |
| `--output` / `--infer_output` | 학습용 / 시험용 파일 |
| `--infer_fraction 0.2` | 모양의 약 20%를 시험용으로 (부모 단위로 통째로) |
| `--split_groups` | ①에서 만든 부모 번호 표 |
| `--repair` | 구멍 난 STL을 메워 봄. DeepJEB에는 중복 면이 있어서 **꼭 필요** |
| `--workers 8` | CPU 8개로 동시에 처리 |

결과: 학습용 약 1,713개, 시험용 약 424개. 모양 하나에 CPU 1개로 몇 초 걸리므로 `--workers 8`이면 수십 분이면 끝납니다. 메울 수 없는 STL(예: 잘린 `131_561.stl`)은 건너뛰고 화면에 이유를 적습니다.

> **연습용으로 작게**: 처음에는 200개만 해 보세요. 저장소 맨 위에서 목록을 만들고
>
> ```bash
> python -c "import os,sys; d=sys.argv[1]; open('junk/first200.txt','w').write(''.join(os.path.splitext(n)[0]+'\n' for n in sorted(os.listdir(d))[:200] if n.endswith('.stl')))" DEEPJEB/SurfaceMesh
> ```
>
> 위 명령에 `--include_list ../../junk/first200.txt`를 붙입니다.

---

## 3. 메쉬 데이터셋 만들기 (응력 예측기용)

### 3-1. 이 단계가 하는 일

DeepJEB에 들어 있는 응력 값은 메쉬 점 순서와 짝이 맞지 않아 그대로 쓸 수 없습니다. 그래서 **모양만** 가져와서
저장소의 FEA로 응력을 직접 다시 계산합니다. 브래킷 하나마다:

```text
FieldMesh에서 겉면 읽기 → 크기 맞추기(길이 1.8) → gmsh로 사면체 메쉬 → 4가지 하중으로 선형 정적 해석
   → 겉면을 점 5,000개로 줄여서 저장 (단위: mm, MPa)
```

4가지 하중(GE 브래킷 챌린지): **수직**(35.6 kN, 위로), **수평**(37.8 kN), **대각**(42.3 kN), **비틀림**(565 N·m).
아래 판 양 끝의 볼트 패드를 고정하고, 위로 솟은 고리(러그)에 하중을 겁니다. 재료는 Ti-6Al-4V입니다.

### 3-2. 무엇이 들어가나

공통 메쉬 형식(`data/<번호>/nodal_data`, 크기 `[10, 1, 점 개수]`)입니다. **샘플 하나 = (브래킷 하나, 하중 하나)**이므로
브래킷마다 샘플이 4개 생깁니다.

| 행 | 내용 | 역할 |
| --- | --- | --- |
| 0, 1, 2 | x, y, z 좌표 (mm) | 위치 |
| 3 | von Mises 응력 (MPa) | **예측할 값** |
| 4 | 변위 크기 \|u\| (mm) | **예측할 값** |
| 5 | 수직 변위 u_z (mm) | **예측할 값** |
| 6, 7, 8, 9 | 하중 종류 표시 (수직, 수평, 대각, 비틀림 중 해당 칸만 1) | 입력으로만 읽음 |

그래서 HI-MGN config에는 `input_var 3`, `output_var 3`, `cond_var 4`, `use_node_types False`가 들어갑니다.
`mesh_edge`에는 점들 사이의 연결선이 들어갑니다.

### 3-3. 만들기 (한 명령)

```bash
cd methods/SDFFlow
python -m design_loop.build_deepjeb_fea \
    --raw DEEPJEB \
    --out ../../dataset/deterministic/deepjeb_fea.h5 \
    --cache ../../output/gdo_tutorial/fea_cache \
    --workers 8
cd ../..
```

| 인자 | 뜻 |
| --- | --- |
| `--raw` | DeepJEB 폴더 (FieldMesh, Metadata가 들어 있는 곳) |
| `--out` | 학습용 파일. 시험용 `deepjeb_fea_infer.h5`는 같은 폴더에 자동으로 생김 (DeepJEB 공식 분할) |
| `--cache` | 브래킷별 계산 결과를 저장. **중간에 끊겨도 다시 실행하면 이어서 함** |
| `--workers` | 동시에 푸는 브래킷 수 |
| `--limit 50` | 연습용: 앞의 50개만 |

시간: 브래킷 하나에 CPU 1개로 약 35–40초입니다. 2,138개를 8개로 나눠 돌리면 약 3시간 걸립니다.
`--limit 8`로 해 보면 1–2분 안에 학습용 24개, 시험용 8개 샘플이 나옵니다(직접 확인한 값).

### 3-4. 잘 만들어졌는지 확인

```bash
python -c "import h5py,sys; f=h5py.File(sys.argv[1]); k=list(f['data'])[0]; print(len(f['data']),'samples', f['data'][k]['nodal_data'].shape)" dataset/deterministic/deepjeb_fea.h5
```

`[10, 1, 4999]`처럼 첫 숫자가 10이면 맞습니다.

---

## 4. config 파일 읽는 법

config는 그냥 텍스트입니다.

```text
% 퍼센트로 시작하는 줄은 설명(주석)
model            meshgraphnets      ← 어느 방법을 쓸지
mode             train              ← train(학습) / inference(예측) / optimize(최적화) ...
dataset_dir      ../../dataset/deterministic/deepjeb_fea.h5
training_epochs  100
```

규칙 네 가지만 기억하세요.

1. **경로는 `methods/<방법 이름>/` 폴더 기준**입니다. 그래서 모든 경로가 `../../`로 시작합니다.
   `../../output/...` = 저장소 맨 위의 `output/` 폴더.
2. 결과물은 **항상 `output/` 아래**에 생깁니다. 데이터는 `dataset/` 아래에 둡니다.
3. 숫자를 `1e-4`처럼 쓰지 말고 `0.0001`로 씁니다.
4. 모르는 이름을 지어내면 경고가 납니다(`CFG-UNKNOWN-001`). 쓸 수 있는 이름은
   `python AI_CAE4ALL_main.py --describe sdfflow` 로 볼 수 있습니다.

### 4-1. 튜토리얼 config 네 개

| 파일 | 하는 일 | 읽는 것 | 만드는 것 |
| --- | --- | --- | --- |
| `configs/SDFFlow/gdo_tutorial/config_train_sdfflow.txt` | 모양 생성기 학습 (VAE 1500회 → 흐름 정합 250회) | SDF 데이터셋 | `output/gdo_tutorial/sdfflow/vae.pth`, `fm_best.pth` |
| `configs/MeshGraphNets/gdo_tutorial/config_train_himgn.txt` | 응력 예측기 학습 (100회) | 메쉬 데이터셋 | `output/gdo_tutorial/himgn/model.pth` |
| `configs/MeshGraphNets/gdo_tutorial/config_infer_himgn.txt` | 시험용 데이터로 예측기 점검. 최적화가 예측기를 부를 때도 이 파일을 씀 | `model.pth`, `deepjeb_fea_infer.h5` | `output/gdo_tutorial/himgn/infer/` |
| `configs/SDFFlow/gdo_tutorial/config_optimize_sdfflow.txt` | 1000개 생성 → 예측기로 채점 → 선택 → FEA 확인 | 위의 세 결과 | `output/gdo_tutorial/optimize/` |

### 4-2. 꼭 알아 둘 설정

| 설정 | 값 | 뜻 |
| --- | --- | --- |
| `latent_tokens`, `latent_dim` | 256, 32 | 생성기가 모양 하나를 기억하는 숫자의 양 (256 × 32) |
| `vae_training_epochs`, `fm_training_epochs` | 1500, 250 | 생성기 학습 횟수. 연습할 때는 20, 10 정도로 줄임 |
| `split_by_parent` | True | 형제 모양을 한쪽에만 둠 |
| `input_var`, `output_var`, `cond_var` | 3, 3, 4 | 메쉬 데이터셋의 행 구성 (3-2절) |
| `training_epochs` | 100 | 예측기 학습 횟수. 연습할 때는 3–5 |
| `opt_baseline_size` | 1000 | 만들어 볼 브래킷 수. 연습할 때는 50 |
| `opt_budget` | 0 | 0 = 탐색하지 않고 만들어 본 것 중에서 고르기(선별) |
| `opt_load_cases` | vertical, diagonal | 채점할 하중 |
| `opt_vertical_disp_max` | 0.2 | 수직 하중에서 위아래 처짐 한계 (mm) |
| `opt_fea_verify` | True | 마지막에 고른 설계를 진짜 FEA로 다시 계산 |

### 4-3. 실행 전에 검사만 하기

```bash
python AI_CAE4ALL_main.py --config configs/SDFFlow/gdo_tutorial/config_train_sdfflow.txt --check
```

`PASSED`가 나오면 실행해도 됩니다. 아직 만들지 않은 파일은 `PATH-INPUT-001`로 나오는데, 앞 단계를 끝내면 사라집니다.

---

## 5. 명령줄로 실행하기 (Studio를 안 쓸 때)

```bash
python AI_CAE4ALL_main.py --config configs/SDFFlow/gdo_tutorial/config_train_sdfflow.txt        # 3단계
python AI_CAE4ALL_main.py --config configs/MeshGraphNets/gdo_tutorial/config_train_himgn.txt    # 4단계
python AI_CAE4ALL_main.py --config configs/MeshGraphNets/gdo_tutorial/config_infer_himgn.txt    # (점검)
python AI_CAE4ALL_main.py --config configs/SDFFlow/gdo_tutorial/config_optimize_sdfflow.txt     # 5–6단계
```

3단계와 4단계는 서로 상관없으므로 GPU가 두 장이면 동시에 돌려도 됩니다(`gpu_ids`를 0과 1로 나눔).

---

## 6. Studio로 실행하기

### 6-1. 켜기

```bash
cd studio
python start_studio.py          # 브라우저에서 http://127.0.0.1:8080/index.html
```

### 6-2. 블록 놓고 연결하기

왼쪽 Library에서 블록을 끌어다 놓고, 출력 동그라미에서 입력 동그라미로 선을 끕니다.

> **빠른 길**: 캔버스 도구 모음의 **Import**로 `configs/SDFFlow/gdo_tutorial/gdo_tutorial_pipeline.json`을 열면 아래 10개 블록이
> 선과 값까지 모두 들어간 상태로 열립니다(두 학습 블록에는 튜토리얼 config가 이미 들어 있음). 그래도 아래 표는 한 번 읽어 두세요.

```text
[HDF5 Dataset]  SDF 학습용 ────────► [SDFFlow] ──────── model ─────────► [CAD Generator] ──► [Optimization] ──► [Export Results]
[HDF5 Dataset]  메쉬 학습용 ───────► [MeshGraphNets] ── surrogate ──────┘
                                           └──── model ──► [Inference Run] ──► [Evaluate Predictions]
[HDF5 Dataset]  메쉬 시험용 ───────────────────────────────┘ (data)                 ▲ (truth)
                                    └────────────────────────────────────────────────┘
```

| 블록 | 무엇을 넣나 |
| --- | --- |
| HDF5 Dataset (3개) | 경로: `dataset/geometry_generation/ex1_deepjeb_fullres.h5`, `dataset/deterministic/deepjeb_fea.h5`, `dataset/deterministic/deepjeb_fea_infer.h5` (저장소 맨 위 기준) |
| SDFFlow | Full config → **Load .txt** → `configs/SDFFlow/gdo_tutorial/config_train_sdfflow.txt` |
| MeshGraphNets | Full config → **Load .txt** → `configs/MeshGraphNets/gdo_tutorial/config_train_himgn.txt` |
| CAD Generator | 아래 표의 값으로 바꿈 |
| Optimization | 목표 `mass_kg` 최소화, 조건 `vertical_displacement_mm <= 0.2` |

**CAD Generator 블록 설정.** MeshGraphNets를 `surrogate` 입력에 연결하면 `mode optimize`, `opt_analysis surrogate`로
저절로 바뀝니다. 나머지는 오른쪽 Inspector에서 고칩니다(대부분 More optimization settings 안에 있음).

| 줄 | 값 |
| --- | --- |
| `opt_budget` | 0 |
| `opt_baseline_size` | 1000 (연습: 50) |
| `opt_noise_mode` | full |
| `opt_seed` | 1 |
| `opt_screen_batch` | 200 |
| `opt_load_cases` | vertical, diagonal (기본값 그대로) |
| `opt_vertical_disp_max` | 0.2 (기본값 그대로) |
| `opt_fea_verify` | True |

재료, 길이 단위(`opt_length_scale 0.10556` 등)는 기본값이 이미 이 데이터셋에 맞으니 건드리지 않습니다.

### 6-3. Validate → Run pipeline

1. 위쪽의 **Validate**를 누릅니다. 아래 서랍(drawer)에 문제가 있으면 목록이 나오고, **Fix now**를 누르면 해당 칸으로 갑니다.
2. 문제가 없으면 **Run pipeline**을 누릅니다.

---

## 7. Run을 누르면 무슨 일이 일어나나 (순서대로)

```text
 ① 브라우저가 블록마다 config 텍스트를 만든다 (블록의 값 + 선으로 연결된 경로)
        │
 ② Studio 서버가 그 텍스트를 파일로 저장한다
        studio/runtime/configs/<날짜-시각>-<블록>-<용도>-<임의값>.txt
        (예측기 연결용 추론 config도 여기 따로 저장: ...-surrogate-....txt)
        │
 ③ 사전 점검(preflight): 명령줄의 --check와 똑같은 검사
        설정 이름·값 → 파일 경로 → 파이썬 환경 → 데이터셋 구조 → 체크포인트 → 방법 자체 검사
        하나라도 오류면 아무것도 실행하지 않고 서랍에 오류를 보여 줌
        │
 ④ 작업(job) 폴더를 만든다
        studio/runtime/jobs/<job_id>/  ← job.json(상태), run.log(화면 출력 전체), pipeline.json(그래프)
        │
 ⑤ 단계를 차례로 실행한다 (앞 단계가 끝나야 다음 단계)
        각 단계 직전에 저장된 config를 한 번 더 점검하고,
        methods/<방법>/ 폴더에서  python <방법>_main.py --config <저장된 txt>  를 실행
        화면 출력은 run.log에 쌓이고 서랍에 실시간으로 보임
        한 단계가 실패하면(종료 코드 ≠ 0) 거기서 멈춤
        │
 ⑥ Evaluate, Optimization, Export 같은 분석 블록은 Studio 서버 안에서 바로 계산
        │
 ⑦ 결과 파일 경로가 블록 카드에 붙고, 블록을 눌러 그림·표를 볼 수 있다
```

### 7-1. 단계별로 무엇이, 어디로

| 순서 | 블록 | 실제로 실행되는 것 | 작업 폴더 (cwd) | 결과가 생기는 곳 |
| --- | --- | --- | --- | --- |
| 1 | SDFFlow (train) | `SDFFlow_main.py` | `methods/SDFFlow/` | `output/gdo_tutorial/sdfflow/` — `vae.pth`, `fm.pth`, `fm_best.pth`, `pipeline.log`, `vae.log`, `fm.log`, `vae_recon/`, `fm_samples/` |
| 2 | MeshGraphNets (train) | `MeshGraphNets_main.py` | `methods/MeshGraphNets/` | `output/gdo_tutorial/himgn/` — `model.pth`, `train.log`, 중간 그림 |
| 3 | Inference Run | `MeshGraphNets_main.py` (mode inference) | `methods/MeshGraphNets/` | `output/gdo_tutorial/himgn/inference/` (체크포인트 옆) |
| 4 | Evaluate Predictions | Studio 서버 | — | 블록 화면 (R², 오차 그림) |
| 5 | CAD Generator (optimize) | `SDFFlow_main.py` (mode optimize). 안에서 HI-MGN을 한 번 더 부름 | `methods/SDFFlow/` | SDFFlow 블록의 `output_dir` = `output/gdo_tutorial/sdfflow/` — `screening.csv`, `designs.h5`, `summary.json`, `report.md`, `optimized.stl`, `typical.stl`, `fea_verified.json`, `convergence.png` |
| 6 | Optimization | Studio 서버 | — | 블록 화면 (파레토 그림, 상위 설계 표) |
| 7 | Export Results | Studio 서버 | — | `studio/runtime/exports/<이름>-<토큰>/` |

> 명령줄로 `config_optimize_sdfflow.txt`를 실행하면 결과는 `output/gdo_tutorial/optimize/`에 생깁니다.
> Studio에서는 CAD Generator가 연결된 SDFFlow 블록의 `output_dir`을 쓰기 때문에 위치가 다릅니다.
> 같은 곳에서 최적화를 다시 돌리면 이전 결과 파일은 지워지고 새로 써집니다.

### 7-2. 폴더 지도

```text
AI-CAE4ALL/
├── dataset/                                   ← 1·2단계에서 만든 데이터
│   ├── geometry_generation/ex1_deepjeb_fullres.h5, ..._infer.h5
│   └── deterministic/deepjeb_fea.h5, deepjeb_fea_infer.h5
├── configs/                                   ← 튜토리얼 config (깃허브에 있음)
│   ├── SDFFlow/gdo_tutorial/
│   └── MeshGraphNets/gdo_tutorial/
├── output/gdo_tutorial/                       ← 모든 학습·최적화 결과
│   ├── fea_cache/        (2단계 브래킷별 계산 저장)
│   ├── sdfflow/          (생성기 + Studio 최적화 결과)
│   ├── himgn/            (예측기, infer/ 또는 inference/)
│   └── optimize/         (명령줄 최적화 결과)
└── studio/runtime/                            ← Studio가 쓰는 파일 (깃에 안 올라감)
    ├── configs/          (Run 때 저장된 config)
    ├── jobs/<job_id>/    (job.json, run.log, pipeline.json)
    └── exports/          (Export 결과)
```

---

## 8. 결과 읽기

- `report.md`: 사람이 읽는 요약. 고른 설계의 질량, 응력, 처짐, 그리고 **FEA verification** 절에 FEA로 다시 계산한 값.
- `screening.csv`: 만들어 본 설계 하나당 한 줄. `mass_kg`, `peak_von_mises_mpa`, `vertical_displacement_mm`, `feasible`(조건 통과 여부).
- `optimized.stl`: 고른 설계. `typical.stl`: 비교용으로 고른 "보통" 설계(질량이 중간인 것).
- `fea_verified.json`: FEA 재계산 전체 결과.

**판단은 FEA 숫자로 합니다.** 예측기 숫자는 후보를 빠르게 거르는 데만 씁니다. 그리고 이 FEA(4절점 사면체)는 실제보다
조금 단단하게 나오므로, 숫자는 **설계끼리 비교하는 데** 쓰고 절대값으로 인용하지 않습니다.

FEA 확인만 따로 다시 하고 싶으면:

```bash
cd methods/SDFFlow
python design_loop/verify_with_fea.py --run-dir ../../output/gdo_tutorial/optimize --json-out ../../output/gdo_tutorial/optimize/fea_verified.json
```

---

## 9. 막혔을 때

| 증상 | 먼저 볼 것 |
| --- | --- |
| Validate에 `PATH-INPUT-001` | 그 파일이 아직 없음. 데이터셋을 만들었는지, 앞 단계 학습이 끝났는지 확인 |
| `ENV-...` 오류 | 패키지가 빠졌거나 GPU 번호가 틀림 (`gpu_ids`) |
| `CFG-UNKNOWN-001` | 설정 이름 오타 |
| build_dataset에서 많은 STL이 건너뛰어짐 | `--repair`를 빠뜨렸는지 확인, `pymeshfix` 설치 |
| build_deepjeb_fea가 중간에 멈춤 | 다시 실행하면 `--cache`에서 이어서 함 |
| 메모리 부족 (CUDA out of memory) | `vae_batch_size`, `fm_batch_size`를 줄임 |
| 최적화에서 `torch_geometric` 없음 | SDFFlow 환경에 HI-MGN 패키지가 없음. 같은 환경에 설치하거나 `opt_surrogate_python` 지정 |

그래도 모르겠으면 [gdo_ai_context.md](gdo_ai_context.md)를 AI 도우미에게 붙여 넣고, 오류 메시지 전체와 쓰던 config 파일을 같이 주세요.

---

## 10. 체크리스트

- [ ] 파이썬 환경, `--list-models`에서 sdfflow / meshgraphnets가 OK
- [ ] DeepJEB의 SurfaceMesh, FieldMesh, Metadata 받기
- [ ] SDF 데이터셋 (`ex1_deepjeb_fullres.h5`, `_infer.h5`)
- [ ] 메쉬 데이터셋 (`deepjeb_fea.h5`, `_infer.h5`), 첫 숫자 10 확인
- [ ] config 네 개 `--check` 통과
- [ ] Studio: 블록 배치, Load .txt, CAD Generator 값, Validate 통과
- [ ] Run pipeline → `report.md`의 FEA verification 확인
