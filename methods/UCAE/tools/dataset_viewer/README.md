# 데이터셋 뷰어

`F:/CAE_datasets/foundation_model`의 데이터셋을 표본마다 열어 봅니다. 해석 조건과 결과를 3D로 보고, 변수 값을 표로 보고, `.h5` 파일 구조를 그대로 살펴봅니다. 데이터와 생성 폴더는 읽기만 합니다.

## 시작

`AI-CAE4ALL/output/ucae/tools/DatasetViewer.exe`를 두 번 누르면 뷰어 창이 열리고, 창을 닫으면 꺼집니다. Python이 없어도 됩니다. 화면은 Edge나 Chrome으로 그립니다.

코드를 고친 뒤에는 `build_exe.bat`으로 exe를 다시 만듭니다(결과는 `output/ucae/tools/`에 생기고 git에는 들어가지 않습니다). 생성 코드(`materials.py`, `names_ko.py`)는 `output/ucae/archive/experiments/ucae_v1/research_20261224_structural_data/build`에서 읽습니다.

Python으로 실행하려면 `start.bat`을 두 번 누르거나 `python server.py`를 실행합니다. 브라우저에 <http://127.0.0.1:8781> 이 열리고, 검은 창을 닫으면 꺼집니다. 필요한 패키지는 numpy와 h5py입니다.

`python server.py --port 8790 --no-browser`처럼 포트를 바꾸거나 브라우저를 열지 않게 할 수 있습니다.

## 화면

위쪽에서 데이터셋을 고르고, 왼쪽 목록에서 표본을 고릅니다.

| 탭 | 내용 |
|---|---|
| 3D | 형상 위에 조건이나 결과 변수를 색으로 표시합니다. 변형, 단면, 시간 재생이 되고, 절점을 누르면 그 절점의 값이 나옵니다. |
| 변수 표 | 변수마다 최소, 최대, 평균, 표준편차, NaN 수, 0의 수, 파일에 저장된 정규화 값. 변수 이름을 누르면 분포가 나옵니다. 아래에는 절점별 값 표가 있고, 정렬과 절점 번호 이동이 됩니다. |
| 파일 구조 | group과 dataset의 계층, shape, dtype, 압축, attribute. dataset을 누르면 값을 표로 보여 줍니다. |
| 요약 | 데이터셋 전체의 표본 수와 분포 |

해석 조건이 있는 데이터셋(`structural`, 작업 폴더)은 3D 화면에 지지 조건, 하중, 접촉, 재료, 해석기 설정이 함께 나오고, 오른쪽에 결과 변수의 범위가 나옵니다. 결과 이름을 누르면 3D에 표시됩니다. 조건이 없는 데이터셋은 mesh, 격자, 점 중 파일에 맞는 모양으로 그립니다.

## 새 데이터셋

따로 등록하지 않습니다. 새 파일이 생기면 **새로 고침**을 누르세요.

- 구조 데이터셋: `structural/<이름>.h5`, `<이름>_infer.h5`
- 그 밖의 데이터셋: `foundation_model/<이름>.h5`, `<이름>_infer.h5`
- 아직 계산 중인 데이터셋: `_typical_build/*/*/queue.json`이 있는 작업 폴더. 끝난 형상부터 보입니다. 같은 이름의 완성 파일이 생기면 그것으로 바뀝니다.

데이터셋을 처음 열 때만 목록을 만드느라 오래 걸립니다(`static`은 약 1분, `deformed_abc`는 약 1분 30초). 목록은 AI-CAE4ALL의 `output/ucae/dataset_viewer`에 저장되며, 지워도 다시 만들어집니다.

## 정보의 출처

| 내용 | 읽는 곳 |
|---|---|
| 모든 변수 값, 파일 구조, attribute, 정규화 값 | 데이터셋 h5 |
| 요소, 하중 하나하나의 이름과 크기, 시간 이력, 접촉 쌍 | 생성 폴더의 mesh(`.npz`)와 case(`.json`) 파일 |
| increment, iteration, 계산 시간 | 생성 폴더의 `out/done/*.json` |
| 증분 방식, HHT alpha 같은 해석기 설정 | 생성 코드의 설정을 옮겨 적은 것 (`data.py`의 `settings`) |

생성 폴더가 없으면 요소를 `mesh_edge`로 복원하고 하중을 합계 하나로 보여 줍니다. 생성 코드의 해석기 설정이 바뀌면 `settings`도 고쳐야 합니다.

작업 폴더의 파일에는 변수 이름과 단위가 없어서, 구조 데이터의 정해진 행 순서(43행 또는 49행)와 SI 단위를 씁니다.

## 파일

- `data.py`: 데이터셋 목록, 해석 조건 읽기
- `h5view.py`: 파일 구조, 변수 표, 결과 값, 조건 없는 표본의 그림
- `names_more.py`: 화면에 쓰는 한글 이름. 없는 이름은 영어로 나옵니다.
- `server.py`: 웹 서버
- `app.py`, `build_exe.bat`: exe의 시작 코드와 만드는 명령
- `web/`: 화면
- `test_viewer.py`: 데이터셋마다 몇 표본을 열어 검사 (`python test_viewer.py`)

폴더 위치는 환경 변수 `DV_DATA`(구조 데이터셋), `DV_ROOT`(그 밖의 데이터셋), `DV_BUILD`(작업 폴더), `DV_CODE`(생성 코드), `DV_CACHE`로 바꿀 수 있습니다.
