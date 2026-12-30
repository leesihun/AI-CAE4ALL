# 생성형 설계 최적화 (GDO)

SDFFlow가 만든 브래킷 설계를 HI-MGN 예측기로 거르고, 남은 후보를 FEA로
확인하는 설계 최적화의 문서를 모은 폴더입니다.

## 처음 하는 사람 (학부생 튜토리얼)

깃허브에 있는 코드만으로 끝까지 갈 수 있는 경로입니다.

| 파일 | 내용 |
| --- | --- |
| [gdo_tutorial.md](gdo_tutorial.md) | 순서표: 설치, SDF·메쉬 데이터셋 만들기, config, Studio 배치, Run을 누르면 무엇이 어디로 가는지 |
| [gdo_ai_context.md](gdo_ai_context.md) | AI 도우미에게 통째로 붙여 넣는 문서: 파일 안의 구조, config 규칙, 오류 코드, 안전한 변경 |
| `GDO_tutorial.pptx` / `GDO_tutorial.pdf` | 튜토리얼 발표자료 (30장, PowerPoint에서 편집 가능) |
| [`configs/SDFFlow/gdo_tutorial/gdo_tutorial_pipeline.json`](../../configs/SDFFlow/gdo_tutorial/gdo_tutorial_pipeline.json) | Studio에서 **Import**로 여는 튜토리얼 파이프라인 |

튜토리얼 config는 [`configs/SDFFlow/gdo_tutorial/`](../../configs/SDFFlow/gdo_tutorial/)와
[`configs/MeshGraphNets/gdo_tutorial/`](../../configs/MeshGraphNets/gdo_tutorial/)에 있습니다.

## 연구용 전체 절차

| 파일 | 내용 |
| --- | --- |
| [gdo.md](gdo.md) | 데이터 형식과 생성, Studio 배치, GUI에서 config 바꾸기, 학습, 선별과 FEA 확인 (저장소 밖 스크립트 포함) |
| `GDO_guide.pptx` / `GDO_guide.pdf` | 같은 내용의 발표자료 (38장, 편집 가능) |
| [gdo_pipeline.json](gdo_pipeline.json) | Studio에서 **Import**로 여는 연구용 파이프라인 |

키와 기본값의 기준은 [`ai_cae4all/specs/`](../../ai_cae4all/specs/)입니다. 문서와 코드가
다르면 코드가 맞습니다.
