# XLEROBOT · 양팔 카페 테이블 정리

LeKiwi 이동 베이스에 SO-101 두 팔을 장착해 카페 테이블을 정리합니다. 상단 카메라와 양팔의 관절 상태를 읽고, 행주 집기·얼룩 닦기·행주 내려놓기·분리수거에 각각 학습한 ACT 정책을 사용합니다.

[실물 시연 영상 · 4분 34초](https://youtu.be/aKuPSh5MUjs) · [시뮬레이션 영상 · 89초](https://drive.google.com/file/d/1WkwRq0QLvZG1RTKJBfCMkkJisjQOA_9_/view) · [영상 구간표와 코드](LINKS.md) · [날짜별 이력](TIMELINE.md) · [시뮬레이션 실행 안내](simulation/README.md)

| 책상 위 얼룩 닦기 | 작업대에서 컵과 접시 정리 |
| --- | --- |
| [![책상 위 얼룩 닦기](media/frame-803.png)](https://drive.google.com/file/d/1WkwRq0QLvZG1RTKJBfCMkkJisjQOA_9_/view) | [![작업대에서 컵과 접시 정리](media/frame-1725.png)](https://drive.google.com/file/d/1WkwRq0QLvZG1RTKJBfCMkkJisjQOA_9_/view) |

두 장면은 Isaac Sim에서 재현한 동작입니다. 이미지를 누르면 시뮬레이션 영상을 볼 수 있습니다.

## 양팔 제어와 학습

| 구분 | 내용 |
|---|---|
| [실물 제어 코드](control/) | 3보드 검사, 양팔 원격조작, 카메라 수집, 4개 작업 실행 |
| [학습 코드](training/) | 시연 134건으로 작업별 ACT 모델 4개 학습, 분리수거 모델 3종 비교, 오프라인 평가 |
| [시뮬레이션](simulation/) | Isaac Sim 장면과 단계별 동작 검사 |

공개 코드에는 개인 장비의 설정·보정값, 원본 영상 데이터셋, 가중치, 기업·공동작업자 전용 배포본이 포함되지 않습니다. 아래 실물 기록은 당시 환경에서 얻은 결과입니다. 공개용으로 수정한 버전은 오프라인에서 검사했습니다.

## 실물에서 확인한 범위

카페 테이블 정리를 이동 5구간과 양팔 작업 4개, 모두 9단계로 나눴습니다. 이동은 Nav2가, 양팔 작업은 작업별로 학습한 ACT 모델이 맡습니다.

- 2026년 12월 21일 주행과 양팔 작업을 이어서 실물로 시연했습니다. 행주대로 이동해 행주를 집고, 테이블의 얼룩을 닦고, 돌아와 행주를 내려놓는 과정입니다.
- 작업대에서 쓰레기를 치우고 컵과 접시를 쌓는 작업은 다른 날 실물로 시연했습니다.
- 9단계 전체의 반복 성공률과 정차 오차는 아직 측정하지 않았습니다.

[실물 시연 영상](https://youtu.be/aKuPSh5MUjs)의 실물 장면은 1분 32초부터 나옵니다.

## 작업 기록

1. [시뮬레이션·리더암 텔레오퍼레이션](docs/01-simulation-teleoperation.md)
2. [실물 보정·양팔/베이스 통합·부팅 환경](docs/02-hardware-integration.md)
3. [시연 수집과 ACT 추론](docs/03-act-control-center.md)
4. [실물 시험·통합 시연 결과](docs/04-validation-demo.md)
5. [다른 환경에서의 실행 점검](docs/05-portability-updates.md)
6. [학습 데이터와 분리수거 모델 비교](docs/06-models.md)
7. [실험 기록과 문제 해결 과정](docs/experiments.md)

## 저장소에서 직접 확인하기

- [시뮬레이션 코드와 동작 데이터](simulation/)에서 씬 생성, 역기구학, 관절 궤적을 확인할 수 있습니다.
- [검증 결과](results/README.md)에서 시뮬레이션 검사 방법과 실물 시험 범위를 확인할 수 있습니다.
- 아래 명령은 Python 3.10 이상에서 실행합니다. 로봇이나 GPU 없이 단계별 프레임과 동작 조건을 검사합니다.

```bash
git clone https://github.com/boinlee/XLEROBOT.git
cd XLEROBOT
python3 simulation/check_motion.py
```

이 기록은 2026년 12월 28일 기준입니다. [다른 프로젝트 · LEKIWI](https://github.com/boinlee/LEKIWI) · [전체 작업 목차](https://github.com/boinlee/robotics-worklog)
