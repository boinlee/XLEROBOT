# XLEROBOT 코드와 영상

[실물 제어 코드](control/) · [학습 코드](training/) · [시뮬레이션](simulation/)

[프로젝트 홈](README.md) · [실물 시연 영상](https://youtu.be/aKuPSh5MUjs) · [시뮬레이션 영상](https://drive.google.com/file/d/1WkwRq0QLvZG1RTKJBfCMkkJisjQOA_9_/view)

## 영상에서 작업 찾기

아래 구간표는 시뮬레이션 영상 기준이며 1920×1080, 24fps입니다. 시작 시각은 초 단위이며 프레임 번호는 0부터 셉니다.

| 순서 | 동작 | 시작 | 프레임 | 길이 |
| --- | --- | ---: | ---: | ---: |
| 1 | 행주대 앞으로 이동 | 0.000초 | 0–94 | 3.958초 |
| 2 | 왼손으로 집어 오른손에 넘기기 | 3.958초 | 95–399 | 12.708초 |
| 3 | 행주 쥔 채 책상 앞으로 | 16.667초 | 400–582 | 7.625초 |
| 4 | 얼룩 닦기 | 24.292초 | 583–1024 | 18.417초 |
| 5 | 행주 쥔 채 행주대로 | 42.708초 | 1025–1202 | 7.417초 |
| 6 | 행주 내려놓기 | 50.125초 | 1203–1455 | 10.542초 |
| 7 | 작업대 앞으로 이동 | 60.667초 | 1456–1552 | 4.042초 |
| 8 | 쓰레기 → 컵 → 접시 정리 | 64.708초 | 1553–1898 | 14.417초 |
| 9 | 대기 자리로 복귀 | 79.125초 | 1899–2135 | 9.875초 |

## 직접 볼 수 있는 코드

[카페 씬 생성](simulation/room/build_room.py) · [양팔 역기구학](simulation/room/arm_ik.py) · [실행기](simulation/scenario.py) · [동작 검사](simulation/check_motion.py)

## 자료별 출처와 접근 범위

| 자료 | 링크 | 구분 |
| --- | --- | --- |
| XLeRobot | [Vector-Wangel/XLeRobot](https://github.com/Vector-Wangel/XLeRobot) | 외부 원본·공개 |
| SO-101 모델 | [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) | 외부 원본·공개 |
| LeRobot | [huggingface/lerobot](https://github.com/huggingface/lerobot) | 외부 학습 프레임워크·공개 |
| 카페 시나리오 영상 | [XLeRobot 89초 MP4](https://drive.google.com/file/d/1WkwRq0QLvZG1RTKJBfCMkkJisjQOA_9_/view) | 시간 기반 애니메이션·링크 공유 |
| 실물 시연 영상 | [YouTube 4분 34초](https://youtu.be/aKuPSh5MUjs) | 실물 장면은 1분 32초부터·공개 |
| 양팔 제어·시연 수집 | [제어](control/) · [학습](training/) | 장비별 설정 제외 |

[시뮬레이션 실행 안내](simulation/README.md)에 원본 패키지와 저장소 파일의 관계를 정리했습니다. 외부 저장소는 각 개발팀의 원본입니다. 현장에서 수정한 제어 프로그램 전체와 장비별 설정은 이 저장소의 배포 범위에서 제외했습니다.
