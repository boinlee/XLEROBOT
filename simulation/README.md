# XLEROBOT 시뮬레이션 재생과 검증

[프로젝트 홈](../README.md) · [영상과 구간표](../LINKS.md) · [결과 자료](../results/README.md)

## 1. 저장소만으로 확인하기

프로젝트 최상위에서 Python 3.10 이상으로 실행합니다.

```bash
python3 simulation/check_motion.py
```

[동작 파일](source/room/anim.json)에서 `b`는 이동 베이스, `j`는 관절, `o`는 물체, `tip`은 집게 끝의 위치를 담습니다. 작업 번호 `ti`는 0부터 셉니다. 두 집게의 위치 정보, 8번째 작업 중 컵·접시·쓰레기의 위치 변화, 마지막 프레임에서 출발 평면 좌표로 돌아왔는지 검사합니다.

## 2. Isaac Sim에서 재생하기

이 단계는 원본 v4 장면 ZIP을 별도로 보유한 경우에만 실행할 수 있습니다. 위 동작 검사에는 외부 파일이 필요 없습니다. 아래 예시의 ZIP 경로와 Isaac Sim 설치 경로를 실제 위치로 바꿉니다. 원래 장면의 재생 환경은 Linux, NVIDIA GPU, Isaac Sim 6.0.0-rc.59입니다.

```bash
python3 simulation/prepare.py "/path/to/04-v4.zip"
export ISAAC_SIM_PATH="/path/to/isaacsim"
bash simulation/run.sh xlerobot --once
bash simulation/run.sh xlerobot --task 8 --camera worktop --once
```

[준비 스크립트](prepare.py)는 ZIP의 SHA-256을 확인하고 [필요 파일 목록](assets.json)에 있는 장면·텍스처·입력 데이터만 꺼냅니다. 내용이 다른 기존 파일은 덮어쓰지 않습니다. 실행하려는 로봇에 맞춰 원본 재생기의 선택 범위를 좁혔습니다. 앱에서 직접 열 때는 `simulation/room_scene.usda`를 엽니다.

## 3. 장면을 만든 방법

[배치와 치수](room/dimensions.json) 및 [장면 생성기](room/build_room.py)는 12월 배포본을 기준으로 정리했습니다. [공통 관절 계산](room/arm_ik.py)은 URDF 관절 범위와 축을 읽고 목표점 근처의 관절각을 계산합니다. 접시의 앞 가장자리 아래에 집게를 접근시키고 컵과 접시의 적재 위치를 분리했습니다.

장면을 다시 만들 때는 작업 사본을 사용하세요. 생성기는 기존 room_scene.usda가 있으면 중단하므로 그 파일을 먼저 다른 이름으로 보관합니다. 준비가 끝난 사본에서 `bash simulation/run_python.sh room/build_room.py`를 실행합니다. Isaac Sim의 Python 환경에 NumPy와 SciPy가 필요합니다.

장면은 지정한 시간에 맞춰 물체와 로봇을 움직입니다. 실물 장비 연결, 접촉에 따른 파지 성공 판정, 실시간 정책 추론은 수행하지 않습니다. 모델과 텍스처는 원본 실행 자료에서 읽으며 각 자료의 이용 조건을 따릅니다.
