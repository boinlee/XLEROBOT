# XLEROBOT 양팔 제어와 시연 수집

[프로젝트](../README.md) · [학습](../training/) · [실물 시험 기록](../docs/04-validation-demo.md)

SO-101 양팔과 독립 베이스 보드를 사용하는 헤드 없는 3보드 구성입니다. 공개본은 양팔 작업을 위한 실험용 제어 루프를 포함합니다. 양팔 실행기는 베이스를 구동하지 않습니다.

| 작업 | 코드 |
|---|---|
| 포트 중복, 모터 ID, 기존 서비스와 포트 점유 확인 | [설정 검사](configuration.py) · [장치 잠금](device_guard.py) · [베이스 운동학](base_kinematics.py) |
| 리더 읽기와 상대 추종 | [리더 도구](leader_tool.py) · [관절 변환](leader_positions.py) · [원격조작](teleop_leaders.py) |
| 로봇 측 실행과 종료 | [팔 호스트](arm_teleop_host.py) · [변화율 제한](arm_teleop_common.py) · [토크 해제 확인](torque_shutdown.py) |
| 시연 학습 데이터 | [수집 GUI](recording_app.py) · [CLI](record_episodes.py) · [카메라·저장·자세 복귀](recording/) |
| ACT 실행 | [관측 기반 예측](infer_live_table.py) · [4개 작업 실행기](run_table_act.py) · [분리수거](table_sort_control.py) · [닦기 완료 판정](stain_completion.py) |

## 장비 없이 확인

Python 3.12와 LeRobot 0.6.0, PyTorch, OpenCV, NumPy, PyArrow, PyAV, Pillow 환경에서 저장소 루트 기준으로 실행합니다. GUI는 Tk, 영상 미리보기는 Rerun을 사용합니다.

```bash
export PYTHONPATH="$PWD/control:$PWD/training"
python -m unittest discover -s control
python -m unittest discover -s control/recording
python control/record_episodes.py --self-test
python control/run_table_act.py --help
```

자가 검사는 임시 데이터로 12축 상태·행동과 H.264 영상의 저장, 재개, 읽기를 확인합니다.

## 개인 장비 설정

- PC에서 `XLE_HOST`, `XLE_IDENTITY`, `XLE_REMOTE_PYTHON`, `XLE_REMOTE_ROOT`를 설정합니다. 각각 SSH 대상, 키 파일, 로봇의 Python 경로, 로봇의 프로젝트 절대 경로입니다. 사전에 호스트 키를 검증하세요. 원격 경로에는 `control/`과 로컬 전용 `hardware.json`이 있어야 합니다.
- 로봇에서 `hardware.json`의 `boards`에 left, right, base 각각의 port, baudrate, motors를 지정합니다. `head_present`는 false입니다. `base.existing_services`, `robot_id`, `calibration_dir`, 검토한 `calibration_sha256`, `cameras_verified_usb`도 필요합니다. 실제 장치와 보정 파일이 일치하지 않으면 실행을 중단합니다. 로봇 환경에서 Feetech 드라이버, fuser, systemctl, v4l2-ctl을 확인합니다.
- 리더는 `XLE_LEFT_PORT`, `XLE_RIGHT_PORT`에 서로 다른 영구 장치 경로를 사용합니다. `control/leader_layout.json`에 좌·우 관절별 ID 1~6을 각각 한 번씩 지정하고, 리더 보정 파일은 `control/leader_calibration/`에 따로 둡니다. 복귀 기능은 `XLE_REMOTE_CALIBRATION`에 실제 로봇 보정 파일의 절대 경로도 필요합니다.
- 분리수거는 작업 환경에서 만든 `control/table_jaw_projection.json`과 컵·접시 테두리 템플릿을 사용합니다. 닦기 모델은 학습 시 고정한 왼쪽 손목 회전과 집게 입력을 `XLE_WIPE_ROLL`, `XLE_WIPE_GRIP`으로 지정합니다. [관측 구성](cloth_observation.py)에서 확인할 수 있습니다.

## 모터 사용 전

`teleop_leaders.py`와 `run_table_act.py`는 기본적으로 모터 구동을 요청하지 않습니다. 먼저 리더와 팔로워의 축 방향, 관절 범위, 카메라, 모델 입력 순서를 확인하세요. 물리적 동작은 `--motion`과 확인 절차를 거칩니다. GUI에서 녹화·원격조작·복귀를 승인하면 양팔이 움직일 수 있습니다. 통신 단절이나 종료 시 토크가 꺼지면 팔이 떨어질 수 있으므로 받침과 비상정지 수단을 준비하세요. 공개본의 장비별 설정 변경은 실물에서 재검증하지 않았습니다.
