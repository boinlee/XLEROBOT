# 양팔 ACT 학습과 검증

[프로젝트](../README.md) · [수집·실물 제어](../control/) · [실험 기록](../docs/06-models.md)

상단 카메라, 좌우 팔 12축 상태, 물체별 특징을 입력으로 사용합니다. [학습 코드](train_labeled_act.py)의 `encode_objects`는 각 물체의 가시성, 정규화된 사각형 좌표 4개와 18×24 마스크 점유율을 결합합니다. 물체가 없으면 해당 구간은 0으로 채웁니다.

| 작업 인자 | 대상 | 물체 특징 차원 |
|---|---|---:|
| `cloth_picking` | 행주 집기 | 437 |
| `stain_wiping` | 행주와 얼룩 | 874 |
| `cloth_placing` | 행주 내려놓기 | 437 |
| `table_clearing` | 접시·컵·쓰레기 | 1,311 |

## 데이터 준비

[환경 준비](../control/README.md) 후 저장소 루트에서 실행합니다. 원본은 `data/<작업>_30fps/`의 LeRobot v3 데이터입니다. 수집 시 프레임 속도를 30fps로 지정하고 상단 영상 키와 관절 순서를 확인하세요. 라벨은 `data/<작업>_30fps_labels/`에 프레임별 `frames.jsonl`과 PNG 마스크를 둡니다. 각 객체의 마스크 경로·면적·경계 상자가 일치해야 합니다. [테이블 라벨 생성기](label_table_clearing.py)는 분리수거 작업 전용입니다.

```bash
export PYTHONPATH="$PWD/control:$PWD/training"
python -m unittest discover -s training
python training/label_table_clearing.py --help
python training/train_labeled_act.py prepare table_clearing
python training/train_labeled_act.py check table_clearing
```

## 학습과 오프라인 평가

준비된 데이터는 `data/act_prepared/<작업>/`에 저장됩니다. 기본 설정은 CUDA, 배치 8, 20,000스텝입니다. 같은 설정이면 완료된 체크포인트에서 재개합니다. 이전 체크포인트가 정리되므로 보존할 모델은 따로 복사합니다.

```bash
python training/train_labeled_act.py train table_clearing
python training/infer_recorded_act.py table_clearing --episode 0 --frame 0
```

[기록 데이터 추론](infer_recorded_act.py)과 [실물 실행기](../control/run_table_act.py)는 기본적으로 `training/outputs/act_labeled/<작업>/checkpoints/020000/pretrained_model`을 읽습니다. 다른 스텝이나 경로를 사용했다면 로더 경로를 맞춰야 합니다. 기록 프레임의 첫 행동 오차와 실물 작업 성공률은 따로 평가합니다.

## 분리수거 모델 비교

[변형 데이터 생성](table_act_variants.py) → [순차 학습](train_table_act_variants.sh) → [변형별 추론](infer_table_act_variant.py) 순서로 진행합니다. mask_only는 마스크, instance_slots는 물체별 슬롯, target_conditioned는 선택 대상을 입력에 반영합니다.

```bash
bash training/train_table_act_variants.sh --prepare-only
python training/table_act_variants.py check all
bash training/train_table_act_variants.sh --variant mask_only
python training/infer_table_act_variant.py mask_only "$CHECKPOINT"
```

원본 영상, 라벨, 카메라 보정, 모델, 공동작업자의 배포 패키지는 저장소에 포함하지 않습니다.
