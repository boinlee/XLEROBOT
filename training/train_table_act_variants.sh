#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${PYTHON:-python}"
datasets="${TABLE_VARIANT_DATASETS:-data/act_sort_variants}"
runs="${TABLE_VARIANT_RUNS:-$project/outputs/act_labeled/table_sort_variants}"
variant=all
prepare_only=0
train_args=()
while (($#)); do
  case "$1" in
    --prepare-only) prepare_only=1; shift ;;
    --variant|--steps|--batch-size|--num-workers|--device)
      (($#>=2)) || { echo "Missing value for $1" >&2; exit 2; }
      if [[ "$1" == --variant ]]; then variant="$2"; else train_args+=("$1" "$2"); fi
      shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--prepare-only] [--variant all|mask_only|instance_slots|target_conditioned] [--steps N] [--batch-size N] [--num-workers N] [--device DEVICE]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$variant" in
  all) variants=(mask_only instance_slots target_conditioned) ;;
  mask_only|instance_slots|target_conditioned) variants=("$variant") ;;
  *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac

mkdir -p "$runs"
exec 9>"$runs/.train.lock"
flock -n 9 || { echo "Already preparing or training in $runs" >&2; exit 1; }
for name in "${variants[@]}"; do
  "$python" "$project/table_act_variants.py" prepare "$name" --dest "$datasets"
done
if ((prepare_only)); then exit 0; fi

for name in "${variants[@]}"; do
  mkdir -p "$runs/$name"
  "$python" "$project/train_labeled_act.py" train table_clearing \
    --prepared-dir "$datasets/$name" --output-dir "$runs/$name/model" \
    "${train_args[@]}" 2>&1 | tee -a "$runs/$name/train.log"
done
