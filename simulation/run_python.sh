#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ISAAC_SIM_PATH:-}" ]]; then
  ISAAC_RUNNER="$ISAAC_SIM_PATH/python.sh"
else
  ISAAC_RUNNER="$HOME/isaacsim/python.sh"
fi
if [[ ! -f "$ISAAC_RUNNER" ]]; then
  echo 'Isaac Sim python.sh를 찾을 수 없습니다. ISAAC_SIM_PATH를 설치 폴더로 지정하세요.' >&2
  exit 2
fi
ENTRY="${1:?Python 실행 파일을 지정하세요}"; shift
exec "$ISAAC_RUNNER" "$HERE/$ENTRY" "$@"
