#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $1 == --help || $1 == -h ]]; then
    echo "Usage: bash scripts/insert_key_grasp/resume_insert.sh CHECKPOINT --output-dir NEW_DIR [options]"
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi

checkpoint="$(realpath -e -- "$1")"
shift
exec bash "$(dirname "$0")/run.sh" --insert --resume-checkpoint "$checkpoint" "$@"
