#!/usr/bin/env sh
# Runs a command in the Ultralytics 8.4.x environment (PPL-KD, UTv2), kept in its own .venv-ssl
# so that it never modifies the paper environment in .venv. Example:
#   ./run_ssl.sh python -m src.experiment --dataset african-wildlife_zebra --method ppl-kd
here="$(cd "$(dirname "$0")" && pwd)"
UV_PROJECT_ENVIRONMENT="$here/.venv-ssl" exec uv run --project "$here" --no-group paper --group ssl "$@"
