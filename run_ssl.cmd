@echo off
rem Runs a command in the Ultralytics 8.4.x environment (PPL-KD, UTv2), kept in its own .venv-ssl
rem so that it never modifies the paper environment in .venv. Example:
rem   run_ssl python -m src.experiment --dataset african-wildlife_zebra --method ppl-kd
setlocal
set "UV_PROJECT_ENVIRONMENT=%~dp0.venv-ssl"
uv run --project "%~dp0." --no-group paper --group ssl %*
