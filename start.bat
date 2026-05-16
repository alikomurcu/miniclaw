@echo off
rem Build and run miniclaw inside Docker; forwards args to main.py.
rem Examples:
rem   start.bat
rem   start.bat --provider anthropic --model claude-opus-4-7
rem   start.bat --task "summarize notes.txt" --yes
rem API keys are read from a .env file in the project root, if present.

setlocal
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo error: docker is not installed or not on PATH 1>&2
  exit /b 1
)

set "ENV_ARG="
if exist .env set "ENV_ARG=--env-file .env"

docker compose %ENV_ARG% -f agent-env\compose.yaml build agent || exit /b
docker compose %ENV_ARG% -f agent-env\compose.yaml run --rm agent %*
