@echo off
rem Build and run miniclaw inside Docker, then drop you into an interactive agent
rem session in *this* terminal. Orchestration flags enable optional services:
rem
rem   start.bat                                    interactive agent only
rem   start.bat -telegram                          + run the Telegram bot daemon
rem   start.bat -localCalendar                     + run a local CalDAV server, wired in
rem   start.bat -ollama --model llama3.1           + attach a local Ollama LLM, wired in
rem   start.bat -giveAccess "C:\path\to\dir"       mount that host folder at /workspace (rw)
rem   start.bat -ollama -localCalendar -giveAccess ".\data" --model llama3.1
rem
rem Any non-flag arguments (e.g. --provider/--model/--task/--yes) are forwarded to
rem main.py. API keys are read from a .env file in the project root, if present.
rem (Copy .env.example to .env to get started.)
rem
rem The -telegram / -localCalendar / -ollama services keep running in the background
rem after you exit the agent. Stop them with:
rem   docker compose -f agent-env\compose.yaml down

setlocal enabledelayedexpansion
set "INVOKE_DIR=%CD%"
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo error: docker is not installed or not on PATH 1>&2
  exit /b 1
)

set "ENV_ARG="
if exist .env set "ENV_ARG=--env-file .env"
set "COMPOSE=docker compose %ENV_ARG% -f agent-env\compose.yaml"

rem --- Parse orchestration flags; collect everything else for main.py ---------
set "WITH_TELEGRAM=0"
set "WITH_CALENDAR=0"
set "WITH_OLLAMA=0"
set "GIVE_ACCESS_RAW="
set "PASS="

:parse
if "%~1"=="" goto endparse
if /i "%~1"=="-telegram" (
  set "WITH_TELEGRAM=1"
  shift
  goto parse
)
if /i "%~1"=="-localCalendar" (
  set "WITH_CALENDAR=1"
  shift
  goto parse
)
if /i "%~1"=="-ollama" (
  set "WITH_OLLAMA=1"
  shift
  goto parse
)
if /i "%~1"=="-giveAccess" (
  if "%~2"=="" (
    echo error: -giveAccess requires a directory path 1>&2
    exit /b 1
  )
  set "GIVE_ACCESS_RAW=%~2"
  shift
  shift
  goto parse
)
set "PASS=!PASS! %1"
shift
goto parse
:endparse

rem --- -localCalendar: build + start the bundled CalDAV server and wire it in -
if "%WITH_CALENDAR%"=="1" (
  %COMPOSE% --profile caldav build radicale || exit /b
  %COMPOSE% --profile caldav up -d radicale || exit /b
  set "MINICLAW_CALENDAR_PROVIDER=caldav"
  set "MINICLAW_CALENDAR_URL=http://radicale:5232/"
  set "MINICLAW_CALENDAR_USERNAME=miniclaw"
  set "MINICLAW_CALENDAR_ID=personal"
  if not defined CALENDAR_SECRET set "CALENDAR_SECRET=miniclaw"
  echo [start] enabled: local CalDAV calendar ^(radicale:5232^)
)

rem --- -ollama: wire the agent to a local Ollama LLM (subroutine: goto-safe) --
if "%WITH_OLLAMA%"=="1" call :setup_ollama

rem --- -telegram: build + start the bot daemon -------------------------------
if "%WITH_TELEGRAM%"=="1" (
  if not defined TELEGRAM_BOT_TOKEN if not exist miniclaw.toml echo warning: -telegram set but TELEGRAM_BOT_TOKEN unset and no miniclaw.toml; the bot may exit. 1>&2
  %COMPOSE% --profile telegram build telegram-bot || exit /b
  %COMPOSE% --profile telegram up -d telegram-bot || exit /b
  echo [start] enabled: Telegram bot ^(background^)
)

rem --- -giveAccess: mount a host folder read-write at /workspace -------------
set "RUN_ARGS="
if defined GIVE_ACCESS_RAW (
  pushd "%INVOKE_DIR%" >nul 2>nul
  for %%I in ("%GIVE_ACCESS_RAW%") do set "GIVE_ACCESS_ABS=%%~fI"
  popd >nul 2>nul
  if not exist "!GIVE_ACCESS_ABS!\" (
    echo error: -giveAccess path is not a directory: %GIVE_ACCESS_RAW% 1>&2
    exit /b 1
  )
  set "RUN_ARGS=--volume "!GIVE_ACCESS_ABS!:/workspace""
  set "MINICLAW_WORKSPACE=/workspace"
  echo [start] enabled: host folder !GIVE_ACCESS_ABS! -^> /workspace ^(read-write^)
)

rem --- Build the agent image and hand the terminal to it ---------------------
%COMPOSE% build agent || exit /b
%COMPOSE% run --rm %RUN_ARGS% agent%PASS%
exit /b %ERRORLEVEL%

rem ===========================================================================
rem -ollama setup. Prefer a native Ollama already serving on the host (reuse its
rem models, no image pull); otherwise bring up the bundled compose ollama service
rem and pull the model. A subroutine so goto/labels are safe (not inside a block).
rem ===========================================================================
:setup_ollama
rem Peek !PASS! for the model to pull and whether the user already passed
rem --provider / --base-url (CLI must win; main.py precedence is CLI ^> env).
if defined MINICLAW_MODEL ( set "OLLAMA_MODEL=!MINICLAW_MODEL!" ) else ( set "OLLAMA_MODEL=" )
set "USER_SET_PROVIDER=0"
set "USER_SET_BASE_URL=0"
set "PREV="
for %%A in (!PASS!) do (
  if /i "!PREV!"=="--model" set "OLLAMA_MODEL=%%~A"
  if /i "%%~A"=="--provider" set "USER_SET_PROVIDER=1"
  if /i "%%~A"=="--base-url" set "USER_SET_BASE_URL=1"
  set "PREV=%%~A"
)

set "OLLAMA_URL=http://ollama:11434"
curl -fsS -m 2 http://localhost:11434/api/version >nul 2>nul
if not errorlevel 1 goto setup_ollama_native

rem --- No native server: bring up the bundled compose ollama service + pull ---
%COMPOSE% --profile ollama up -d ollama
echo [start] waiting for ollama server to accept connections...
set "OLLAMA_OK=0"
for /l %%N in (1,1,30) do (
  if "!OLLAMA_OK!"=="0" (
    %COMPOSE% --profile ollama exec -T ollama ollama list >nul 2>nul && set "OLLAMA_OK=1"
    if "!OLLAMA_OK!"=="0" timeout /t 2 /nobreak >nul
  )
)
if defined OLLAMA_MODEL (
  echo [start] pulling ollama model: !OLLAMA_MODEL!
  %COMPOSE% --profile ollama exec -T ollama ollama pull "!OLLAMA_MODEL!" || echo warning: failed to pull '!OLLAMA_MODEL!' ^(bad tag or offline?^); continuing. 1>&2
) else (
  echo warning: -ollama: no model selected; pass --model ^<tag^> or set MINICLAW_MODEL. 1>&2
)
echo [start] enabled: local Ollama LLM ^(ollama:11434^)
goto setup_ollama_wire

:setup_ollama_native
set "OLLAMA_URL=http://host.docker.internal:11434"
echo [start] detected a native Ollama on the host; using !OLLAMA_URL!
echo [start] enabled: native Ollama LLM ^(host.docker.internal:11434^)
goto setup_ollama_wire

:setup_ollama_wire
rem CLI --provider / --base-url always win; only set the env defaults the user omitted.
if "!USER_SET_PROVIDER!"=="0" set "MINICLAW_PROVIDER=ollama"
if "!USER_SET_BASE_URL!"=="0" set "MINICLAW_BASE_URL=!OLLAMA_URL!"
exit /b 0
