@echo off
rem deploy.cmd - copy this project from Windows to the Linux computer.
rem Windows is the master copy: edit here, then run   .\deploy.cmd   in this folder.
rem Files on Linux are overwritten with the Windows versions; files that exist
rem only on Linux (e.g. the Linux .venv) are left alone.
rem Packs, sends and unpacks in ONE ssh connection, so you log in only once.

setlocal
set TARGET=user@10.6.128.186
set REMOTE_DIR=~/unitree_project/g1_gesture_control
if not defined SSH set SSH=ssh

tar --exclude=.venv311 --exclude=.venv --exclude=__pycache__ --exclude=*.part --exclude=calibration.json ^
    -czf - -C "%~dp0." . ^
  | %SSH% %TARGET% "mkdir -p %REMOTE_DIR% && tar -xzf - -C %REMOTE_DIR% && echo Deployed to %TARGET%:%REMOTE_DIR%"

if errorlevel 1 (
    echo Deploy FAILED - is the Linux computer on and reachable?
    exit /b 1
)
