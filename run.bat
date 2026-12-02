@echo off
REM ==========================================================================================
REM  Archaeological boundary model - command launcher (Windows)
REM
REM  Usage:   run.bat <command> [work_dir] [extra]
REM  Run from the project folder:  cd "C:\Engineer\Archeology UAV"
REM
REM  work_dir defaults to work_cpu. Use a new name (e.g. work_cpu_v2) to keep an old run.
REM
REM    run.bat setup                          install Python packages (once)
REM    run.bat train      [work_dir]          FULL pipeline: labels, train, self-train, predict
REM    run.bat resume     [work_dir]          same, but reuse existing labels (skip prepare)
REM    run.bat continue   [work_dir]          after round 0 is trained: relabel, train round 1, predict
REM    run.bat status     [work_dir]          progress, time left, validation scores
REM    run.bat quicklook  [work_dir]          test newest checkpoint on 3 spots -> <work_dir>\quicklook
REM    run.bat predict    [work_dir] [tif]    map walls + fields (default: the Engaruka mosaic)
REM    run.bat prepare    [work_dir]          only build labels
REM    run.bat test                           unit test of the vectoriser
REM
REM  This launcher uses configs\cpu.yaml. configs\colab.yaml is the large GPU model: run it on
REM  Google Colab (notebooks\colab_train.ipynb), not on this laptop - it would take weeks on CPU.
REM  Run one training at a time: two runs share the CPU and both slow to a crawl.
REM  Long runs: keep the laptop plugged in and stop Windows from sleeping, or training stops.
REM  Everything is also logged to <work_dir>\log.txt.
REM ==========================================================================================
setlocal
cd /d "%~dp0"
set CONFIG=configs\cpu.yaml
set CMD=%1
set WORK=%2
if "%WORK%"=="" set WORK=work_cpu
set PY=python -W ignore -m boundary
set COMMON=--config %CONFIG% --set work_dir=%WORK%

if "%CMD%"=="" goto help
if /i "%CMD%"=="help" goto help
if /i "%CMD%"=="setup" goto setup
if /i "%CMD%"=="train" goto train
if /i "%CMD%"=="resume" goto resume
if /i "%CMD%"=="continue" goto continue
if /i "%CMD%"=="status" goto status
if /i "%CMD%"=="quicklook" goto quicklook
if /i "%CMD%"=="predict" goto predict
if /i "%CMD%"=="prepare" goto prepare
if /i "%CMD%"=="test" goto test
echo Unknown command "%CMD%".
goto help

:setup
python -m pip install -r requirements.txt
goto end

:train
echo Full training run into %WORK%  (CPU: about 3-4 hours). Check progress in another window with:
echo     run.bat status %WORK%
%PY% run %COMMON%
goto end

:resume
%PY% run %COMMON% --skip-prepare
goto end

:continue
if not exist "%WORK%\models\round0\best.pt" (
  echo No round-0 model in %WORK% - run "run.bat train %WORK%" first.
  goto end
)
%PY% relabel %COMMON% --round 0
if errorlevel 1 goto end
%PY% train %COMMON% --round 1
if errorlevel 1 goto end
%PY% predict %COMMON%
goto end

:status
%PY% status %COMMON%
goto end

:quicklook
%PY% quicklook %COMMON%
goto end

:predict
if "%3"=="" (
  %PY% predict %COMMON%
) else (
  %PY% predict %COMMON% --raster "%~3" --out "%WORK%\pred_%~n3"
)
goto end

:prepare
%PY% prepare %COMMON%
goto end

:test
python -W ignore tests\test_vectorize.py
goto end

:help
findstr /b /c:"REM  " "%~f0"
goto end

:end
endlocal
