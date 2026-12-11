@echo off
rem Re-run tests: plain, 256-level (SLM) and 16-level (metasurface) phase quantisation, Table S3 case 4.
cd /d "%~dp0"
if not defined PY set PY=D:\roy\2\D2NN_Complex_8mm_N1000\.venv\Scripts\python.exe
if not defined GPU set GPU=1
if not defined CFG set CFG=full
"%PY%" -u -B evaluate.py --run results\%CFG% --device cuda:%GPU%
"%PY%" -u -B evaluate.py --run results\%CFG% --device cuda:%GPU% --quantize 256 --sets test_dynamic
"%PY%" -u -B evaluate.py --run results\%CFG% --device cuda:%GPU% --quantize 16 --sets test_dynamic
"%PY%" -u -B evaluate.py --run results\%CFG% --device cuda:%GPU% --perturb 1,1,1,0.4 --sets test_dynamic --tag tableS3_case4
pause
