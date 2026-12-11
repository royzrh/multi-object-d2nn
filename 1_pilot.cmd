@echo off
rem Quick pilot: oversample 1 (3000^2 grid), 10,000 training samples, 3 epochs. For tuning loss weights.
cd /d "%~dp0"
if not defined PY set PY=D:\roy\2\D2NN_Complex_8mm_N1000\.venv\Scripts\python.exe
if not defined GPU set GPU=1
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo Using GPU %GPU%. Close this window now if that GPU is busy (set GPU=... before running to change).
"%PY%" -u -B train.py --config configs\pilot.json --device cuda:%GPU% --max-train 10000 --out results\pilot_os1_paperloss
"%PY%" -u -B evaluate.py --run results\pilot_os1_paperloss --device cuda:%GPU% --max-n 1000 --tag best_target_1k
pause
