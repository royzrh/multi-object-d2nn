@echo off
rem Pilot at full-run physics (oversample 2, 6000^2 grid): 10,000 training samples, 3 epochs, about 40 min.
cd /d "%~dp0"
if not defined PY set PY=D:\roy\2\D2NN_Complex_8mm_N1000\.venv\Scripts\python.exe
if not defined GPU set GPU=1
rem Only the chosen card is visible to the program (it is cuda:0 inside), so no other GPU is touched.
set "CUDA_VISIBLE_DEVICES=%GPU%"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo Using GPU %GPU%. Close this window now if that GPU is busy (set GPU=... before running to change).
"%PY%" -u -B train.py --config configs\pilot.json --device cuda:0 --max-train 10000 --out results\pilot_os2_det1.5_abspcc
"%PY%" -u -B evaluate.py --run results\pilot_os2_det1.5_abspcc --device cuda:0 --max-n 1000 --tag best_target_1k
pause
