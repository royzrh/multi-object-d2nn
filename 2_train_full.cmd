@echo off
rem Full run (paper settings on the 8 um platform): 40,000 samples x 10 epochs, then all test sets.
rem Re-running resumes from results\<name>\state\last.pt.
cd /d "%~dp0"
if not defined PY set PY=D:\roy\2\D2NN_Complex_8mm_N1000\.venv\Scripts\python.exe
if not defined GPU set GPU=1
rem Only the chosen card is visible to the program (it is cuda:0 inside), so no other GPU is touched.
set "CUDA_VISIBLE_DEVICES=%GPU%"
if not defined CFG set CFG=full
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo Config configs\%CFG%.json on GPU %GPU%.
"%PY%" -u -B train.py --config configs\%CFG%.json --device cuda:0 --out results\%CFG%
"%PY%" -u -B evaluate.py --run results\%CFG% --device cuda:0
pause
