@echo off
rem Build training / validation / test sets in data\prepared.
rem MNIST and Fashion-MNIST raw files are COPIED (read-only) from the old package; the old folder is not modified.
rem EMNIST: NIST gzip.zip (562 MB, md5 checked) goes to data\raw\EMNIST; only the letters files are extracted.
cd /d "%~dp0"
if not defined PY set PY=D:\roy\2\D2NN_Complex_8mm_N1000\.venv\Scripts\python.exe
set OLD_DATA=D:\roy\2\D2NN_Complex_8mm_N1000\data
if not exist data\raw\MNIST\raw mkdir data\raw\MNIST\raw
if not exist data\raw\FashionMNIST\raw mkdir data\raw\FashionMNIST\raw
copy /y "%OLD_DATA%\MNIST\raw\*-ubyte" data\raw\MNIST\raw\ >nul
copy /y "%OLD_DATA%\FashionMNIST\raw\*-ubyte" data\raw\FashionMNIST\raw\ >nul
"%PY%" -u -B prepare_data.py --raw-root data\raw --out data\prepared --download-emnist
pause
