#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
lib=$(python -c 'import torch,pathlib;print(pathlib.Path(torch.__file__).resolve().parent.parent/"nvidia/cublas/lib")')
g++ -shared -fPIC -O3 -I/usr/local/cuda/include lt.cpp -o lt.next.so -L"$lib" -l:libcublasLt.so.12
mv lt.next.so lt.so
python verifylt.py
