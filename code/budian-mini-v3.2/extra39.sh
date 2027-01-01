while kill -0 123807 2>/dev/null; do sleep 1;done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 python natural39.py
