export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12
set -e
while kill -0 123689 2>/dev/null;do sleep 1;done
python -u train_probe39.py
python eval_probe39.py
python show_probe39.py "能不能帮我把这段话翻成英文？今天阳光很好。"
python show_probe39.py "写一个Python函数来计算两个整数的最大公约数。"
sha256sum cpu_probe39/probe.pt > cpu_probe39/check.sha256
