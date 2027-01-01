# 模型权重

从仓库 Releases 下载 pretrain-bf16.pt 和 sft-best-bf16.pt 到此目录。前者用于重新微调，后者是 50K 数据训练两轮后的最佳检查点。浏览器版 sft-int4.bdm 放入 web 目录。

[训练记录与校验值](../docs/README.md)

两个 PyTorch state_dict 由原始 FP32 检查点转换为 BF16。推理程序加载时请保留相应精度。

sft-int4.bdm 从原始 SFT FP32 权重直接进行逐行对称量化，使用低半字节优先的有符号 INT4，缩放系数为 FP32。探针及小型非量化参数保留 FP32。网页保留压缩 INT4 矩阵，CPU SIMD 和 WebGPU 在点积中按需解码。激活使用更高精度。尚未评估量化后的质量变化。

如持有原始归档，在仓库根目录放好 weights/pretrain.pt、weights/sft-best.pt 与 web/mini.bdm 后执行 `python tools/release_weights.py` 可重新导出。脚本从原始网页文件读取探针。
