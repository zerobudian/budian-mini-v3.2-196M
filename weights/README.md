# 模型权重

从仓库 Releases 下载 pretrain-bf16.pt 和 sft-best-bf16.pt 到此目录。前者用于重新微调，后者是 50K 数据训练两轮后的最佳检查点。浏览器版 sft-int8.bdm 放入 web 目录。

[训练记录与校验值](../docs/README.md)

两个 PyTorch state_dict 由原始 FP32 检查点转换为 BF16。推理程序加载时请保留相应精度。

sft-int8.bdm 由原始 SFT FP32 参数逐行量化，保留 FP32 缩放、探针和小型非量化参数。运行 tools/release_weights.py 可从原始归档生成两个 BF16 文件并复制已经验证过的 INT8 网页模型。
