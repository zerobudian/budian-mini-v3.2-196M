# 隐式推理探针

在评估模式下，latent_probe.py 临时注册两个 PyTorch forward hook。第 22 层每次执行结束时，探针保存指定 token 的 768 维状态。路由器输出时，探针保存同一位置的停止 logit。退出上下文时移除两个 hook。训练进程不加载这份脚本。

每轮停止概率为 p，进入当前轮的剩余权重为 r，本轮权重为 r × p。下一轮剩余 r × (1 − p)。最后一轮取走全部剩余权重。首轮权重很高时，后续状态仍可能影响预测，需要对比去除计算惩罚后的交叉熵。

```python
from latent_probe import LatentProbe
net.eval()
with torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
    with LatentProbe(net, positions=(-1,)) as recorder:
        loss = net(ids, labels, loops=3)
    states, weights = recorder.read()
```

states 维度为轮数、批次、采样位置数、768。weights 的末维为 1。记录器按单次前向设计。可在服务器运行 routecheck.py 抽样，或运行 loop_eval.py 比较相同验证窗口下 1 至 3 轮预测损失。

现阶段只记录状态与权重。中文语义读出器、J 空间分析与按难度提前终止仍待验证。未来读出器应使用已标注中间变量，在独立样本上与仅看输入、随机层和打乱标签等对照比较，并通过干预测试判断读出信息是否影响预测。
