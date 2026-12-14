# 本地验证记录

这些结果用于验证实现和实验协议。训练步数、数据量和 seed 数刻意很小，**不能作为方法优越性或 D4RL 性能的证据**。

## 已完成

- 17 项测试通过：数据边界、动作缩放、候选与预算匹配、标准误计算、终止处理、解析价值恒等式、密度归一化、训练/保存/加载、配对统计，以及原始 HDF5 和旧 Gym 接口。
- 4 套独立训练流程（两种行为配置各 2 个 pipeline seed），共 220 条闭环导航评估 episode。
- 280 条 oracle 排序诊断记录；这是相同有限候选集、相同参考策略和终端价值下的比较，不是真实最优 Q 值。
- 检查了每条评估记录的候选预算、模型调用数、代码指纹和非负 regret。
- 脚本语法和 Git 空白检查通过。

真实 MuJoCo/D4RL 训练尚未运行。D4RL 导入及环境适配测试不等同于完整基准验证。

运行环境为 macOS arm64、Python 3.11.9、PyTorch 2.14.0、NumPy 2.4.6，设备为 CPU。实际配置、数据/代码指纹和配对比较见 [smoke-results.json](smoke-results.json)。原始模型与逐 episode 日志保存在本地 `runs/`，不随 Git 提交；下面的命令可以重新生成。

## 复现命令

在仓库根目录、安装实验依赖后运行：

```bash
python -m pytest -q experiments/mode_probe/tests
bash -n experiments/mode_probe/run_d4rl.sh
git diff --check

python -m experiments.mode_probe toy \
  --output runs/validated-analytic --data-episodes 40 --seeds 0 1 \
  --hidden 32 --members 3 --batch-size 64 \
  --behavior-steps 80 --dynamics-steps 120 --critic-steps 120 \
  --horizons 1 5 --candidates 8 --particles 2 \
  --eval-episodes 3 --no-tail --diagnostic-states 4 --reference-particles 32

python -m experiments.mode_probe toy \
  --output runs/validated-learned --behavior learned --data-episodes 40 \
  --seeds 0 1 --hidden 32 --members 3 --batch-size 64 \
  --behavior-steps 120 --dynamics-steps 120 --critic-steps 120 \
  --horizons 0 1 3 --candidates 8 --particles 2 --eval-episodes 2 \
  --diagnostic-states 3 --reference-particles 16
```

第二组的 H=0 只运行一次 critic 对照；不重复标成 oracle/learned dynamics，也不对其报告恒等的 oracle 排序诊断。

## 如何解释

小规模运行没有出现“mode-aware 总是更好”。不同 horizon 和模型配置下，模式平均可能改善，也可能明显变差。当前设置存在严重欠训练和少 seed 限制；这些观察只说明对照能暴露失败情形。正式结论需要按[实验说明](../README.md)运行充分训练、多 seed、预算敏感性和真实 D4RL 实验。
