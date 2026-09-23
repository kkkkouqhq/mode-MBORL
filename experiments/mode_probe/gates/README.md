# Gate 实验（第 0 步 / 第 1 步）

在 D4RL 验证结果之后、改动 rollout 机制之前，先过两道门。两者都**只读**已训练的
`bundle.pt`，不重训、不修改 `experiments/mode_probe/*.py`（子包不进入原代码的
`code_sha256` 指纹）。

## 门 1：惩罚扫描 `run_penalty_sweep.sh`

问题：加了不确定性惩罚之后，H 步模型评估能否至少不差于 H=0 的无模型对照？
过不了这道门，就先换 dynamics 配方，不进 mode 逻辑。

只评估 `mixture_action` 一个方法（验证实验里平均最好的基线）：`h0` 对照一次，
`h5_state<p>` 对每个惩罚系数一次，评估 seed 相同，逐 seed 配对。

```bash
pixi shell --manifest-path /path/to/mode-MBORL/pixi.toml      # 需要 D4RL 环境
cd /path/to/mode-MBORL-exp
export MBORL_DATA_ROOT=/path/to/nas/mborl-data PROBE_PYTHON=python

GPUS="2 3" MAX_PARALLEL_PER_GPU=3 bash experiments/mode_probe/gates/run_penalty_sweep.sh
# 默认: 6 任务 x seeds "0 1 2" x PENALTIES "0 0.3 1 3 10 30", HORIZON=5, 每臂 20 episodes
```

输出在 `$MBORL_DATA_ROOT/mode-probe-gates/penalty-sweep/`，结束时自动打印并保存
`summary.txt`；随时可以单独重看：

```bash
python -m experiments.mode_probe.gates.summarize_sweep \
    --sweep-root $MBORL_DATA_ROOT/mode-probe-gates/penalty-sweep --horizon 5
```

读法：`gate 1` 块里某个系数在多数任务上 `arm >= control` 即通过；系数量级参考
门 2 打印的 `uncertainty scale`（`state_penalty=1` 每步扣掉多少比例的平均奖励）。
惩罚作用在 `reward_unc` 上用 `PENALTY_KIND=reward`。

## 门 2：模式结构诊断 `diagnose.py`

问题：MDN 拟出的"模式"是真实、跨状态一致、决策相关的吗？

```bash
python -m experiments.mode_probe.gates.diagnose \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --output $MBORL_DATA_ROOT/mode-probe-gates/diagnose --device cuda
# 单个: --bundle .../seed_0/bundle.pt --data .../data.npz --output <dir>
```

每个 bundle 打印一段并写 `diagnose.json`；多 bundle 时末尾有按任务平均的表：

| 列 | 含义 | 看什么 |
|---|---|---|
| `eff.modes` | 每状态有效模式数 exp(H(α(s))) | 接近 1 = 大多数状态实际单峰 |
| `>=2act` | α≥0.01 的分量 ≥2 的状态比例 | 低 = 同一状态很少有两簇 |
| `BC(w)` / `BCmax` | 分量两两 Bhattacharyya 重叠（1=相同） | 高 = 分量互相重叠，"模式"是拟合伪影 |
| `lag1` vs `chance` | 责任 argmax 沿轨迹的持续率 vs 随机水平 | 不显著高于 chance = "提交到分量 u" 没有定义 |
| `run` | 平均连续同模式步数 | 与 H=5 比较 |
| `purity` / `NMI` | medium-expert 上，MDN 的轨迹级划分 vs 按回报 2-means 恢复的 medium/expert 标签 | purity 接近 majority baseline = MDN 没恢复出行为来源 |
| `unc/|r|` | 数据动作上的 state_unc 均值 / 平均奖励绝对值 | 门 1 惩罚系数的量纲参考 |

`label_recovery` 默认只对任务名含 `medium-expert` 的数据计算；其他数据用
`--label-by-return` 强制（只有回报分布明显双峰时才有意义）。

### 开环 k 步预测误差（模型偏差，不需要模拟器）

在**留出** episode 上，从真实状态出发、用数据里记录的动作序列在模型里连滚 k=1..5 步
（`--open-loop-horizon`，默认 5；`--open-loop-windows` 控制采样窗口数），和真实的
s_{t+k} 比较。误差是标准化状态空间里的范数，与 planner 的 `state_unc` 同一量纲。

| 列 | 含义 | 看什么 |
|---|---|---|
| `err@k` | 集成均值 rollout 的 k 步误差 | 随 k 的增长速度 = 复合误差 |
| `naive@k` | "状态不变"这个平凡预测的误差 | 模型至少要明显低于它 |
| `err/naive@k` | 上两者之比 | 接近 1 = 模型 k 步后已经没有信息 |
| `dis@k` | 各成员自由 rollout 后的分歧（std 范数） | 这就是惩罚项看到的量 |
| `err/dis@k` | 成员误差 / 成员分歧 | ≫1 = **自信地错**：误差是偏差，分歧惩罚测不到；≈1 = 校准 |
| `rMAE@1` | 单步奖励预测 MAE | 与 `|r|` 比 |

门 1 里惩罚系数不起作用时，先看 `err/dis@5`：如果远大于 1，说明 rollout 的损失来自
系统性模型偏差而不是分布外分歧，换惩罚系数没有用，要改模型（容量、成员数、
训练步数）或缩短 H；如果 `err/naive@5` 已接近 1，H=5 的 rollout 本身没有预测价值。
