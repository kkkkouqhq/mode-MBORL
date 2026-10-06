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

### (c) 闭环 rollout：动作由谁驱动（同一个模型，五种驱动方式）

开环误差只说明"喂记录动作时模型准不准"。planner 实际滚 rollout 时第 2 步起的动作来自
每步重采样的行为混合 π_b，这一块把**同一个冻结集成**从同一批留出状态出发滚
`--closed-loop-horizon`（默认 5）步，只换动作来源：

| 臂 | 动作来源 | 对应什么 |
|---|---|---|
| `data` | 数据本身（不滚模型） | 经验参照：这些窗口内真实终止率、真实 H 步回报 |
| `recorded` | 数据里记录的动作序列（teacher forcing） | 模型的**误终止率**：数据没摔而模型说摔 |
| `mixture` | 每步从 π_b(a\|s) 重采样 | 当前 planner 的续期方式 |
| `committed` | s_0 处按 α 抽一个分量 u*，之后每步只从 φ_{u*}(·\|s_t) 采样 | 粗糙的"提交式 rollout"（RQ1）；第 0 步与 `mixture` 同分布，差别只在不切换 |
| `committed_top` | 同上，但 u* = argmax α(s_0) | 提交到主导分量 |
| `mean_action` | tanh(Σ α_u μ_u)，确定性 | 去掉动作噪声的对照 |

每个粒子固定一个集成成员（与 planner 一致），模型判定终止后冻结、停止累积奖励。
窗口不足 H 步（episode 在窗口内结束）的做删失处理：`data` 与 `recorded` 在该处停下，
其余臂照常滚满 H 步（模型不知道数据在哪结束）。同一 seed、同一批起点、同一成员分配。

```bash
# 与门 2 同一条命令，默认已包含；只想跑 (c) 时把开环关掉（tee 的目录要先建）：
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/diagnose-cl
python -m experiments.mode_probe.gates.diagnose \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --output $MBORL_DATA_ROOT/mode-probe-gates/diagnose-cl --device cuda \
    --open-loop-horizon 0 --closed-loop-windows 4096 --closed-loop-repeats 4
```

每个 bundle 打一张表，多 bundle 时末尾有两张按任务平均的表：

| 列 | 含义 | 看什么 |
|---|---|---|
| `term@k` | 到第 k 步为止累计终止比例 | `data` 是真值；`recorded − data` = 模型误终止；`mixture − recorded` = 驱动方式造成的额外终止 |
| `dis@1` / `dis@5` | 实际到达状态上的集成分歧（planner 惩罚看到的量） | 各臂是否拉开：拉不开就说明分歧惩罚在闭环下也区分不了驱动方式 |
| `switch` | 相邻两步所取动作的责任 argmax 变化率 | 直接测"每步换策略快照"：`mixture` 应最高，`committed*` 应接近 0 |
| `return` | H 步累积奖励（死亡即停） | 与 `data` 比：哪一臂的回报被终止截掉 |

判读（针对 hopper-mr 上 H=5 输 50 分的假设）：
- `recorded ≈ data` 且 `mixture ≫ recorded`，`committed` 明显低于 `mixture` → 损失来自
  逐步重采样的不连贯步态，RQ1 的提交式 rollout 有直接依据，下一步改 planner 的续期策略。
- `recorded ≫ data` → 模型在终止边界附近有误差（开环范数看不到），先修模型/终止函数。
- 三个模型臂终止率都 ≈ `data` → 终止不是原因，去查 `--no-tail` 末端 critic 外推。
- 同时看 hopper-me 作对照：每状态近单峰，五臂应几乎重合。

### (d) 候选评分分解：H 步排序到底由什么决定

(c) 说明 rollout 的平均行为正常，于是问题只能在**候选之间的评分排序**。这一块在留出状态上
取 planner 自己的 K 个 mixture 候选（`planner.proposals`），对每个候选算：

- `Q`：H=0 分数，critic 直接在 (s, a) 上取值；
- `H-step full`：`planner.score_candidates` 的 H 步模型分数（与评估时同一函数），P 取大；
- `rew` / `tail`：同一 seed 下 critic 关掉再算一次，rollout 完全相同，所以
  `tail = full − rew` **精确**等于 γ^H·V̂(ŝ_H) 这一项；
- `rep`：换一个 seed 重算 `full`，衡量蒙特卡洛噪声。

```bash
# 只跑 (d)，30 个 bundle 一张卡几分钟；B=256 状态 x K=20 候选 x P=64 粒子
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/diagnose-score
python -m experiments.mode_probe.gates.diagnose \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --output $MBORL_DATA_ROOT/mode-probe-gates/diagnose-score --device cuda \
    --open-loop-horizon 0 --closed-loop-horizon 0 \
    --score-states 256 --score-candidates 20 --score-particles 64 --score-horizons 1 3 5 \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/diagnose-score/summary.txt
```

每个 bundle 一张按 H 的表，末尾 `=== candidate score decomposition ===` 按任务平均：

| 列 | 含义 | 看什么 |
|---|---|---|
| `rho(Q,H)` | 每个状态上 K 个候选的 Q 排序与 H 步分数排序的 Spearman，取均值 | 接近 0 = 两个评估器对"哪个动作好"意见无关；H=0 是 hopper-mr 上更好的策略，所以这里的不相关意味着 H 步排序是错的 |
| `rho(Q,rew)` / `rho(Q,tail)` | Q 分别与奖励部分、末端部分的排序相关 | 哪一部分在和 Q 唱反调 |
| `tailVar%` | H 步分数在候选间的方差中，末端项方差所占比例 | 接近 100% = 排序由 critic 在模型状态上的取值决定，5 步奖励没有区分力 |
| `sd_Q` / `sd_rew` / `sd_tail` | 三者在候选间的标准差（奖励单位） | 量纲对照：末端项的候选间波动是否远大于 Q 自身的候选间波动 |
| `Qrank` / `Qregret` | H 步 argmax 选中的候选在 Q 下的归一化名次 / 归一化遗憾（0 = Q 的最爱，0.5 = 随机挑） | 接近或大于 0.5 = H 步 argmax 在 Q 看来和乱选一样甚至更差 |
| `rho(rep)` / `argmax=` | 两次独立重算之间的排序相关 / argmax 一致率 | **高** = 排序是稳定的、系统性的（偏差，加粒子没用）；**低** = 排序被噪声主导（方差，加粒子有用） |

判读：
- hopper-mr 上 `rho(Q,H)≈0`、`tailVar%` 高、`Qrank≈0.5`、而 `rho(rep)` 高 → H 步排序是 critic 在
  模型状态上取值造成的系统性伪影，与 mode 无关；修法在末端价值（IQL expectile V、保守末端值、
  或缩短 H 并把末端放回数据状态），不在 rollout 机制。
- `rho(rep)` 低、随 P 升高 → 是方差（walker-mr 已经在粒子扫描里看到过）。
- hc-me / hopper-me 上 `rho(Q,H)` 同样低但 H=5 分数更高：那里 H=0 的 critic 本身崩溃，H 步分数的
  "不同意"是对的；对照 `Qregret` 没有绝对意义，只能和任务自身的 H=0 分数一起读。

### (e) 评分降噪扫描 `denoise.py`

(d) 说明 H 步候选分数在 P=4 下几乎是噪声。这一块在 (d) 同一类留出状态上，用**不改原文件**的评分
变体重新给 planner 自己的 mixture 候选打分，逐个去掉噪声源，看每种配方在 P∈{4,16,64} 下排序能
稳到什么程度。`baseline` 配方与 `planner.score_candidates` 逐位一致（toy 上已验证）。

| 旋钮 | 取值 | 去掉的噪声 |
|---|---|---|
| `transition` | `sample`（默认）/ `member_mean` / `ensemble_mean` | 转移的 aleatoric 采样 / 再去掉成员选择 |
| `crn` | 候选间公共随机数：每个候选的第 p 个粒子共用成员和噪声 | 候选间的排序噪声（均值不变） |
| `tail` | `sample`（默认 4 个 a'）/ `mean_action` / `component_mean` = Σ α_u Q(ŝ, tanh μ_u) | 末端动作采样噪声 |

预设配方：`baseline`、`tail32`、`crn`、`member_mean`、`ensemble_mean`、`tail_component_mean`、
`crn+member_mean+t32`、`ens_mean+comp_tail`、`ens_mean+comp_tail+crn`（最后一个只剩续期动作采样一个随机源）。

```bash
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/denoise
CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.denoise \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --tasks hopper-medium-replay-v2 walker2d-medium-replay-v2 halfcheetah-medium-replay-v2 \
    --output $MBORL_DATA_ROOT/mode-probe-gates/denoise --device cuda \
    --states 128 --candidates 20 --particles 4 16 64 --horizons 5 \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/denoise/summary.txt
```

| 列 | 含义 | 看什么 |
|---|---|---|
| `rho(rep)` / `argmax=` | 两次独立重算的排序相关 / argmax 一致率 | 目标 ≳0.9：哪种配方在 **P=4** 就做到 |
| `rho(Q,H)` | 与 H=0 critic 排序的相关 | 去噪后应上升；上不去就是系统性偏差 |
| `align` | rho(Q,H)/√rho(rep)，系统部分与 Q 的一致性 | 各配方应收敛到同一个数——那就是 H 步评分**无法靠降噪消除**的偏差 |
| `Qrank` / `Qregret` | H 步 argmax 在 Q 下的名次 / 遗憾 | 去噪后该下降 |
| `sd_H` | 分数的候选间 sd | 去噪后变小是正常的（噪声贡献被去掉） |

判读：walker-mr 上预期 `crn`/`ensemble_mean` 就能把 P=4 的 rho(rep) 拉上去；hopper-mr 上即使
`ens_mean+comp_tail+crn` 把 rho(rep) 推到 0.9+，`align` 仍停在 ≈0.66，说明剩余差距是偏差，
需要 (f) 真实环境排序审计来判断 Q 和模型谁对。**无论哪种结果，在 P=4 把 rho(rep) 推到 ≳0.9 的
那个配方，是重跑验证实验前必须换上的评分器。**

### BC 对照 `bc_control.py`（需要 MuJoCo）

所有 H≥1 臂的候选都来自学到的 MDN；如果分数完全没信息，planner 就等于直接从 MDN 采样。
`PlanConfig` 不允许 `candidates < modes`，单候选跑不进 `evaluate`，所以这里直接采样 MDN，
用与 `evaluate` 相同的 episode reset seed（`evaluation_seed + ep`），与 planner 各臂逐 episode 配对。

三个策略：`sample`（a ~ π_b）、`mean`（tanh Σ α μ）、`top_component`（tanh μ_{argmax α}）。

```bash
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/bc-control
CUDA_VISIBLE_DEVICES=3 python -m experiments.mode_probe.gates.bc_control \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --output $MBORL_DATA_ROOT/mode-probe-gates/bc-control --device cuda --eval-episodes 20 \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/bc-control/summary.txt
```

输出 `<task>/seed_k/episodes.jsonl`（与 evaluate 同格式，`method=bc_<policy>`，`horizon=-1`）和
`summary.json`；多 bundle 末尾按任务打印三种策略的均值。读法：`bc_sample` 是"评分无信息"的下界，
所有 H≥1 分数减去它才是"模型评估带来的净增益"；`bc_mean` / `bc_top_component` 显示确定性化本身
值多少分（replay 数据上通常明显高于 `bc_sample`）。

### (g) 去噪评分器进真实环境 `evaluate_denoised.py`（需要 MuJoCo）

(e) 只说明排序能稳到什么程度，不说明稳了之后策略好不好。这个 wrapper 在导入时把
`planner.score_candidates` 换成 `denoise.py` 里的配方（monkeypatch，不改原文件），然后跑原来的
`evaluate_bundle`：同一批 evaluation seed、同一批候选、同一个 H=0 对照，episode 级配对。cohort id
附加了配方和 P，不会与原评分器的结果混淆。H=0 仍走原始 critic 路径（与 `mode-probe-runs` 里的
H=0 逐位一致，可作自检）。

```bash
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/denoised-eval
CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.evaluate_denoised \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --tasks hopper-medium-replay-v2 walker2d-medium-replay-v2 halfcheetah-medium-replay-v2 \
    --seeds 0 1 2 --recipes crn ens_mean+comp_tail+crn --particles 4 16 --horizons 1 5 \
    --output $MBORL_DATA_ROOT/mode-probe-gates/denoised-eval --device cuda \
    --bc-root $MBORL_DATA_ROOT/mode-probe-gates/bc-control \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/denoised-eval/summary.txt

# 只重新汇总（跑完或中途）：
python -m experiments.mode_probe.gates.evaluate_denoised \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs --output $MBORL_DATA_ROOT/mode-probe-gates/denoised-eval \
    --bc-root $MBORL_DATA_ROOT/mode-probe-gates/bc-control --summarize-only
```

输出目录 `<recipe>_p<P>/<task>/seed_k/episodes.jsonl`，可续跑（已有的跳过），崩溃的目录改名 `.failed`。
末尾表每行一个 (配方, P, 任务, H)：

| 列 | 含义 |
|---|---|
| `score` | 去噪评分器的归一化分数（seed 均值的均值） |
| `orig H=0` / `diff` / `CI` | 原评估里同 seed 的 H=0 对照、逐 seed 配对差及其 bootstrap CI |
| `orig same-H` | 原评分器（baseline 配方、P=4）在同一 H 的分数——去噪带来的净变化 = `score − orig same-H` |
| `bc_sample` | `bc_control` 的 MDN 采样基线——`score − bc_sample` 是模型评估的净增益 |

预测（见 checkpoint 第 3 节）：walker-mr 的 `diff` 应从 −24 收到 ±5 以内；hopper-mr 应仍在 −45 左右；
hc-mr 小幅改善。hopper-mr 若不动，就进入 (f)。

结果（2026-10-06）：walker-mr 成立（−7.5 / −3.6）；hopper-mr 不动（−51）；hc-mr 不变，完全去噪配方反而掉到
7.6–9.2。一步**完全确定**的模型回传在 hopper-mr 上就有 −18 的偏差，于是进入 (f0)/(f)。

### (f0) critic Bellman 残差与一步模型误差 `bellman_residual.py`（不需要模拟器）

(g) 的 H=1 确定性配方 r̂(s,a) + γ Σ_u α_u Q(ŝ', tanh μ_u) 没有任何采样，却比 Q(s,a) 差 18 分。差距只能来自
(i) 奖励模型 r̂、(ii) 转移模型 ŝ'、(iii) critic 自己在**真实**转移上不满足 Bellman 方程。这一块在留出
转移 (s, a, r, s') 上分别量这三项，并全部换算成"候选间 Q 展幅 sd_Q"的倍数（排序意义上的尺度）：

```bash
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/bellman
CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.bellman_residual \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
    --tasks hopper-medium-replay-v2 walker2d-medium-replay-v2 halfcheetah-medium-replay-v2 \
    --output $MBORL_DATA_ROOT/mode-probe-gates/bellman --device cuda \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/bellman/summary.txt
# 默认每个 bundle 20000 条留出转移，末端 V 用 32 个 a' 采样（sample）和 Σ α Q(·, tanh μ)（component_mean）各算一遍
```

| 列 | 含义 | 看什么 |
|---|---|---|
| `Q` / `sd_Q` | 数据动作上的 Q 均值 / 同一状态 K=20 个候选的 Q 展幅均值 | sd_Q 是排序尺度：任何项的 sd 与它同量级就足以打乱排序 |
| `d_true` 均值 / `sd` / `/sdQ` | δ = Q(s,a) − [r + γ(1−d)V(s')]，**真实** s' | sd/sdQ ≳ 1 → critic 自己不自洽到无法区分候选，H≥1 偏差是 critic 问题 |
| `d_model` | 同上，但用 r̂、ŝ'（集成均值）、模型终止——正是 (g) 的 H=1 回传 | 与 d_true 比：多出来的部分是模型贡献 |
| `rMAE` / `/sdQ` | 单步奖励误差 | 与 sd_Q 比 |
| `tailshift` 均值 / `sd` / `g*sd/sdQ` | V(ŝ') − V(s')：一步转移误差透过 critic 看到的末端值位移 | γ·sd/sdQ ≳ 1 → 一步模型误差就能打乱排序，是模型问题 |
| `falseT` / `missT` | 模型判终止而数据没有 / 反之 | hopper 终止边界 |

这是**上界归因**：在同一状态对所有动作恒定的残差不影响排序，所以这里只能排除，不能定罪；
真正的排序效应由 (f) 测。

### (f) 真实环境候选排序审计 `real_env_audit.py`（需要 MuJoCo）

到 (g) 为止，所有比较都是"H 步模型分数 vs H=0 的 Q"，两者都不是真值。这一块把 planner 自己的 K 个
mixture 候选放进**真实模拟器**：从留出数据状态重建 MuJoCo 状态（obs = [qpos[1:], qvel]，未观测的 x
坐标置 0，不进奖励和终止），每个候选执行 a_k 后用**同一个冻结的 π_b**（学到的 MDN）续期 L 步，折扣
回报对 R 次重复取均值，就是 Q^{π_b}(s, a_k) 的蒙特卡洛真值——critic 和模型评分都在试图排序的那个量。

| 评分器 | 内容 | 回答什么 |
|---|---|---|
| `truth` | 真实 env，a_k 然后 π_b 滚 L 步（默认 300），折扣，R=4 次均值 | 参照；它自己的分半 ρ(rep) 一并打印 |
| `Q` | critic(s, a_k) | H=0 planner 用的排序 |
| `real_H+tail` | 真实 env 滚 H 步 + γ^H·V(s_H)（FQE 末端，默认 32 个 a' 采样） | **模型误差为零**时的 H 步评分：若它也输给 Q，罪魁是末端 critic，不是模型 |
| `real_H_reward` | 真实 env H 步折扣奖励，无末端 | `--no-tail` 的零模型误差版 |
| `real_H1` | r_1 + γ V_comp(s_1)，真 r、真 s' | 一步回传、零模型误差 |
| `swap_r` | 真 r_1 + γ V_comp(ŝ_1) | 只保留转移误差 |
| `swap_s` | r̂ + γ V_comp(真 s_1) | 只保留奖励误差 |
| `det_model_H1` | r̂ + γ V_comp(ŝ_1) | (g) 的 `ens_mean+comp_tail` 在 H=1 的分数（逐位同形式） |
| `model:<recipe>@P` | `denoise.py` 配方在 H 步的模型分数 | (g) 实际跑的评分器 |

```bash
mkdir -p $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit
# 每个 bundle 约 64 状态 x 20 候选 x 4 重复 x 300 步 = 150 万次 env.step，几分钟；三个任务 x 3 seeds 分两张卡
CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.real_env_audit \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks hopper-medium-replay-v2 halfcheetah-medium-replay-v2 \
    --seeds 0 1 2 --output $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit --device cuda \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit/summary_hopper_hc.txt
CUDA_VISIBLE_DEVICES=3 python -m experiments.mode_probe.gates.real_env_audit \
    --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks walker2d-medium-replay-v2 \
    --seeds 0 1 2 --output $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit --device cuda \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit/summary_walker.txt

# 全部跑完后汇总（已有 audit.json 的 bundle 会被跳过，可续跑）：
python -m experiments.mode_probe.gates.real_env_audit \
    --output $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit --summarize-only \
    2>&1 | tee $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit/summary.txt
```

可调：`--states 32 --candidates 20 --repeats 32 --horizon 5 --truth-horizon 300 --recipes crn ens_mean+comp_tail+crn
--particles 16 --tail sample --tail-samples 32 --pool 80 [--no-crn]`（`--pool` 是同时存在的 env 实例数，内存紧就调小）。

**参照本身是噪声的，先看可靠性。** 第一次运行（64 状态 x R=4，无 CRN）得到的 truth 分半相关只有
0.06–0.10（hc 0.01）：数据状态上 20 个候选首动作的真值差只有几个奖励单位（Q 展幅 sd≈4），而 300 步
随机续期的回报 sd 有几十。为此默认改为 R=32、续期用**候选间公共随机数**（CRN，与 (e) 同一思想：
第 j 次重复在每一步对所有候选用同一组分量抽样均匀数和高斯噪声），H 步真实臂改用**独立**的短 rollout
（原版与参照共用同一批轨迹，`real_H+tail` 的 ρ(truth) 被共享噪声抬高，不可信）。先在一个 bundle 上
试跑，标题行里 `reliability`（Spearman–Brown 校正后的参照可靠性）不到 0.5 就继续加 `--repeats`、减 `--states`。

每个 bundle 的标题行自检：`truth split-half -> reliability`、`clipped-vel states`（obs 里有被裁剪到 ±10 的
速度分量的状态比例；这些状态重建出来是另一个合法物理状态，所有评分器看到的仍是同一个 s，不影响审计，
但会让 `replay s' err` 变大）、`recon err`（应 ≈0）、`replay s' err`（置态后执行**数据里记录的动作**，与数据
s' 比；hc 应 ~1e-6，hopper/walker 的均值被裁剪状态抬高属正常）。

| 列 | 含义 | 看什么 |
|---|---|---|
| `rho(truth)` | 该评分器排序与真值排序的 Spearman | 受参照噪声衰减，只能横向比 |
| `rho*` | rho(truth)/√reliability，对无噪声参照的估计 | **这才是评分器好坏的标准**；reliability 太低时不稳 |
| `rho(Q)` | 与 Q 排序的 Spearman | 连接 (d)/(e) 的数字；对确定性评分器（`real_H1` 等）无噪声 |
| `Trank` / `Tregret` | 该评分器 argmax 在真值下的归一化名次 / 遗憾（0 最好，0.5 随机） | |
| `dV` | truth[argmax X] − truth[argmax Q]，回报单位 | 每个决策用 X 代替 Q 的真实代价；`truth` 行的 dV 是 Q 的改进空间 |
| `deadH` / `deadL` | 该评分器选中候选在 H / L 步内终止的重复比例 | hopper 上"选中的动作是不是真的会摔" |

判读（hopper-mr）：
- `Q` 的 rho(truth) 高、`real_H+tail` 低 → 即使模型完美，FQE 末端在非数据动作到达的状态上也是错的；
  修末端价值（IQL expectile V / 把末端放回数据状态），不修模型。
- `real_H+tail` ≈ `Q`、`model:*` 低 → 模型是罪魁；再看 `swap_r` vs `swap_s` 是奖励还是转移。
- `Q` 的 rho(truth) 也低 → Q 也不是好的排序器，H=0 的 90 分另有来源（看 `dV`、`deadH`）。
- walker-mr 作对照：那里 (g) 已证明去噪后模型评分可用，`model:crn@16` 的 rho(truth) 应接近 `Q`。
