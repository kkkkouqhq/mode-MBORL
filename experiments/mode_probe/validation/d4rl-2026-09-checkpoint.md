# D4RL 验证与门实验：工作检查点（2026-09-26）

这份文件记录 `experiments/mode_probe` 在 D4RL 上的验证结果、由此引出的门实验（gates）
和当前的判断，供后续工作（以及 MoMBO 课题草案修订）直接引用。所有数字来自 NAS 上
`$MBORL_DATA_ROOT/mode-probe-runs`（正式实验）和 `$MBORL_DATA_ROOT/mode-probe-gates/`（门实验）。

## 1. 当前目标

回答"replay 任务上 H=5 模型评估为什么比 H=0 差"，并据此决定 MoMBO 草案 RQ1（提交式
rollout）的下一步。下一个要做的诊断是 **(c) 闭环 rollout 驱动方式对比**（见第 8 节）。

## 2. 已完成

### 2.1 正式验证实验（6 任务 x 5 seeds，`run_all_d4rl.sh`）
任务：{halfcheetah, hopper, walker2d}-{medium-expert, medium-replay}-v2；
评估 `--horizons 0 1 3 5 --candidates 20 --particles 4 --eval-episodes 20`；训练默认
（50k/50k/200k 步，5 分量 MDN，5 成员集成）。结果在 `mode-probe-runs/<task>/summary/`。

6 任务平均 normalized score：

| H | unimodal | mixture | stratified | mode_avg | mode_lcb |
|---|---|---|---|---|---|
| 0 | 58.7 | 59.4 | 57.6 | 59.7 | 57.7 |
| 1 | 60.8 | 61.5 | 59.9 | 55.8 | 54.0 |
| 3 | 57.5 | 59.9 | 53.9 | 50.7 | 50.9 |
| 5 | 55.5 | 56.2 | 53.6 | 45.3 | 46.4 |

按预注册规则的判读：
- 候选覆盖（stratified − mixture）：24 格无一显著为正，7 格显著为负 → 否定。
- 决策单位（mode_average − stratified）：14 格显著为负（基线正常的任务上 −17～−28 分），
  5 格显著为正（hopper-me H=0/1、hc-me H=0、hc-mr H=3/5，均为 argmax 被 FQE 高估击穿的地方）
  → 模式平均起的是"防 argmax 利用评分误差"的正则化作用，不是更好的决策规则；越依赖模型
  （H 越大）损失越大。
- mode_lcb ≈ mode_average，SE 惩罚无系统性效果。
- unimodal ≈ mixture（21/24 格不显著）→ 这些任务上每步动作层面的多模态对一步决策不相关。
- 4/6 任务（三个 replay + walker-me）分数随 H 单调下降，H=0 最好。

### 2.2 门 1：惩罚扫描（`gates/run_penalty_sweep.sh`，3 seeds，mixture_action，H=0 vs H=5）
`--state-penalty` ∈ {0, 0.3, 1, 3, 10, 30}：**系数对任何任务几乎无影响**，每个系数都是 3/6。
H=5 相对 H=0：三个 medium-expert 全部受益（hc-me +35～41，hopper-me +45～48，walker-me +4～8），
三个 medium-replay 全部受损（hc-mr −14～−21，hopper-mr −49～−55，walker-mr −15～−25）。

### 2.3 门 2：模式结构诊断（`gates/diagnose.py`，30 个 bundle）

| 任务 | eff.modes | ≥2 活跃(α≥0.1) | BC>0.5 状态比例 | lag1 持续率 (chance) | 连续步数 | medium/expert purity (基线) |
|---|---|---|---|---|---|---|
| hc-me | 1.22 | 20% | 27% | 0.42 (0.24) | 1.7 | 0.81 (0.50)，逐 seed 1.0/1.0/0.50/0.87/0.66 |
| hopper-me | 1.19 | 17% | 26% | 0.90 (0.22) | 9.7 | 0.93 (0.69)，4 个 seed ≈0.98，seed 4 = 0.69 |
| walker-me | 1.18 | 16% | 25% | 0.92 (0.23) | 11.8 | 0.85 (0.78)，标签本身不干净 |
| hc-mr | 1.77 | 52% | 53% | 0.55 (0.23) | 2.2 | — |
| hopper-mr | 1.58 | 42% | 65% | 0.84 (0.21) | 6.0 | — |
| walker-mr | 2.03 | 64% | 70% | 0.77 (0.20) | 4.3 | — |

- medium-expert：每状态几乎单峰（主分量权重 0.93–0.95）；medium/expert 的区别在状态分布，
  不在同一状态的动作分布。两分量都活跃时是分开的（BC≈0.22），不是伪影。
- medium-replay：每状态多分量，但分量大面积重叠（53–70% 的状态有 BC>0.5 的活跃对）→
  "模式"主要是对一个宽分布的软划分。
- 模式身份沿轨迹的持续性只在 hopper/walker-me 上够 H=5（10 步）；hc-me 1.7 步，replay 2–6 步。
- MDN 能恢复 medium/expert 轨迹来源，但 seed 不稳定（hopper-me 1/5、hc-me 3/5 失败）。
- 所有任务里分量的平均回报明显分层（LOM"选最好分量"的前提成立）。
- 不确定性：`state_unc` 在数据动作和行为采样动作上几乎相等（单步上候选不出支撑）。

### 2.4 粒子扫描（P = 4 / 16 / 64，两个 replay 任务，H=5 vs H=0）

| | P=4 | P=16 | P=64 |
|---|---|---|---|
| walker-mr | −24.1 | −7.8 | −5.7 (CI [−8.7, −0.9]) |
| hopper-mr | −52.0 | −51.8 | −49.1 (CI [−59.4, −43.2]) |

### 2.5 开环 k 步误差（留出 episode，记录动作，标准化状态范数）

| 任务 | err@5 | err/naive@5 | dis@5 | err/dis@5 |
|---|---|---|---|---|
| hc-me | 0.97 | 0.20 | 0.26 | 3.9 |
| hc-mr | 1.31 | 0.28 | 0.48 | 2.9 |
| hopper-me | 0.24 | 0.11 | 0.08 | 3.2 |
| hopper-mr | 0.29 | 0.16 | 0.10 | 3.0 |
| walker-me | 0.96 | 0.33 | 0.28 | 3.6 |
| walker-mr | 1.25 | 0.41 | 0.37 | 3.5 |

集成在所有任务、所有 seed 上一致地低估自身误差 3–4 倍；hopper 的模型是六个里最准的。

## 3. 当前判断（综合 2.2–2.5）

- **walker-mr 的 H=5 损失主要是蒙特卡洛方差**（续期从宽的 replay 行为混合逐步采样，P=4 不够），
  残余 −6 另有来源。
- **hopper-mr 的损失既不是方差（P=64 无效）也不是模型在数据分布上的误差（err/naive 0.16，最准）**。
  剩余嫌疑：planner 从第 2 步起每步从 π_b **独立重采样**——hopper-mr 上 77% 的状态有 ≥2 个活跃
  分量，逐步重采样等于一个每步切换"策略快照"的不连贯步态，在 hopper 的紧终止阈值下几步就被
  模型判定摔倒，回报截断、末端值归零，所有候选被系统性压低。hopper-me 每状态单峰所以不受影响
  （H=5 +46）。**这是 RQ1"提交式 rollout"的机制性预测，尚未直接测量。**
- 分歧惩罚（`state_unc`）在支撑内是惰性的：对所有候选是常数偏移，且欠校准 3–4 倍。
- FQE critic（对冻结 MDN 的 fitted Q evaluation，bootstrap 用 4 个采样动作）在 medium-expert
  上崩溃（hopper-me H=0 = 4 分）：在 s' 采到另一模式的动作时 Q 被外推。草案选 IQL expectile V
  是对的。

## 4. 设计决策

- 门实验代码全部放在子包 `experiments/mode_probe/gates/`，**不改原 `experiments/mode_probe/*.py`**；
  原代码的 `code_sha256` 只哈希顶层 `*.py`，子包不改变已有 cohort 指纹。
- 门实验只做规划时评估，复用 `mode-probe-runs/<task>/seed_k/bundle.pt`，不重训。
- 数据根统一为 `MBORL_DATA_ROOT`（`LOM_NAS_ROOT` 兼容），默认落到容器本地 `~/mborl-data`——
  必须 export 到 NAS 路径。
- 两个分支互不包含：`cursor/lom-reproduction-setup-b308`（pixi 环境 + LOM/MOPO 复现脚本）与
  `experiment/mode-aware-validation`（本实验）；用 `git worktree` 并存，实验用 LOM 分支的 pixi
  环境（`pixi shell --manifest-path .../mode-MBORL/pixi.toml`，`PROBE_PYTHON=python`）。

## 5. 文件

- `experiments/mode_probe/run_all_d4rl.sh`：多任务 x 多 seed GPU 批量入口，可续跑，失败隔离
  （`evaluation.failed.<ts>` + `FAILED` 标记）。
- `experiments/mode_probe/gates/run_penalty_sweep.sh`、`summarize_sweep.py`：门 1；臂目录
  `h0`、`h<H>_<state|reward><coef>`；未完成臂标 `!` 并排除。
- `experiments/mode_probe/gates/diagnose.py`：门 2（多模态、重叠、持续性、episode 划分、
  medium/expert 标签恢复、不确定性量纲、开环 k 步误差）。
- `experiments/mode_probe/gates/README.md`：用法与读表。
- 分支：`cursor/mode-probe-batch-runner-b308`（基于 `experiment/mode-aware-validation`，PR #2）。

## 6. 已踩过的坑（不要重复）

- 换容器后丢失的东西：pixi 二进制、`~/.mujoco/mujoco210`（重跑 `pixi run setup`）、
  `~/.bashrc` 里的 `MBORL_DATA_ROOT`、git SSH 凭证。换容器先过四行检查（见 gates/README 之前的对话）。
- 直接调 `.pixi/envs/default/bin/python` 会跳过 `[activation.env]`（LD_LIBRARY_PATH、
  MUJOCO_PY_MUJOCO_PATH、MUJOCO_GL），`import d4rl` 失败；必须 `pixi shell`。
- `mode_lcb` 要求 `candidates >= 2 * modes`（默认 ≥10），冒烟用 8 个候选会中途崩掉，且
  `episodes.jsonl` 逐 episode 落盘会留下残缺文件——已由失败隔离机制处理。
- 不要按测试分数逐任务挑惩罚/超参再报告；门实验只回答"是否存在"。
- 加长 H 不能回答"5 步内为什么输"；问题在驱动动作的方式，不在步数。
- 换 dynamics 配方目前没有依据（hopper 模型是最准的）。

## 7. 对课题草案（MoMBO）的已确认修改点

1. 跨状态一致的模式身份是必需组件（轨迹级潜变量 / 条件行为策略 π(a|s,u)），不是可选增强。
2. RQ2 的 u_dyn 在支撑内惰性且欠校准 3–4 倍：要么绑定到会离开支撑的路线 B，要么换度量/先校准。
3. 决策相关状态只占 16–20%（medium-expert 中 ≥2 活跃分量的状态），评估要对"有争议状态"分层。
4. 正式实验 P ≥ 16。
5. 末端价值用 IQL expectile V，不用 FQE-of-behavior。
6. 消融加"非 mode 的正则化对照"（softmax / top-k 重采样）。
7. 主战场放到多模态被构造为决策相关的环境（岔路口、接力 FetchReach、OGBench/NeoRL），
   D4RL locomotion 只求不差。

## 8. 待办与下一步

- [x] **(c) 闭环 rollout 驱动方式对比**——已加进 `gates/diagnose.py`（`closed_loop` 块，五臂：
  recorded / mixture / committed / committed_top / mean_action，与 `data` 经验终止率并排；见
  `gates/README.md`）。**待跑**：在 `mode-probe-runs` 的 30 个 bundle 上运行，预期 hopper-mr 上
  mixture 终止率远高于 data 与 committed，hopper-me 五臂重合。
- [ ] 阳性对照：`HORIZON=20 PENALTIES="0 3 30"` 一个任务一个 seed，看分歧惩罚是否在任何步长上可用。
- [ ] hopper-me seed 4 / hc-me seed 2 的 behavior `validation_nll` 是否更差（`bundle.training.json`）。
- [ ] `--no-tail` 对照检查末端 critic 在 rollout 状态上的外推（walker-mr 残余 −6、hopper-me 仅 50 分）。
- [ ] 后续 evaluate 记录每步活跃分量数，使"有争议状态"分层分析成为可能（需改 evaluate，待 (c) 之后）。
- [ ] 岔路口 toy 环境按四条决策相关性条件重新设计并验证各条成立。

**exact next step**：在 `experiments/mode_probe/gates/diagnose.py` 增加闭环 rollout 对比块 (c)，
在 `mode-probe-runs` 的 30 个 bundle 上运行，重点看 hopper-mr 与 hopper-me 的终止率差异。
