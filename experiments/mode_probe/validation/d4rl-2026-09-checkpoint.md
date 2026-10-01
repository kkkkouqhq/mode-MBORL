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

### 2.6 闭环 rollout 驱动方式对比（(c)，30 个 bundle，留出状态 4096 x 4 粒子，H=5）

5 步累计终止率（data = 同一批窗口的经验值）与 5 步回报：

| 任务 | data | recorded | mixture | committed | mean_action | 回报 data / mixture | switch mixture→committed |
|---|---|---|---|---|---|---|---|
| hopper-mr | 0.019 | 0.019 | 0.017 | 0.019 | 0.017 | 11.95 / 11.95 | 0.19 → 0.14 |
| hopper-me | 0.006 | 0.007 | 0.007 | 0.007 | 0.007 | 16.85 / 16.81 | 0.12 → 0.10 |
| walker-mr | 0.013 | 0.011 | 0.013 | 0.013 | 0.011 | 12.13 / 12.18 | 0.34 → 0.19 |
| walker-me | 0.002 | 0.001 | 0.002 | 0.002 | 0.002 | 20.76 / 20.75 | 0.11 → 0.07 |
| hc-mr / hc-me | 0 | 0 | 0 | 0 | 0 | 13.18 / 13.34；38.87 / 38.91 | 0.44→0.33；0.58→0.45 |

五臂在所有任务、所有 seed 上重合到小数点后三位；分歧 5 步只涨 1.15–1.5 倍；混合驱动的分量切换率
本身就低（hopper-mr 每步 0.19），提交只把它压到 0.14。

### 2.7 候选评分分解（(d)，30 个 bundle，留出 256 状态 x K=20 候选 x P=64，tail_samples=4）

| 任务 | H | ρ(Q,H) | tailVar% | sd_Q | sd_tail | Qrank | ρ(rep) | argmax 一致 | 外推 ρ(rep)@P=4 |
|---|---|---|---|---|---|---|---|---|---|
| hopper-mr | 1 / 3 / 5 | 0.70 / 0.58 / 0.50 | 99.6 / 99.3 / 97.8 | 3.87 | 3.6–4.0 | 0.16 / 0.22 / 0.25 | 0.86 / 0.68 / 0.57 | 61 / 40 / 32% | 0.27 / 0.12 / 0.08 |
| hopper-me | 1 / 3 / 5 | 0.45 / 0.29 / 0.22 | ≈101 | 1.02 | 1.0–1.5 | 0.26 / 0.33 / 0.37 | 0.69 / 0.45 / 0.33 | 48 / 29 / 23% | 0.12 / 0.05 / 0.03 |
| walker-mr | 1 / 3 / 5 | 0.45 / 0.32 / 0.26 | 99 / 97 / 97 | 3.63 | 4.3–6.0 | 0.27 / 0.33 / 0.36 | 0.71 / 0.49 / 0.39 | 38 / 22 / 19% | 0.13 / 0.06 / 0.04 |
| walker-me | 1 / 3 / 5 | 0.33 / 0.23 / 0.17 | ≈100 | 1.32 | 1.7–3.0 | 0.32 / 0.38 / 0.41 | 0.57 / 0.32 / 0.21 | 33 / 19 / 16% | 0.08 / 0.03 / 0.02 |
| hc-mr | 1 / 3 / 5 | 0.41 / 0.23 / 0.16 | 105 / 96 / 93 | 3.77 | 3.9–5.4 | 0.31 / 0.40 / 0.42 | 0.84 / 0.54 / 0.38 | 56 / 26 / 16% | 0.25 / 0.07 / 0.04 |
| hc-me | 1 / 3 / 5 | 0.49 / 0.29 / 0.21 | 101 / 99 / 97 | 2.65 | 3.4–7.4 | 0.26 / 0.35 / 0.40 | 0.83 / 0.53 / 0.39 | 54 / 25 / 17% | 0.23 / 0.07 / 0.04 |

5 个 seed 之间的 ρ(rep) 相差 ≤0.05，没有异常 seed。外推列按 ρ(rep)=S/(S+N/P) 由 P=64 推到 P=4。
衰减校正后 H 步分数**系统部分**与 Q 的一致性 ρ(Q,H)/√ρ(rep)：hopper-mr 0.76/0.70/0.66，其余任务
0.25–0.54。

## 3. 当前判断（综合 2.2–2.7）

- **(d) 否定了"偏差不是方差"的假设，并给出统一解释。** 末端项占 H 步分数候选间方差的 ≈100%
  （5 步奖励没有区分力，这点成立），但末端项不是稳定的偏差而是**噪声**：即使 P=64，H=5 两次重算
  的排序相关只有 0.21–0.57；正式实验用的 P=4 下外推为 0.02–0.08——**H≥1 的候选分数在正式实验里
  基本是纯噪声**。噪声源是 FQE critic 对"采样出的下一状态 + 采样出的下一动作"极其敏感（Q 在同一
  状态的候选动作之间 sd 就有 1–3.9），一步模型采样就把它打散；H 越大噪声越大，ρ(rep) 随 H 单调
  下降，与正式实验分数随 H 单调下降一一对应。
- **对纯噪声取 argmax，等价于从候选的提议分布里随机抽一个。** mixture 候选来自 π_b，所以 H≥1 的
  `mixture_action` 在 P=4 下 ≈ 行为克隆（BC）策略；损失大小 = H=0 比 BC 好多少。这解释了为什么
  hopper-mr 损失最大（它的 H 步排序反而是六个任务里最稳、最接近 Q 的）：hopper-mr 的 Q 对候选
  排序能力最强，H=0 远超 BC，换成噪声评分后退回 BC（hopper-mr 数据平均 ≈15 分）；三个 medium-expert
  上 H=0 的 critic 本身崩溃或接近 BC，所以 H≥1 退回 BC 反而是改善（hopper-me H=5 ≈ 50 ≈ BC 52.5）。
  **可检验预测**：各任务 H=5 (P=4) 分数应接近该数据集的 BC 水平（hc-me ≈55–64、hopper-me ≈50–55、
  walker-me ≈80–107、hc-mr ≈27–37、hopper-mr ≈15–20、walker-mr ≈15–26），对照 `mode-probe-runs/
  <task>/summary/` 验证。
- **这同时重新解读整个验证实验的 H≥1 行**：mode_average / stratified / mode_lcb 在 H≥1 下比较的
  不是决策规则，而是各自候选**提议分布**在近乎随机选择下的表现（stratified / mode_average 把候选
  均匀铺到活跃分量上，相当于用"活跃分量均匀混合"替代 π_b，在 replay 数据上自然更差）。只有 H=0
  行（Q 确定性，无噪声）是对决策算子的有效比较。
- **walker-mr 的 P 扫描结果与此一致**（P=64 时 ρ(rep) 从 0.04 回到 0.39，分数从 −24 回到 −6）；
  hopper-mr 在 P=64 下 ρ(rep) 也只有 0.57，离"可用的排序"还远，所以 −49 几乎没动——不矛盾。
- **(c) 的结论不变**：rollout 的平均行为正常，模型不是问题，"不连贯步态→假摔倒"仍然被否定。
- 分歧惩罚（`state_unc`）在支撑内是惰性的：对所有候选是常数偏移，且欠校准 3–4 倍；闭环下五种驱动
  方式也拉不开分歧（(c)），进一步确认。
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
4. **H 步评分的噪声必须先压到可用（ρ(rep) ≳ 0.9）再谈任何 mode 逻辑**：现有配方（采样转移 + Q(ŝ,a')
   采样末端）在 P=4 下是纯噪声，P=64 也不够。候选修法：确定性均值转移、候选间公共随机数（CRN）、
   末端用对状态确定的 V(s)（IQL expectile）替代 Q(s,a') 采样。"P ≥ 16"不够，要按 ρ(rep) 定 P。
5. 末端价值用 IQL expectile V，不用 FQE-of-behavior——现在多了一条理由：V(s) 消掉末端动作采样噪声。
6. 消融加"非 mode 的正则化对照"（softmax / top-k 重采样），并加 **BC 对照**：任何 H≥1 结果都要与
   BC 比，否则分不清"模型评估有效"与"评分是噪声所以退回 BC"。
7. 主战场放到多模态被构造为决策相关的环境（岔路口、接力 FetchReach、OGBench/NeoRL），
   D4RL locomotion 只求不差。
8. 已有验证实验中 H≥1 行的"模式平均更差"结论作废（比较的是提议分布不是决策规则）；H=0 行保留。

## 8. 待办与下一步

- [x] **(c) 闭环 rollout 驱动方式对比**——已跑完（2.6），机制假设被否定。
- [x] **(d) 候选评分分解**——已跑完（2.7）：末端项主导、但为噪声而非偏差；P=4 下 H≥1 评分 ≈ 纯噪声。
- [ ] **验证 BC 预测**：各任务 H=5 (P=4) mixture 分数 vs 数据集 BC 水平（见第 3 节数字）。
- [ ] **(e) 评分降噪扫描**（gates 内重写一个 `score_candidates` 变体，不改原文件）：在 (d) 同一批状态上
  比较 ①原配方 ②均值转移（不采样 aleatoric 噪声）③候选间 CRN（同一粒子索引共用成员与噪声）
  ④tail_samples 4→32 ⑤②+③+④，各在 P∈{4,16,64} 下报 ρ(rep)、ρ(Q,H)、Qrank。哪种组合在 P=4 把
  ρ(rep) 推到 ≳0.9，就是重跑验证实验前必须换上的配方。
- [ ] 从 `episodes.jsonl` 比较 hopper-mr H=0 与 H=5 的 episode 长度：H=5 策略在真实环境里是否真的
  在摔（模型没预测到的摔），还是活着但跑得慢。
- [ ] `--no-tail` 对照（H=5 只用 5 步奖励）作为 (d) 的行为学验证：若 hopper-mr 上 no-tail 不再比 H=0
  差很多，末端项就是罪魁；同时看 walker-mr 残余 −6、hopper-me 仅 50 分。
- [ ] 阳性对照：`HORIZON=20 PENALTIES="0 3 30"` 一个任务一个 seed，看分歧惩罚是否在任何步长上可用。
- [ ] hopper-me seed 4 / hc-me seed 2 的 behavior `validation_nll` 是否更差（`bundle.training.json`）。
- [ ] 后续 evaluate 记录每步活跃分量数，使"有争议状态"分层分析成为可能（需改 evaluate，待 (c) 之后）。
- [ ] 岔路口 toy 环境按四条决策相关性条件重新设计并验证各条成立。

**exact next step**：先用 `mode-probe-runs/<task>/summary/` 核对 BC 预测（5 分钟），再写 (e)。
RQ1 的"提交式 rollout"在 D4RL 上已无机制依据；验证实验 H≥1 行需在评分降噪后重跑才有解释力。
