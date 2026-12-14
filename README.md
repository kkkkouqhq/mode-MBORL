# mode-MBORL：多模态离线数据上的模式感知 model-based 离线 RL（已归档）

> **状态：已停止（2026-10 末），仓库归档。** 这里汇总了 2026 年 9–10 月的全部代码、实验记录和结论。
> 原来分散在多个分支上的工作（最早的 `mode_v0` 原型、D4RL 验证与 mode_dyna 实验、LOM/MOPO 复现环境）已经全部合并到 `main`。
> 实验产物（数据集、checkpoint、逐 episode 日志、汇总表、图）都在 NAS 的 `$MBORL_DATA_ROOT` 下，没有放进 git。
> 本文引用的数字都摘自仓库里的实验记录，出处见每一节。

## 一句话结论

最初的假设是：**按行为模式"提交"的模型 rollout 能生成更好的数据或更好的决策**，并且把这一点带进 model-based 离线 RL（工作名 MoMBO）。
这个假设在 D4RL 和自建环境上都被否定了。

1. 在 D4RL locomotion 上，用模型给候选动作打分（H≥1）几乎总是不如 H=0。原因是末端 critic 粗糙、评分噪声大，与"模式"无关；而且这些数据集本身没有跨状态一致、与决策相关的模式。
2. 在自建的、模式与决策相关的环境上，"提交"同样无益。学习的动力学模型反而会让好的设置全部失效。
3. 逐层拆解后，唯一稳定的正结果是一个**不需要动力学模型**的机制：先在真实数据上学模式价值，再把被选中模式的动作只喂给现成学习器（IQL / TD3+BC）的 actor，就能稳定提升性能。

第 3 条已经不属于 model-based RL，新意也有限，而且只在 toy 环境上验证过，所以这个方向不再继续。

## 研究脉络

| 时间 | 阶段 | 代码 | 主要记录 |
|---|---|---|---|
| 2026-09 初 | **mode v0**：MoMBO 最小实现（Minari 数据，LOM 的 GMM 行为模型 + 用 H 步模型 rollout 替换一步 hyper-Q） | `mode_v0/` | `mode_v0/README.md` |
| 2026-09 | **复现基线**：pixi 环境、LOM 与 MOPO（OfflineRL-Kit）在 D4RL v2 上的复现脚本 | `pixi.toml`、`scripts/` | `docs/reproduction.md` |
| 2026-09 | **mode_probe**：D4RL 上的受控验证（决策时规划；候选覆盖、决策单位、误差敏感性三问） | `experiments/mode_probe/` | `experiments/mode_probe/README.md` |
| 2026-09-26 – 10-06 | **门实验 (gates)**：惩罚扫描、模式结构诊断、评分分解与降噪、critic Bellman 残差、真实环境排序审计 | `experiments/mode_probe/gates/` | checkpoint 第 2–3 节 |
| 2026-10-07 | **方向重定**：从"决策时规划"转为"Dyna 式合成数据" | — | checkpoint 第 0.1–0.5 节、`phase1-design.md` |
| 2026-10-08 – 10-21 | **mode_dyna**：自建多岔路走廊；阶段 1（真实动力学）、阶段 2（学习的动力学） | `experiments/mode_dyna/` | checkpoint 第 0.5a–0.5m 节 |
| 2026-10-22 – 10-23 | **数据价值研究**：固定合成池，拆分"数据进 critic 还是 actor、保留哪类转移、要不要模型" | `mode_dyna/make_pool.py`、`pool_study.py` | checkpoint 第 0.5n–0.5o 节 |
| 2026-10 末 | 组会汇报、出图，之后停止 | `mode_dyna/make_figures.py` | `group-meeting-2026-10.md` |

`experiments/mode_probe/validation/d4rl-2026-09-checkpoint.md` 是**完整的逐批工作日志**，包括每一批的预测、结果和判断，以及踩过的坑。
`experiments/mode_probe/validation/group-meeting-2026-10.md` 是 25 分钟的**组会汇报稿**，最适合快速了解全貌。

## 主要结果

### 1. D4RL 决策时规划（`mode_probe`，6 任务 × 5 seeds）

任务为 {halfcheetah, hopper, walker2d} × {medium-expert, medium-replay}-v2。MDN 行为策略产生 K=20 个候选，集成动力学向前滚 H 步，末端接 FQE；H=0 表示只用 critic。下表是 6 任务平均的 normalized score：

| H | unimodal | mixture | stratified | mode_avg | mode_lcb |
|---|---|---|---|---|---|
| 0 | 58.7 | 59.4 | 57.6 | 59.7 | 57.7 |
| 1 | 60.8 | 61.5 | 59.9 | 55.8 | 54.0 |
| 3 | 57.5 | 59.9 | 53.9 | 50.7 | 50.9 |
| 5 | 55.5 | 56.2 | 53.6 | 45.3 | 46.4 |

- 候选覆盖（stratified − mixture）在 24 格里没有一格显著为正。决策单位（mode_avg − stratified）有 14 格显著为负。H 越大结果越差：hopper-mr 上 H=0 约 90 分，H=5 约 37 分。
- 门实验对原因的诊断：
  - 集成分歧惩罚在数据支撑内是惰性的，而且欠校准 3–4 倍。
  - medium-expert 上只有 16–20% 的状态有 ≥2 个活跃分量，模式身份平均只持续 1.7–12 步，**没有可以"提交"的模式**。
  - 正式配置（P=4）下候选评分基本是噪声；用公共随机数（CRN）可以零成本降噪。
  - H=1 的偏差主体是 critic 本身粗糙（Bellman 残差的 sd 是候选 Q 展幅的 0.5–2 倍），不是模型误差。
- 出处：checkpoint 第 2–3 节；产物在 `$MBORL_DATA_ROOT/mode-probe-runs/` 和 `mode-probe-gates/`。

### 2. 自建多岔路走廊，阶段 1：真实动力学（`mode_dyna`，5 seeds）

分数定义为 100·(回报 − 数据均值)/(最优固定路线 − 数据均值)，所以可以超过 100。

| 臂 | IQL | 说明 |
|---|---|---|
| A 不增强 | 82.5 | |
| LOM（oracle 标签） | 69.7 | |
| C 逐步重采样模式 | 89.1 | |
| D 按模式提交 | 77.9 | **比 C 差，也比不增强差 → 提交无益** |
| B 当前 actor 在真实环境滚（完美模型 MOPO） | 103.1 | |
| M1r 随机选模式 | 103.1 | 与 B 相同 |
| M1 hyper-Q 每步选模式 | **124.3** | 比 B 多出的增益**全部来自选择** |

切换粘性的效果是单调的，不存在"中间最优"的切换规则（原 RQ3 的 U 形不存在）。出处：checkpoint 第 0.5b 节。

### 3. 阶段 2：学习的动力学模型

换成学习的模型之后，阶段 1 的好臂全部失效（B −10，M1 +10，h=5 的 M1 −172）。原因是数据里没有撞墙样本，模型学不到墙，选择器于是学会"穿墙"。集成分歧惩罚几乎无效，按数据占有率的支撑惩罚有效。另外，对离线数据中没出现过的模式做 max 自举会高估模式价值；改为 keep-mode（代码中的 `sarsa`）自举后，选择器才稳定下来。出处：checkpoint 第 0.5e–0.5j 节。

### 4. 数据价值研究：增益来自哪里（5 seeds，相对不增强的配对差，95% CI）

| 配置（actor 看到什么） | 用模型？ | IQL | TD3+BC |
|---|---|---|---|
| 合成数据进 critic 和 actor（固定池） | 是 | −3.1 [−17, 6] | −16 |
| 只进价值学习 | 是 | −10.0 | +2 |
| 只进策略提取 | 是 | +7.5 [4.4, 10.2] | −23 |
| **真实决策状态 + 被选中模式的动作，只进 actor** | **否** | **+8.9 [6.5, 11.9]，5/5** | **+22.7 [15.1, 30.2]，5/5** |
| 同上，但含 4 步模型状态 | 是 | +9.9 | −26 |
| 同上，但两个模式均匀采样 | 否 | −0.7 | −41 |
| 只把真实数据重加权到决策状态 | 否 | −4.7 | −2 |

三点结论：合成数据**有助于策略提取、损害价值学习**；**不需要动力学模型**；**选择就是全部效应**。最终 IQL 从 82 提升到 91，TD3+BC 从 55 提升到 78。出处：checkpoint 第 0.5n–0.5o 节。

## 原假设 vs 结论

| 原计划 | 结论 |
|---|---|
| RQ1 提交式 rollout（固定模式，轨迹更一致、数据更好） | 三组独立测试都否定：D4RL 闭环诊断、阶段 1 中 D<C、提交代价单调 |
| RQ2 模式自适应的不确定性惩罚 | 分歧类惩罚无效，支撑类惩罚有效；但最终方法不需要模型，惩罚退出主线 |
| RQ3 模式切换规则 | 不是性能杠杆，只在学习模型下起支撑约束作用 |
| "model-based + mode-aware 更好" | 在本测试床上，没有证据表明它优于无模型版本 |

## 为什么停止

- 课题的核心主张（模式结构让 **model-based** 离线 RL 更好）没有得到支持。剩下的正结果是一个无模型的策略提取技巧。
- 这个技巧离已有工作很近：LOM 的 hyper-Q 模式选择，IDQL/SfBC 一类"行为样本 + 价值重采样"，以及 Park et al. 2024 "Is value learning the bottleneck"。新意中等。
- 它目前只在自建 toy 环境上、用 oracle 模式控制器验证过；而 D4RL locomotion 本身缺少与决策相关的模式，推广前景不明。
- 外部评审与文献检索（MAC、NBDI、MO2、Wei 2023 等）表明，"模式 + 可变时长 + 数据定义终止 + 选项模型"这一框架已经被覆盖（checkpoint 第 0.5i–0.5m 节）。

## 没做完的事（如果以后有人接着做）

- 数据价值研究第三批对照，命令已写在 `experiments/mode_dyna/README.md`，结果尚未跑出：
  - 全起点 vs 只在决策状态；
  - 被选模式的真实动作（LOM 式重加权） vs 采新动作；
  - 更锐的 IQL 温度能否替代模式选择；
  - 增强量是否饱和。
- 阶段 3：用学到的 MDN 分量替换 oracle 风格控制器。
- 外部任务：OGBench PointMaze、antmaze-diverse、walker2d-medium-replay；基线 LOM、IQL、IDQL/SfBC。
- keep-mode 自举的 hyper-Q 与 LOM 原始行为 hyper-Q 的直接对比。

## 可复用的产物

- **D4RL v2 + mujoco-py 的 pixi 环境**：已解决 Cython 3、GCC ≥ 14、Mesa ≥ 25、V100 + CUDA 13 等一系列坑，无需 root。另附 LOM 与 MOPO 的多 seed 批量复现和结果汇总脚本。见 `docs/reproduction.md`。
- **决策时模型评分的诊断工具**（`experiments/mode_probe/gates/`）：
  - 评分分解与 CRN 降噪；
  - BC 对照；
  - "critic Bellman 残差 / 候选 Q 展幅"作为末端价值函数的验收指标；
  - 真实环境候选排序审计。
- **多岔路走廊环境**（`experiments/mode_dyna/fork_env.py`）：纯 numpy、向量化、可任意置态，模式与决策相关且附有可检验的判据，适合做多模态离线 RL 的机制实验。
- **最小学习器**（`experiments/mode_dyna/learners.py`）：TD3+BC、IQL、BC，支持真实 + 合成混合缓冲区。

## 仓库结构

```
.
├── README.md                     # 本文件：最终总结
├── docs/reproduction.md          # pixi 环境与 LOM / MOPO 复现指南
├── pixi.toml, pixi.lock          # D4RL v2 + mujoco-py 环境（Python 3.9, torch 2.3.0+cu121）
├── scripts/                      # setup、环境自检、LOM / MOPO 单任务与批量训练、结果汇总
├── mode_v0/                      # 最早的 MoMBO 五阶段原型（Minari 数据，历史参考）
└── experiments/
    ├── mode_probe/               # D4RL 决策时规划的受控验证
    │   ├── gates/                # 门实验与诊断脚本
    │   ├── tests/                # 协议正确性测试（pytest）
    │   └── validation/           # 工作日志 checkpoint、阶段 1 设计、组会汇报稿
    └── mode_dyna/                # 多岔路走廊、阶段 1/2、数据价值研究、出图脚本
```

## 运行

- `mode_dyna` 和 `mode_probe` 的 toy 实验只需要 numpy + torch（+ matplotlib 用于出图）。
- D4RL 相关部分需要 pixi 环境：先执行 `pixi install && pixi run setup`，再进入 `pixi shell`。
- 各目录 README 里有完整命令，例如：

```bash
pip install -r experiments/mode_probe/requirements.txt
python -m pytest -q experiments/mode_probe/tests
```

```bash
python -m experiments.mode_dyna.make_dataset --output runs/fork_k3
```

数据根目录统一用环境变量 `MBORL_DATA_ROOT`（旧名 `LOM_NAS_ROOT` 仍兼容）。

## 关于分支

`main` 包含全部内容。`modev0` 和 `experiment/mode-aware-validation` 是早期分支，内容已全部包含在 `main` 中，只作历史保留。
