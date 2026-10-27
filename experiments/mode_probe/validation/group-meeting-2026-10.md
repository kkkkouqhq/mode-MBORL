# 组会进度汇报稿（2026-10 末）

时长按 25–30 分钟设计，正文 14 页，其余放备用页。图由 `make_figures.py` 生成（英文标注，避免服务器缺中文字体）：

```bash
cd /workspace/nas/mode-MBORL-exp && git pull origin cursor/mode-probe-batch-runner-b308
python -m experiments.mode_dyna.make_figures --root $MBORL_DATA_ROOT --out $MBORL_DATA_ROOT/report-figs
# 只需 numpy + matplotlib；输入缺失的图会跳过并打印 skipped
```

## 一句话主线（开场和结尾各说一遍）

> 最初假设"按行为模式提交的模型 rollout 能生成更好的合成数据"，在 D4RL 和自建环境的三组独立测试中都被否定；
> 但逐层拆解实验后，得到一个更具体、可复现的机制：**在多模态离线数据上，常用学习器的瓶颈在决策状态上的策略提取；
> 用真实数据上学到的模式价值选出模式，并只把该模式的动作补给 actor，就能稳定提升 IQL / TD3+BC——不需要动力学模型。**

汇报姿态：这是"假设驱动、逐个证伪、问题收窄"的过程，不是"做了很多没成功"。每次方向调整都有一个具体数据点触发，讲清触发点即可。

---

## 第 1 页　问题与动机（2 分钟）

- 离线数据常是多种行为的混合（不同操作者、不同策略版本）。单峰策略在这种数据上会**平均两个模式**，平均动作可能比任一模式都差。
  - 直接证据（后面会用到）：D4RL hopper-medium-replay 上，把 MDN 各分量取加权均值作为动作（`bc_mean`）只有 **7.1 分**，随机采一个分量（`bc_sample`）18.3 分。
- LOM（ICLR'25）在 model-free 侧处理了这个问题：GMM 拟合模式 + hyper-Q 选模式 + 加权模仿。
- 我的出发点：**把模式结构带进 model-based 离线 RL**。

## 第 2 页　最初的三个研究问题（1 分钟）

| | 原假设 |
|---|---|
| RQ1 提交 | 模型 rollout 时固定一个模式（不逐步重采样），轨迹更一致、模型误差更小、数据更有用 |
| RQ2 模式自适应悲观 | 不确定性惩罚系数随模式自适应（λ_mode、u_dyn） |
| RQ3 切换 | 在合适的位置切换模式 |

说明：先做低成本的预验证，再写完整方法——这是后面所有实验的起点。

## 第 3 页　D4RL 预验证：结果不明显（3 分钟）

- 实现：MDN 行为策略出 K=20 个候选，集成动力学滚 H 步 + FQE 末端价值，取最大者执行；H=0 即只用 critic。
- **图**：`report-figs/fig1_d4rl_horizon.png`（6 任务 × 5 seeds，分数 vs H，按决策规则分线）；配合 `fig1b_d4rl_mode_structure.png`（门 2：每状态多模态比例、模式身份持续率 vs 随机水平、平均连续步数）。
- 结论两条：(1) **H=0 几乎总是最好**，replay 任务加模型反而大幅下降（hopper-mr：H=0 ≈ 90，H=5 ≈ 37）；
  (2) 各种按模式的决策规则（mode_average / mode_lcb / stratified）之间**没有稳定差别**。
- 数据：`$MBORL_DATA_ROOT/mode-probe-runs/<task>/seed_k/evaluation/episodes.jsonl`；详见 checkpoint 第 2.1 节。

## 第 4 页　为什么不明显：一张诊断表（3 分钟，细节放备用页）

| 诊断 | 结果 | 含义 | 出处 |
|---|---|---|---|
| 门 1 惩罚扫描 | 6 个系数都救不回 H=5；集成分歧在支撑内对所有候选近乎常数、欠校准 3–4 倍 | RQ2 的分歧惩罚在数据附近是惰性的 | 2.2；`mode-probe-gates/penalty-sweep/summary.txt` |
| 门 2 模式结构 | 多数状态近单峰；≥2 个活跃分量的状态仅 16–20%；分量索引跨状态持续率 0.42–0.92、平均连续 1.7–12 步 | **D4RL locomotion 没有可"提交"的模式** | 2.3；`mode-probe-gates/diagnose/` |
| (c) 闭环 rollout | 固定分量与逐步重采样的终止率、回报几乎重合 | RQ1 在 D4RL 上没有作用对象 | 2.6；`diagnose-cl/` |
| (d)(e) 评分分解 / 降噪 | 候选分数 P=4 时两次重算排序相关仅 0.02–0.08（噪声）；公共随机数可降噪，但与 Q 的系统分歧不变 | 决策时评分以噪声和系统偏差为主 | 2.7–2.8；`diagnose-score/`、`denoise/` |
| (g) 降噪进真实环境 | walker-mr 收回（−24→−4），hopper-mr 不动（−51） | 损失分两类：方差 / 系统偏差 | 2.9；`denoised-eval/` |
| (f0) Bellman 残差 | critic 在真实转移上的残差 sd = 候选间 Q 展幅的 0.5–2 倍 | H≥1 的偏差主要来自 critic 粗糙，不是动力学模型 | 2.10；`bellman/summary.txt` |

要说的结论：D4RL 上看到的问题都是"决策时用模型给候选打分"这条路自身的问题，和模式无关；而且这个数据集没有决策相关的模式。
**教训：应该先在"模式确实决策相关"的受控环境里检验机制，而不是一次把所有学习组件叠到标准基准上。**

## 第 5 页　重新定问题（2 分钟）

- model-based 离线 RL 的主流用法是 Dyna：在模型里生成合成数据训练策略（MOPO / MBPO）。
- 文献共识：合成数据偏向**学习策略**（on-policy）比偏向行为分布更有用（ORPO、DyDiff、Policy-Guided Diffusion）。
- 新问题：**rollout 策略的模式结构（选择哪个模式、是否提交、何时切换）会不会改变合成数据的价值？**
- 设计原则：先全 oracle（真实动力学、真实模式标签），再逐个换成学习组件。设计稿：`validation/phase1-design.md`。

## 第 6 页　自建环境：多岔路走廊（2 分钟）

- **图**：`report-figs/fig2_fork_env.png`（布局、两种风格轨迹、最优换道路线、两风格均值动作撞墙）。
- 2D 惯性质点，3 段隔墙，每段一条泥地通道，泥地位置由 episode 级比特决定并可观测 → 最优路线依状态而变。
- 数据：P_up 50% / P_down 40% / 每段随机 10%，2000 条轨迹。
- 四条判据全部通过（`$MBORL_DATA_ROOT/mode-dyna/fork_k3/criteria.json`）：
  起点处两模式 0.56/0.44；均值策略回报 −162（单风格 38，每 episode 撞墙 58 次）；两个风格各在约一半决策状态上更优。

## 第 7 页　阶段 1（真实动力学）：哪种 rollout 策略的数据最有用（3 分钟）

- **图**：`report-figs/fig3_phase1_arms.png`；表：`$MBORL_DATA_ROOT/mode-dyna/phase1/summary.txt`。
- 分数 = 100·(回报 − 数据均值)/(最优固定路线 − 数据均值)，>100 是可能的（逐步换道比固定路线更好）。

| 臂 | IQL | 说明 |
|---|---|---|
| 不增强 A | 82.5 | |
| LOM（oracle 标签，模型无关） | 69.7 | 只能在已有片段里选 |
| D 按模式提交 | 77.9 | **比逐步重采样 C（89.1）差** → 提交无益 |
| E 选最好模式再滚 | 102.8 | 选择有效 |
| B 当前 actor 在真实环境滚（完美模型 MOPO） | 103.1 | 文献主基线 |
| M1 选择器每步选模式 | **124.3**（TD3+BC 119） | 最好 |
| 随机选模式（无选择器）M1r | 103.1 | = B → M1 的全部增益来自**选择** |

## 第 8 页　提交的代价：部署 vs 数据（1 分钟）

- **图**：`report-figs/fig4_commitment.png`；数据 `phase1-controls/`。
- 每步 / 每 5 步 / 只在岔路口 / 每 20 步决策：分层直接部署 119.5 / 102.7 / 99.3 / 19.7；同样的数据训练 IQL 124.4 / 124.9 / 116 / 102。
- 长提交对直接部署伤害大，对数据伤害小；**没有"中间最优"的切换规则**（RQ3 的 U 形不存在）。

## 第 9 页　阶段 2（学习的动力学模型）：排序反转（3 分钟）

- **图**：`report-figs/fig5_phase2_model_and_penalty.png`；数据 `phase2/`、`phase2-h5/`。
- 左：换成学习模型后，阶段 1 的好臂全垮（B −10，M1 +10，h=5 的 M1 −172）；最"准"的提交式 D 反而成了最好的合成臂，但仍不如不增强。
  原因：数据里没有撞墙样本，模型不知道墙；模式选择器学会"穿墙"。
- 右：惩罚种类。集成分歧惩罚（MOPO）几乎无效（B：−10→8），**按数据占有率的支撑惩罚**有效（B：69）。
- 选择器失败的另一原因：对状态上没出现过的模式做 max 自举 → 高估；改为提交价值自举（sarsa），真实数据选择器部署分从 −98 到 85。
- 需主动说明的一次自我更正：我一度用"短期回报差"判断模型能否分辨模式，得出"不能"；该奖励每步恒为 −1，回报差几乎恒为 0，是度量伪影。换成前进距离后一致率 0.99，结论已撤回。

## 第 10 页　外部评审与文献：框架没有新意（2 分钟）

- MAC（ICLR'26，动作块模型 + 行为样本拒绝采样）、NBDI（ICML'25，数据决定技能终止点）、MO2（离线 options + option 模型）、
  Wei 2023（可变长技能 + 抽象动力学）：**"模式 + 可变时长 + 数据定义终止 + 选项模型"作为框架已被覆盖**。
- 决定：把问题固定在"合成数据的价值"——**模型应该补充什么经验、这些经验进入学习器的哪一部分**——方法随证据调整。

## 第 11 页　数据价值研究：设计（1 分钟）

- 固定一个合成池（121k 条，真实数据选择器 + 学习模型 5 步 + 支撑惩罚），带注释：起点是否为决策状态、是否执行非主导模式、支撑度、真实环境重放误差。
- 只改三件事：数据进 critic 还是 actor；保留哪一类转移；换成状态匹配的真实数据（只改权重、无模型内容）。代码 `make_pool.py`、`pool_study.py`。

## 第 12 页　数据价值研究：结果（4 分钟，最重要的一页）

- **图**：`report-figs/fig6_data_value_study.png`（同 seed 配对差及 95% CI）；表：`$MBORL_DATA_ROOT/mode-dyna/pool-study/summary2.txt`。

| 配置 | 用模型？ | IQL | TD3+BC |
|---|---|---|---|
| 合成数据进两部分（固定池） | 是 | −3.1 [−17, 6] | −16 |
| 只进价值学习 | 是 | −10.0 | +2 |
| 只进策略提取 | 是 | **+7.5 [4.4, 10.2]，5/5** | −23 |
| **真实决策状态 + 被选模式的动作，只进 actor** | **否** | **+8.9 [6.5, 11.9]，5/5** | **+22.7 [15.1, 30.2]，5/5** |
| 同上但含 4 步模型状态 | 是 | +9.9 | −26 |
| 同上但两个模式均匀 | 否 | −0.7 | −41 |
| 只把真实数据重加权到决策状态 | 否 | −4.7 | −2 |

三条结论：
1. 合成数据**帮策略提取、伤价值学习**。
2. **不需要动力学模型**：无模型版本与含模型状态的版本没有可检测差别，TD3+BC 下无模型版本还更好。
3. **选择是全部效应**：均匀给两个模式、或只重加权都没有用；必须是由"真实数据上学的模式价值"选出的那个模式。

## 第 13 页　当前结论与相对原计划的变化（2 分钟）

- 机制：多模态离线数据上，IQL / TD3+BC 的瓶颈在**决策状态上的策略提取**，学习器自带的 advantage 加权分不开两个模式。
- 方法（无模型、插件式）：真实数据上学模式价值 → 在数据双峰的状态上采被选模式的动作 → 加入 actor 训练集，critic 不动。
  IQL 82 → 91，TD3+BC 55 → 78；对照 LOM（oracle）69.7、学到的 LOM 分层部署 84.5。

| 原计划 | 现状 |
|---|---|
| RQ1 提交式 rollout | 三组独立测试否定（D4RL 闭环、阶段 1 D<C、提交代价单调） |
| RQ2 模式自适应惩罚 | 分歧类惩罚无效，支撑类有效；但最终方法不需要模型，惩罚退出主线 |
| RQ3 切换规则 | 不是性能杠杆；只在学习模型下起支撑约束作用 |
| model-based 主张 | 在本测试床上没有超出无模型版本的证据，接受 |

## 第 14 页　局限与下一步（2 分钟）

局限：自建 toy 环境；模式是 oracle 风格控制器；单一覆盖度（ρ=0.1）；TD3+BC 在此任务方差大。

下一步：
1. 第三批对照（进行中）：全起点 vs 决策状态；被选模式的**真实**动作（LOM 式重加权）vs 采新动作；更锐的 IQL 温度能否替代；增强量是否饱和。——检验结论能否进一步收缩。
2. 阶段 3：用学到的 MDN 分量替换 oracle 控制器（不再需要动力学模型，成本低）。
3. 外部任务：OGBench PointMaze 单任务、antmaze-diverse、walker2d-medium-replay / mixed；基线 LOM、IQL、IDQL/SfBC 类"行为样本 + 价值重采样"。
4. 定位：Park et al. 2024 "Is value learning the bottleneck" 指出策略提取是瓶颈之一；本工作给出多模态数据上的具体实例与修法。

---

## 备用页（被问到时再翻）

- B1 D4RL 各诊断的完整表格：checkpoint 2.2–2.11。
- B2 阶段 1 去混淆：ε=0 下切换粘性仍单调；随机选模式 = B（`phase1-controls/`，checkpoint 0.5b）。
- B3 阶段 2 全部惩罚组合与 h=5 / h=20（`phase2*/summary*.txt`，checkpoint 0.5e–0.5g）。
- B4 模型数据能否帮选择器：修正自举后最佳也只与真实数据选择器持平（checkpoint 0.5j）。
- B5 块模型（模式条件 vs 动作条件 vs 一步自回归）：块模型 n 步误差为一步模型的 1/3–1/8，但短视野物理结果本身选模式的正确率只有 0.64–0.77（checkpoint 0.5h–0.5j，`chunk_model.py` 输出）。
- B6 数据价值研究第一批全部子集（决策 / 跨模式 / 支撑高低 / 前两步）：`pool-study/summary.txt`，checkpoint 0.5n。

## 可能被问到的问题

- **"既然不需要模型，这还算 model-based 课题吗？"** 不算了，诚实说明：实验把增益来源定位到了策略提取，模型在本测试床上没有不可替代的作用；课题主线已改为"多模态离线数据上的策略提取"，若外部任务上模型 rollout 有额外增益（例如覆盖更差时），再把模型加回来。
- **"和 LOM 有什么区别？"** LOM 换学习器、所有状态做加权模仿；这里是插件式、只在决策状态、补新动作给任意学习器的 actor，critic 不动。第三批的"被选模式的真实动作"对照会直接给出差别有多大。
- **"自建环境太简单？"** 是，所以第 14 页的外部任务是下一步的第一优先；toy 的作用是把机制拆干净（真实动力学、真实标签、可计算的判据）。
- **"为什么 D4RL 花了那么多时间？"** 当时为了解释"加模型变差"，逐层排查评估器；事后看应更早转向受控环境。这段工作的产物（critic 粗糙度指标、公共随机数降噪、支撑 vs 分歧惩罚）在后面都用上了。

## 数据与文档位置汇总

| 内容 | 位置 |
|---|---|
| 全部进展与判断（逐批） | `experiments/mode_probe/validation/d4rl-2026-09-checkpoint.md`（第 0 节为新主线，第 2 节为 D4RL） |
| 阶段 1 设计 | `experiments/mode_probe/validation/phase1-design.md` |
| D4RL 正式实验 | `$MBORL_DATA_ROOT/mode-probe-runs/` |
| D4RL 诊断 | `$MBORL_DATA_ROOT/mode-probe-gates/{penalty-sweep,diagnose*,denoise,denoised-eval,bc-control,bellman,real-env-audit}/summary*.txt` |
| 自建环境数据与判据 | `$MBORL_DATA_ROOT/mode-dyna/fork_k3/{data.npz,criteria.json,model.json,pool_h5*.npz}` |
| 阶段 1 / 2 结果 | `$MBORL_DATA_ROOT/mode-dyna/{phase1,phase1-controls,phase2,phase2-h5}/` |
| 数据价值研究 | `$MBORL_DATA_ROOT/mode-dyna/pool-study/summary{,2,3}.txt` |
| 汇报图 | `$MBORL_DATA_ROOT/report-figs/fig1–fig6*.png`（`make_figures.py` 生成） |
| 代码 | `experiments/mode_probe/`（D4RL）、`experiments/mode_dyna/`（自建环境与数据价值研究） |

---

## 精简版：实验部分只讲两块（英文讲稿要点）

### Block 1 — Committing to a mode is worse than re-selecting it

公式页：
- Behaviour policy as a mixture of modes: \(\pi_b(a\mid s)=\sum_k \alpha_k(s)\,\pi_k(a\mid s)\)（自建环境里 \(\pi_k\) = 风格控制器，\(\alpha_k(s)\) = 该位置数据里各模式的频率）
- Mode-level rollout from \(s_0\sim\mathcal D\), length \(h\): \(a_t\sim\pi_{k_t}(\cdot\mid s_t)\), \(s_{t+1}\sim P(\cdot\mid s_t,a_t)\)
- Per-step re-selection: \(k_t\sim\zeta(\cdot\mid s_t)\ \forall t\)（\(\zeta=\alpha\) 时就是按行为策略滚）
- Commitment: \(k_0\sim\zeta(\cdot\mid s_0),\ k_t=k_0\ (0<t<h)\)
- 一般形式（决策间隔 \(n\)）：\(k_t=\zeta\text{-draw if } t \bmod n=0,\ \text{else } k_{t-1}\)
- 两种用途：(i) 生成合成数据训练 IQL/TD3+BC；(ii) 直接部署分层策略

图：fig3（C vs D；M1 的 β=0/0.5/1）+ fig4（部署 vs 数据，决策间隔 1/5/岔路口/20）。数字：C 89.1 vs D 77.9（D 低于不增强 82.5）；
TD3+BC 36.2 vs 5.8；M1 β=0/0.5/1：105/122/124；部署 每步 119.5、每 5 步 102.7、岔路口 99.3、每 20 步 19.7。

注意：最干净的对照是 C vs D（不涉及价值函数）。M1 系列的 hyper-Q 用 max 目标（学的是"每步可换"的价值），β 只改数据和执行；
M1-b0 的分层部署是整个 episode 只选一次。被问到时如实说明。

### Block 2 — Learning the mode value with a max Bellman target fails offline

公式页：
- LOM 的 hyper-Q（命题 1，不对模式自举）：\(Q_H(s,u)=\mathbb E_{a\sim\pi_u(\cdot\mid s)}\big[Q^{\pi_b}(s,a)\big]\)；LOM 把"直接用 Bellman 学"列为未来工作并指出外推风险
- 在带模式标签的离线转移 \((s,u,r,s')\) 上直接学：\(\mathcal L(\theta)=\mathbb E_{\mathcal D}\big[(Q_H^\theta(s,u)-y)^2\big]\)
  - max: \(y=r+\gamma(1-d)\max_{u'}\bar Q_H(s',u')\)
  - masked: \(y=r+\gamma(1-d)\max_{u'\in\mathcal U(s')}\bar Q_H(s',u')\)，\(\mathcal U(s')=\{u':\alpha_{u'}(s')\ge\tau\}\)
  - keep-mode（代码里叫 `sarsa`）: \(y=r+\gamma(1-d)\,\bar Q_H(s',u)\)，\(u\) 是本条转移自己的标签——"一直执行 u"的价值 \(Q^{\pi_u}\)，
    **不是** LOM 的目标（LOM：\(Q_H^{\zeta_b}(s,u)=\mathbb E_{a\sim\phi_u}[Q^{\pi_b}(s,a)]\)，\(Q^{\pi_b}\) 用数据中的下一动作做 SARSA，即"这一步选 u、之后按行为数据走"）。
    两者的对比尚未做过；本节只能说"LOM 建议的贪心 max 目标在离线下失败，限制自举到有数据的模式可修复"。
- 问题所在：在走廊里的 \(s'\) 只有一个模式有数据，另一个模式的 \(\bar Q_H(s',u')\) 从未被拟合，max 却会取到它，误差经自举传给所有前驱状态
  ——这是离线 RL 里 OOD 动作高估在"模式空间"的对应物，哪怕只有 2 个模式

图：**fig7**（不是 fig3/fig4）。fig3 里 M1 的 hier（119.5）作为正对照：同样的 max 目标，在真实动力学 rollout 让每个状态都有两个模式的数据时完全没问题。
数字：只用离线数据、max 目标的选择器部署 −50 / +22（不同运行之间差异极大，低于固定一种风格 ≈6）；masked 70–73（`lomq` 下不稳定）；sarsa 84–88.5 且稳定。
学习模型提供的覆盖不可信时，max 目标同样失败（−78，学会"穿墙"）。

fig7 里 `lomq` 的 max 柱若缺失，补跑（只用真实数据，几分钟一个 seed）：
`python -m experiments.mode_dyna.run_phase1 --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2 --arms lomq --learners iql --hyper-bootstrap max --seeds 0 1 2 3 4 --device cuda`
