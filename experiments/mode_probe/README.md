# Mode-aware 决策的受控验证

这组实验是**立项前的机制检验**，不是一个已经证实有效的新算法。
它在 `modev0` 分支的基础上新增独立实验目录，原来的五阶段实现保留在仓库根目录的 `mode_v0/` 作为历史参考。
训练与测试均不需要 domain 标签；正式数据路线是 **D4RL，不是 Minari**。

## 1. 实际检验什么

“model-based 加上 mode-aware 是否更好”过于宽泛，也不是无人做过的组合。
本实验把它拆成三个可被否定的问题：

1. **候选覆盖**：固定 K 个候选动作时，按模式分配预算，是否比按原混合权重随机抽样更好？
2. **决策单位**：使用完全相同的候选动作和模型回报样本时，按模式的平均价值选一个动作分布，是否优于直接选评分最高的动作？
3. **误差敏感性**：上述差异在真实动力学与学习动力学下是否不同？收益是否仅存在于采样不足或模型误差较大的条件？

一个有用的数学约束：对于同一组精确候选动作价值，最大动作价值不小于任意分组的平均值。
因此不能预先声称“按模式平均”具有普遍的优化优势。它可能带来的是覆盖、正则化、抗估计噪声或闭环执行收益。
如果准确评分下已有简单动作级规划足够好，mode-aware 没有额外收益也是有效结论。

### 五个实验组

- `unimodal_action`：将同一个 GMM 在 tanh 前空间做矩匹配成单高斯，再采样 K 个候选并选择最大评分。这是**分布族对照**，不能单独证明 mode 标签的价值。
- `mixture_action`：按 GMM 原混合权重抽 K 个动作，选择最大评分。它已经有多模态行为先验，但没有显式模式级决策。
- `stratified_action`：给可用模式近似均分 K 个候选，仍选择最大评分。与上一组的差别是**候选覆盖**。
- `mode_average`：复用 `stratified_action` 的候选与全部 rollout 样本，按组平均后选模式；执行该模式的一个**独立新样本**，不再偷偷选最大价值粒子。
- `mode_lcb`：在模式平均上减去 `lcb_coef * SE`。SE 按“先对同一初始动作的 P 条轨迹平均，再跨初始动作计算”估计。这只是 **Monte Carlo 保守评分启发式**，不控制共享模型偏差，不是经过校准的置信下界。

所有方法使用同一个冻结的行为模型、动力学集成和 FQE critic；没有额外 actor，也没有蒸馏步骤。
主消融是 `stratified_action - mixture_action` 和 `mode_average - stratified_action`，不能只比较最后一组与单高斯。

## 2. 评分目标和公平性

每个候选的第一步动作固定；从第二步起，所有方法都跟随同一个冻结的行为策略。
H 步后使用该行为策略的 FQE 值，按动作采样求期望，不用 `Q(s, mean_action)` 替代。

因此，这里没有跨状态保持 MDN 分量编号，不声称在学习持续技能。
在精确模型和精确 FQE 下，各 H 估计相同的“第一步动作 + 行为续期”目标；H 改变的是估计误差权衡，**不是自动获得更长远的策略目标**。
闭环部署会在每一步重新计算动作，最终部署回报单独测量，不把参考策略价值当成部署策略的精确价值。

- 同一状态、seed、H 下，后三组的候选动作和回报张量逐元素相同。
- 每次决策的分配预算固定为 `K * P * H` 个模拟转移；H=0 时为 `K * P` 个 Q 调用。
- 若开启末端值，还使用 `K * P * tail_samples` 个末端 Q 调用。
- 日志记录分配的模拟转移数、Q 调用数、闭环步数和规划用时。终止较早的 episode 总调用数自然更少；不同 H 的成本也不同。
- 计数是模拟转移数量，不是 ensemble member 前向次数；学习模型每次预测会调用全部集成成员。
- 每条粒子的集成成员在整个 rollout 内固定；环境随机噪声每步重新采样。
- 模型奖励惩罚的状态项与奖励项分开设置；默认均为 0，用来隔离模式结构的作用。
- `min_mode_weight` 默认 0.01，所有候选生成组使用相同阈值，并总是保留最大权重分量。阈值不等于数据支撑证明，正式实验需做 0/0.01 等敏感性检查。
- `mode_lcb` 要求每个可用模式至少两个初始候选；`candidates >= 2 * modes` 是足够条件。

## 3. 安装与正确性测试

从仓库根目录运行。Python 3.10+；核心依赖不包含 Gym/D4RL/MuJoCo。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r experiments/mode_probe/requirements.txt
python -m pytest -q experiments/mode_probe/tests
```

若在已有的旧 D4RL 环境中安装，请遵守该环境已有的 NumPy/PyTorch 版本约束，不要盲目升级。
程序只在导入 D4RL 数据集或做 MuJoCo 闭环评估时加载 Gym/D4RL。

测试覆盖：episode/reset 边界、timeout 的 bootstrap、缺失真实 terminal s' 的模型损失掩码、动作缩放、episode 留出、tanh 密度一致性、后三组候选/评分完全共享、预算一致、Monte Carlo 标准误、终止后不 bootstrap、精确 H=1 与 Q 的一致性、完整训练/保存/读取、权重冻结和按 pipeline seed 配对统计。

## 4. 先跑真正不依赖 MuJoCo 的实验

### 导航任务

同一个二维点质量 MDP，两条路绕过墙体。目标是到达 `(0,2)`；碰墙失败。
两条路都可行，右侧前进有小幅奖励。`right_probability` 控制数据采集策略在起点附近选择右路的频率。
这只是一个有已知机制的诊断环境，不能代表 D4RL，也没有预设某种方法必须成功。

`--behavior oracle` 使用显式的双模式参考策略，隔离行为建模误差。
`--behavior learned` 在完全相同数据上训练 MDN，用来检查模式学习是否破坏潜在收益。
两种设置分别输出，不合并统计。

### 几十秒到数分钟级的冒烟配置（取决于硬件；分数不能用于下结论）

```bash
python -m experiments.mode_probe toy \
  --output runs/smoke \
  --data-episodes 40 --seeds 0 1 \
  --hidden 32 --members 3 --batch-size 64 \
  --behavior-steps 80 --dynamics-steps 120 --critic-steps 120 \
  --horizons 1 5 --candidates 8 --particles 2 \
  --eval-episodes 3 --no-tail \
  --diagnostic-states 4 --reference-particles 32
```

`--no-tail` 去掉末端 critic，仅比较有限 H 步回报，用来隔离 FQE 误差；不能与 H=0 同用。
这个配置虽然仍训练并保存 critic，但不在评估中使用它。

### 完整一些的诊断配置

```bash
python -m experiments.mode_probe toy \
  --output runs/toy-analytic-rare \
  --behavior oracle --right-probability 0.1 \
  --seeds 0 1 2 3 4 --data-episodes 500 \
  --horizons 3 8 12 --no-tail \
  --candidates 20 --particles 8 --eval-episodes 30 \
  --diagnostic-states 32 --reference-particles 256

python -m experiments.mode_probe toy \
  --output runs/toy-learned-rare \
  --behavior learned --right-probability 0.1 \
  --seeds 0 1 2 3 4 --data-episodes 500 \
  --horizons 0 1 3 5 \
  --candidates 20 --particles 8 --eval-episodes 30 \
  --diagnostic-states 32 --reference-particles 256
```

再分别更改 `right_probability` 为 0.5、`candidates` 为 10/40、`particles` 为 2/16；每个设置用新输出目录。
不同 M 必须重新训练行为模型并确保总候选预算可比。
oracle 模型、analytic 行为、no-tail 条件下没有学习误差；pipeline seed 仍改变规划随机数，避免把完全重复的 oracle 运行当成独立训练重复。

### 读懂输出

- `data.npz`：固定离线数据；各训练种子共用同一份数据。
- `seed_N/bundle.pt`：该 seed 的行为、动力学与 critic，以及数据/代码 SHA256、运行库版本、配置、归一化统计和验证 episode ID。
- `seed_N/bundle.training.json`：MDN/动力学验证 NLL 与 critic 训练 TD 误差。
- `seed_N/evaluation/episodes.jsonl`：每条评估 episode 的回报、成功率、调用预算与用时。
- `seed_N/evaluation/decisions.jsonl`：仅 toy 的真实动力学排序诊断，H=0 不输出这个诊断。
- `summary/summary.csv`、`summary/summary.json`：各组结果，以及相对 mixture/stratified 基线的配对差值。
- `summary/returns.png`：可直接查看的实验图。

排序诊断在固定初始候选集上，用更大 P 和真实动力学重新估值。
动作组报告该候选集内的 action regret；模式组报告该候选集分组均值的 mode regret。两类 regret 的决策空间不同，不能横向当作同一指标比较。
参考仍有 Monte Carlo 误差，使用相同 H、参考策略、末端 critic；它不是 Q*，也不是部署策略的无限期价值。
参考计算不进入训练、动作选择或超参数选择。H=0 不使用动力学，仅以 `critic` 对照报告一次，不重复作为 oracle/learned 结果。
对真实 D4RL 没有实现任意状态恢复到模拟器，因此不会伪造“真实 Q/真实排名”。

## 5. D4RL 数据导入

优先使用现有的可复现 Linux D4RL/MuJoCo 环境。此项目不将 Minari 的 v5 数据冒充旧 D4RL v2。
仅支持已明确实现终止规则的 HalfCheetah、Hopper、Walker2d。

### 已安装 D4RL

```bash
python -m experiments.mode_probe prepare \
  --env hopper-medium-expert-v2 --output runs/hopper-me/data.npz
```

### 已有原始 HDF5，不在这台机器上运行 MuJoCo

```bash
python -m experiments.mode_probe prepare \
  --raw /path/to/hopper_medium_expert-v2.hdf5 \
  --output runs/hopper-me/data.npz
```

要求原始数据仍保持时间顺序，至少含 `observations/actions/rewards/terminals`。
若没有 `timeouts`，必须明确传入 `--max-episode-steps 1000` 等与采集环境一致的上限。
已被打乱的 transition 文件不能这样重建 episode；先在上游恢复真实边界。

数据处理规则：

- 若有可信的 `next_observations`，timeout 的真实末端观测保留，timeout 不作为吸收终止。
- 若没有 `next_observations`，只在同一 episode 内平移 observation；缺少真实 s' 的 timeout transition 被丢弃。
- 缺少真实 s' 的 terminal transition 保留奖励与 terminal 标签，模型的 delta loss 被掩码，FQE 不 bootstrap。占位 observation 不作为动力学目标。
- 保存 `episode_ids`，按整个 episode 划分训练/验证；归一化只用训练部分。
- 动作以逐维上下界映射到 [-1,1]；raw 文件默认上下界为 -1/1，其他范围需显式指定。
- 不需要 `next_actions`；critic 评估的是冻结 MDN 行为策略，下一动作从这个策略采样，不跨 reset 拼接 SARSA。
- FQE 对生成动作仍可能有外推误差；它不是天然安全的 in-sample value，不声称严格复现 LOM。

## 6. D4RL 训练与评估

```bash
python -m experiments.mode_probe train \
  --data runs/hopper-me/data.npz --env-key hopper \
  --output runs/hopper-me/seed_0/bundle.pt \
  --seed 0 --device cuda --modes 5

python -m experiments.mode_probe evaluate \
  --checkpoint runs/hopper-me/seed_0/bundle.pt \
  --env hopper-medium-expert-v2 --device cuda \
  --output runs/hopper-me/seed_0/evaluation \
  --horizons 0 1 3 5 --candidates 20 --particles 4 --eval-episodes 20
```

完整的 5-seed 执行入口（必须在已配置 D4RL 的环境中）：

```bash
PROBE_DEVICE=cuda bash experiments/mode_probe/run_d4rl.sh \
  hopper-medium-expert-v2 runs/d4rl-hopper-me
```

多任务 x 多 seed 的批量入口（按 GPU 轮转分配，可中断后用同一命令续跑）：

```bash
export MBORL_DATA_ROOT=/path/to/nas/mborl-data          # 结果写到 $MBORL_DATA_ROOT/mode-probe-runs
PROBE_PYTHON=/path/to/.pixi/envs/default/bin/python \
  bash experiments/mode_probe/run_all_d4rl.sh          # 默认 6 个 medium-expert/medium-replay 任务 x 5 seeds
ENVS="hopper-medium-replay-v2" SEEDS="0" EVAL_ARGS="--horizons 1 --eval-episodes 2" \
  bash experiments/mode_probe/run_all_d4rl.sh          # 先用这种小配置做冒烟
```

冒烟时若缩减 `--candidates`，需保持 `candidates >= 2 * modes`（默认 `--modes 5` 即至少 10），否则 `mode_lcb` 会报错中止。
某个 (task, seed) 失败时其 `evaluation/` 会被改名为 `evaluation.failed.<时间>` 并留下 `FAILED` 标记，不会进入汇总；修复后用同一命令重跑即可。

`--horizons 0` 是共享行为 FQE 的无模型评分对照，**不是官方 LOM 复现**。
要宣称优于 LOM，仍需独立运行官方实现并对齐数据、评估和训练预算。
这里也没有声称完整复现 MOPP/CBOP。

逐步在线规划的评估可能很耗时，尤其多个 H/方法/seed 的完整 sweep。
先用 2 个评估 episode 检查环境和日志，再运行预先确定的正式配置；记录所有设置，不能根据测试回报挑选 checkpoint。
各组共享模型容量、上游训练和每次决策采样预算；不同 pipeline seed 则重新训练所有学习模块。
正式研究至少 5 个 pipeline seed，条件允许用 10 个，并考虑额外的数据采集 seed；当前置信区间只描述给定离线数据下的 pipeline 随机性。

## 7. 结论规则（先约定，再看结果）

1. 只有 `unimodal_action -> mixture_action` 提升：说明多峰行为先验有价值，不能证明显式模式级决策有价值。
2. 只有 `mixture_action -> stratified_action` 提升：主要证据是候选覆盖/分配；检验增加普通采样预算是否就能消除差距。
3. `mode_average` 相对 `stratified_action` 的配对差值稳定为正：才进一步研究按模式平均的稳定性、选择偏差和执行分布机制。注意这不是自动证明新算法普遍更好。
4. oracle 好、learned 差：检查学习模型、支持度、评分偏差和 H；不要直接归因于“模式无用”。
5. 仅 analytic behavior 好、learned MDN 差：先解决模式学习质量。
6. 随预算增加收益消失：研究命题可能应定位为计算效率，而不是更高性能上限。
7. 只有 toy 好、D4RL 不好：不做普遍性结论。toy 是机制诊断，D4RL 也不能穷尽所有多模态问题。

汇总以 pipeline seed 为统计单位；先平均每个 seed 的 episode，再 bootstrap seed 均值。
配对比较要求相同 seed 与评估 episode，拒绝重复结果和错误配对。
单 seed 不输出置信区间；少 seed 的 bootstrap 区间仍不稳定，不能把区间当成显著性保证。

## 8. 相关工作与创新边界

实现的本地测试与小规模端到端运行见[验证记录](validation/README.md)；它们不是正式性能结论。

- [LOM, ICLR 2025](https://arxiv.org/abs/2412.03258)：多模态行为建模与模式选择。
- [MOPP, IJCAI 2022](https://www.ijcai.org/proceedings/2022/516)：行为先验引导的模型规划与轨迹裁剪。
- [CBOP, ICLR 2023](https://arxiv.org/abs/2210.03802)：模型价值扩展、不确定性与保守性。
- [GOPlan](https://arxiv.org/abs/2310.20025)：目标条件的多模态行为先验和模型规划。

本代码验证的是能否找到超越这些已有组合的具体机制；没有使用“无人做过”作为立项理由。
