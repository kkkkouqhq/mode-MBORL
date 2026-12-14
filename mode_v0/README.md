# offline-rl-multimodal

多模态(异质)离线强化学习课题的最小验证实现 (MoMBO minimal)。

核心思想: 在 LOM (ICLR 2025) 的 "GMM 行为建模 + 模式选择 + 加权模仿" 框架上,
把一步的 hyper Q 模式评估替换为**基于学习到的 dynamics 模型的 H 步提交式 rollout 评估**。
`--horizon 0` 退化为 LOM 式一步评估, 作为同代码库内的严格对照基线。

数据用 Minari (D4RL 的官方后继), Windows 原生可跑, 与本机已有的
`TD3+BC_minari` / `mode_ood_test` 项目同一技术栈。

## 安装

```powershell
pip install -r requirements.txt
```

## 流水线

分五个阶段, 每阶段产物落盘 (`artifacts/`), 可独立重跑。前三个模型阶段
(MDN / dynamics / critic) 只需跑一次, 之后可以反复用不同 horizon/种子跑阶段 4。

```powershell
# 0. 下载并混合数据集 (medium + expert = 异质多模态数据, 等价 D4RL medium-expert)
python 00_prepare_data.py --dataset_ids mujoco/hopper/medium-v0 mujoco/hopper/expert-v0

# 1. 训练 MDN 行为模型 (LOM 第一步)
python 01_train_behavior_mdn.py --num_modes 5

# 2. 训练概率动态模型集成 (MOPO 配方)
python 02_train_dynamics.py

# 3. SARSA 训练 Q^{pi_b} (LOM Eq.16)
python 03_train_critic.py

# 4. 核心对比: 多步模式评估 vs LOM 式一步评估 (先各跑 1 个种子看趋势)
python 04_train_policy.py --horizon 5 --seed 0
python 04_train_policy.py --horizon 0 --seed 0

# 5. 画对比图
python 05_plot_results.py
```

结论性实验请每个设置跑 >=4 个种子 (`--seed 0/1/2/3`), 离线 RL 单种子结果不可信。

## 关键参数 (04_train_policy.py)

| 参数 | 默认 | 说明 |
|---|---|---|
| `--horizon` | 5 | 0 = LOM 基线; H>0 = H 步提交式 rollout |
| `--penalty_coef` | 1.0 | 模型分歧惩罚系数 (固定, 最小版本; 模式感知版是下一步工作) |
| `--beta` | 5.0 | advantage 温度 (与 LOM 一致) |
| `--num_modes` (阶段1) | 5 | GMM 分量数 M |

## 换环境 / 换数据组合

```powershell
# walker2d
python 00_prepare_data.py --dataset_ids mujoco/walker2d/medium-v0 mujoco/walker2d/expert-v0
# 之后阶段 1-4 重跑即可 (artifacts 会被覆盖, 换环境前先备份或清空 artifacts/)
```

可用数据集 ID 列表: `python -c "import minari; print(minari.list_remote_datasets().keys())"`

## 快速冒烟测试 (先跑通全流程, 约 10-20 分钟)

```powershell
python 00_prepare_data.py
python 01_train_behavior_mdn.py --steps 5000
python 02_train_dynamics.py --steps 5000
python 03_train_critic.py --steps 10000
python 04_train_policy.py --horizon 5 --steps 5000 --eval_freq 2500
python 04_train_policy.py --horizon 0 --steps 5000 --eval_freq 2500
python 05_plot_results.py
```

冒烟测试的分数没有意义, 只用于确认流水线无报错。跑通后再用默认步数正式训练。

## 注意事项

- Minari 的 mujoco 数据集基于 gymnasium v5 环境, 与老 D4RL (mujoco-py v2) 不同,
  归一化分数与 LOM 论文的数字**不可直接比较**, 只能做同代码库内的相对比较
  (H=0 vs H>0 正是这种比较, 这是实验设计上有意为之)。
- `termination_fn` 目前支持 hopper / walker2d / halfcheetah。换其他环境需要在
  `common.py` 中补终止条件。
- 首次运行会下载数据集到 `~/.minari`, hopper medium+expert 约几百 MB。

## 与研究计划的对应

本仓库 = 研究计划第 4 步的"最小版本": 固定惩罚系数的多步模式评估。
验收标准: H>0 在混合数据上的归一化分数不低于 (期望高于) H=0 基线。
后续迭代: 模式感知惩罚 lambda_mode → 超策略与切换代价 → 模式级缝合。
