# mode_dyna：阶段 1（全 oracle 的合成数据分布对比）

设计见 `experiments/mode_probe/validation/phase1-design.md`，方向重定见 checkpoint 第 0 节。
本包与 `mode_probe` 相互独立，纯 numpy 环境 + 最小 torch 学习器，不需要 MuJoCo / D4RL。

## 文件

| 文件 | 内容 |
|---|---|
| `fork_env.py` | 多岔路走廊：带惯性的 2D 质点，K=3 段隔墙，每段一条泥地通道（哪条由 episode 级比特决定并进入观测），向量化、可任意置态 |
| `behaviors.py` | 航点控制器 = 行为风格：`P_up` / `P_down` / `P_rand`；模式标签 = 下一堵墙将走的通道 |
| `make_dataset.py` | 生成数据集并检验四条判据，不过则拒绝写出（`--force` 覆盖） |
| `learners.py` | TD3+BC、IQL（确定性 actor + AWR）、BC；真实+合成混合缓冲区 |
| `rollouts.py` | C / D / E / B 臂的合成数据生成与诊断（撞墙率、岔路口切换率、OOD 距离） |
| `hyper.py` | M1-o：hyper-Q(s,k) + 带粘性的模式级 on-policy rollout；分层部署策略 |
| `run_phase1.py` | 臂 × 学习器 × seed 运行器，可续跑 |
| `summarize.py` | 汇总表（seed 均值、bootstrap CI、合成数据诊断） |

## 运行

```bash
cd /workspace/nas/mode-MBORL-exp && export MBORL_DATA_ROOT=/workspace/nas/mborl-data
# 任意有 numpy/torch 的环境即可（pixi shell 也行）

# 1. 数据集 + 四条判据（几秒）
python -m experiments.mode_dyna.make_dataset --output $MBORL_DATA_ROOT/mode-dyna/fork_k3

# 2. 先跑 lom 一个 seed，把 oracle 选择缓存（oracle_lom_choice.npy）算出来，避免多进程重复算
CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.run_phase1 \
    --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase1 \
    --arms lom --seeds 0 --device cuda

# 3. 全部臂，按 seed 分进程并行（网络很小，一张卡放 5 个进程没问题；主要开销在 CPU 侧的 env）
mkdir -p $MBORL_DATA_ROOT/mode-dyna/phase1
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase1 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase1/log_seed$s.txt 2>&1 &
done

# 4. 汇总（随时可跑）
python -m experiments.mode_dyna.summarize --output $MBORL_DATA_ROOT/mode-dyna/phase1 \
    | tee $MBORL_DATA_ROOT/mode-dyna/phase1/summary.txt
```

第一轮结果（2026-10-12）之后新增的对照（去混淆用）：

```bash
# (i) 模式级 on-policy 的收益里，多少来自"结构化探索"、多少来自"按 Q 选择"：M1r-* 用均匀随机选模式，没有 hyper-Q
# (ii) 粘性比较不受 ε-探索持续性干扰：--m1-epsilon 0（贪心粘性）
# 必须用单独的输出目录：M1-* 的臂名与第一轮相同，放进 phase1 会被当成已完成而跳过
mkdir -p $MBORL_DATA_ROOT/mode-dyna/phase1-controls
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase1-controls \
      --arms M1r-b0 M1r-b1 M1r-fork M1-b0 M1-b0.5 M1-b1 M1-fork --m1-epsilon 0 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase1-controls/log_seed$s.txt 2>&1 &
done
```

默认：`--arms A bc50 lom C D E B M1-b0 M1-b0.5 M1-b1 M1-fork --learners td3bc iql --steps 150000 --horizon 20
--synthetic-fraction 0.5 --synthetic-ratio 1 --refresh 2000 --eval-every 10000 --eval-episodes 500`。
每个运行 CPU 上约 9 分钟（GPU 更快）；全网格 ≈ 115 个运行。

## 读表

`score = 100·(回报 − 数据均值)/(最优路线 − 数据均值)`：0 = 和数据平均一样，100 = 每个起点都走对路线。
量程只有约 16 个回报单位，所以分数对回报很敏感，同时看 `return` 列。

| 列 | 含义 |
|---|---|
| `hier` | M1 的分层部署（hyper-Q 贪心选模式 + oracle 风格控制器）的分数；其他臂为 `-` |
| `syn.coll` | 合成转移中撞墙的比例（判据 c 在合成数据里的体现） |
| `switch` | 合成 rollout 在岔路口入口处"所选模式 ≠ 刚走过的通道侧"的比例——风格数据里几乎没有的拼接 |
| `ood_p90` | 合成下一状态到真实数据位置的最近距离的 90 分位 |
| `goal` | 合成转移中到达目标的比例 |

判读规则见 phase1-design.md 第 7 节：A″(bc50) 接近 100 → 环境太容易；D ≈ C → 一致性无用；E > D → 选择有效；
M1 中间 β 最好 → U 形；最好的模式臂 vs B（天花板）、vs lom（model-free 模式方法）。
