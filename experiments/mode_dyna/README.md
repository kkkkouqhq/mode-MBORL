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

## 阶段 2：学习的动力学（`--model`）

```bash
# 1. 训练集成模型（5 成员 x 200x3，20k 步，几分钟）；输出 model.pt 与 model.json（验证误差、开环误差）
CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.train_model \
    --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --device cuda

# 2. 无惩罚：五个合成臂都换成学习模型滚
mkdir -p $MBORL_DATA_ROOT/mode-dyna/phase2
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2 \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms C D E B M1-b1 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase2/log_none_seed$s.txt 2>&1 &
done
# 3.（h=20 无惩罚组结果之后，2026-10-15）第二批：
#    (a) 在支撑内的 M1 变体：M1-fork（只在岔路口换）与 M1-b0（起点选一次）——无惩罚
#    (b) 惩罚：B（= 标准 MOPO）与 M1-b1、M1-fork 各加 step / rollout / support 三种惩罚（目录自动带后缀）
#    (c) h=5 全套
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2 \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms M1-fork M1-b0 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase2/log_insupport_seed$s.txt 2>&1 &
done
for pen in step rollout support; do for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2 \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms B M1-b1 M1-fork --penalty $pen --penalty-coef 1 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase2/log_${pen}_seed$s.txt 2>&1 &
done; done
mkdir -p $MBORL_DATA_ROOT/mode-dyna/phase2-h5
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2-h5 \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms C D E B M1-b1 M1-fork M1-b0 --horizon 5 \
      --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase2-h5/log_none_seed$s.txt 2>&1 &
done
# 一次别起超过 10 个进程；汇总：
python -m experiments.mode_dyna.summarize --output $MBORL_DATA_ROOT/mode-dyna/phase2 | tee $MBORL_DATA_ROOT/mode-dyna/phase2/summary.txt
python -m experiments.mode_dyna.summarize --output $MBORL_DATA_ROOT/mode-dyna/phase2-h5 | tee $MBORL_DATA_ROOT/mode-dyna/phase2-h5/summary.txt
```

惩罚种类：`step` = MOPO（每转移扣 λ·集成分歧）；`rollout` = 同一 rollout 内分歧取平均后统一扣（模式级）；
`support` = 扣 λ·(1 − 下一状态所在位置格子的数据占有率)，占有率 = min(1, 格内数据数/10)——和分歧的区别是：
模型在数据完全没有的地方（墙里）可以"自信地错"，分歧抓不到，占有率抓得到。

第三批（2026-10-19，阶段 2 第二批结果之后）：**选择器只看真实数据、模型只负责组合**（E 的学习版），以及 E 本身加 support 惩罚：

```bash
for H in 5 20; do OUT=$MBORL_DATA_ROOT/mode-dyna/phase2$([ $H = 5 ] && echo -h5); for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $OUT --horizon $H \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms M1real-fork M1real-b1 E --penalty support --penalty-coef 1 \
      --seeds $s --device cuda > $OUT/log_real_sup_seed$s.txt 2>&1 &
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $OUT --horizon $H \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms M1real-fork M1real-b1 \
      --seeds $s --device cuda > $OUT/log_real_seed$s.txt 2>&1 &
done; done
# 另：重新跑一次 train_model（代码已加"模式排序保真度"诊断，不用重训也行：加 --steps 0 不支持，直接重训 20k 步几分钟）
```

第四批（2026-10-20，第三批结果之后）：第三批证明只看真实数据的 hyper-Q 用 `max` 自举是坏选择器（hier −50，低于任一风格），
原因是对状态上未观测到的模式做 max → 高估（经典离线外推）。改成 `sarsa` 自举（Q_H(s,k) = 提交到 k 的价值 = Q^{P_k}，即 E 用
oracle 算的那个量；本地 30k 步 hier 从 −98/−181 变成 85/83）或 `masked`（max 只在局部有数据的模式上取；80/86）。

```bash
# 学到的 LOM 基线（无合成数据）+ 学到的 E（选择器只看真实数据，模型只组合）± support，两种自举，两个视野
for bs in sarsa masked; do
  for H in 5 20; do OUT=$MBORL_DATA_ROOT/mode-dyna/phase2$([ $H = 5 ] && echo -h5); for s in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
        --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $OUT --horizon $H --hyper-bootstrap $bs \
        --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms M1real-fork M1real-b1 --penalty support --penalty-coef 1 \
        --seeds $s --device cuda > $OUT/log_real_sup_${bs}_seed$s.txt 2>&1 &
  done; done
  for s in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
        --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase2 --hyper-bootstrap $bs \
        --arms lomq --learners iql --seeds $s --device cuda > $MBORL_DATA_ROOT/mode-dyna/phase2/log_lomq_${bs}_seed$s.txt 2>&1 &
  done
done
# 选择器能不能看模型数据（MAC 允许）？同样的自举修正下直接对比：M1-fork（真实+模型数据）vs M1real-fork（只真实）
for bs in sarsa masked; do for H in 5 20; do OUT=$MBORL_DATA_ROOT/mode-dyna/phase2$([ $H = 5 ] && echo -h5); for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $OUT --horizon $H --hyper-bootstrap $bs \
      --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --arms M1-fork --penalty support --penalty-coef 1 \
      --seeds $s --device cuda > $OUT/log_m1_sup_${bs}_seed$s.txt 2>&1 &
done; done; done
# 目录名带 ~sarsa / ~masked 后缀；lomq 的 hier 列就是"学到的 LOM"的部署分数
# 模式排序保真度（train_model 新版同时报告"回报差"与"前进距离差"）与模式块模型对比：
python -m experiments.mode_dyna.chunk_model --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz \
    --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --chunk 5 20 --device cuda
```

第五批（2026-10-21）：**真实动力学下比较决策时机规则**——数据定义终止（只在数据集本身双峰的位置重选，τ∈{0.05,0.1,0.2}）
vs 每步（b1）/ 固定 5 步（n5）/ 几何岔路口（fork），与 phase1-controls 同设置（ε=0、max 自举），同时报告每 episode 决策次数与切换次数：

```bash
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.run_phase1 \
      --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase1-controls \
      --arms M1-data0.05 M1-data0.1 M1-data0.2 --m1-epsilon 0 --learners iql --seeds $s --device cuda \
      > $MBORL_DATA_ROOT/mode-dyna/phase1-controls/log_data_seed$s.txt 2>&1 &
done
python -m experiments.mode_dyna.summarize --output $MBORL_DATA_ROOT/mode-dyna/phase1-controls --paired-ref M1-b1
# `--paired-ref <臂>` 打印同 seed 配对差及 CI；末尾表给出各分层策略每 episode 的决策次数 / 切换次数
```

新增列（只在 `--model` 下有值）：`err@5 / err@20` 把合成动作序列在真实模拟器里从同一起点重放后的状态误差
（归一化范数）；`trueColl` 真实模拟器在这些序列上会撞墙的比例（数据里没有撞墙样本，模型学不到墙，
这是最主要的模型误差来源）；`rGap` 合成每步奖励 − 真实每步奖励（正 = 模型乐观，已扣除到达奖励；带惩罚时为负）；`unc` / `sup` 合成转移的平均分歧 / 平均数据占有率。

判读：M1-b1 对 B 的差距 ≥ 阶段 1 的 20 分 → H1 成立；B 需要惩罚而 M1-b1 不需要 → RQ2′ 第一问成立；
`+rollout1` 优于 `+step1` → 模式级悲观有依据。阶段 1 的 A / bc50 / lom 不用重跑，直接对照。

## 数据价值研究（2026-10-21 起的主线）：+12 分从哪里来

固定问题：**有限离线覆盖下，怎样生成有用的局部行为分支，并控制它们在价值学习与策略学习中的误差传播？**
第一步不改任何生成器，只固定一个合成池，改变"数据进入哪个模块 / 保留哪一类转移 / 换成状态匹配的真实数据"。

```bash
# 1. 固定合成池（选择器 = 真实数据 sarsa hyper-Q，训练一次；模型 h=5；fork 切换；支撑惩罚），带注释与真实影子池
CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.make_pool \
    --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt \
    --output $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5.npz --device cuda

# 2. 模块使用对照 + 子集消融 + 真实重采样对照（同一池、同一训练步数、同一批次构成；每个配置 2 学习器 x 5 seeds）
P=$MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5.npz; D=$MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz; OUT=$MBORL_DATA_ROOT/mode-dyna/pool-study
mkdir -p $OUT
pstudy() { CUDA_VISIBLE_DEVICES=0 nohup python -m experiments.mode_dyna.pool_study --data $D --pool $P --output $OUT --device cuda "$@" > $OUT/log_$(echo "$@" | tr ' -' '__').txt 2>&1 & }
pstudy --use none
pstudy --use both   --subset all
pstudy --use value  --subset all
pstudy --use policy --subset all
pstudy --use both   --subset all --shadow            # 状态匹配的真实重采样：只改权重，无模型内容
pstudy --use both   --subset decision                 # 只保留从决策状态出发的 rollout
pstudy --use both   --subset nondecision
pstudy --use both   --subset cross                    # 只保留执行非主导模式的转移
pstudy --use both   --subset same
pstudy --use both   --subset cross_decision        # 决策状态上的反事实分支
pstudy --use both   --subset cross_nondecision     # 通道内执行另一模式（真实环境里会撞墙，模型不知道）
pstudy --use both   --subset first2                   # 只保留每条 rollout 的前 2 步
pstudy --use both   --subset rest2
pstudy --use both   --subset highsup
pstudy --use both   --subset lowsup
# 汇总（配对差以 pool-none 为参照）
python -m experiments.mode_dyna.summarize --output $OUT --paired-ref pool-none | tee $OUT/summary.txt
```

读法：`pool-both-all` 应复现 ≈ +12（IQL）；`value` vs `policy` 回答"数据改善的是价值学习还是策略提取"；
`shadow` 回答"是否只是样本权重移向这些状态"；子集消融回答"价值集中在哪类转移"（注意子集更小但批次构成相同，
删除的是多样性不是数量；若 `decision` 或 `cross` 单独就能拿到大部分增益，说明收益集中在少数反事实分支）。

### 数据价值研究第二批（2026-10-22，第一批结果之后）

第一批：固定池 `both-all` **没有复现** +12（IQL −3.1）；`decision` 子集 +10.8（5/5）、`policy-only` +7.5（5/5）、`value-only` −10；
`shadow`（全池）= `both-all`。要分开三件事：新鲜度（在线配方每 2000 步刷新）、重加权（影子池）、模块。

```bash
D=$MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz; M=$MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt; OUT=$MBORL_DATA_ROOT/mode-dyna/pool-study
# (a) 再生成 4 个不同 seed 的池（同一选择器配方）+ 1 个随机选模式的池（分支覆盖池）
for s in 1 2 3 4; do CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.make_pool --data $D --model $M --seed $s \
    --output $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s$s.npz --device cuda; done
CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.make_pool --data $D --model $M --seed 9 --random-modes \
    --output $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_rand.npz --device cuda
PS="$MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s1.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s2.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s3.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s4.npz"
P=$MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5.npz; PR=$MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_rand.npz
pstudy() { gpu=$1; shift; CUDA_VISIBLE_DEVICES=$gpu nohup python -m experiments.mode_dyna.pool_study --data $D --output $OUT --device cuda "$@" > $OUT/log2_$(echo "$@" | tr ' -/' '___' | tail -c 80).txt 2>&1 & }
# (b) 新鲜度：5 个池组成流，每 2000 步刷新 1/10（= 在线配方的刷新节奏，但选择器固定）
pstudy 0 --pool $PS --refresh 2000 --use both   --subset all
pstudy 0 --pool $PS --refresh 2000 --use policy --subset all
# (c) decision 子集的对照：影子（只重加权到决策状态；近邻替换，状态与动作都变，是近似对照）、同尺寸随机子集、
#     same_decision（分开"same 本身就好"与"需要两个分支"）
pstudy 1 --pool $P --use both   --subset decision --shadow
pstudy 1 --pool $P --use both   --subset random0.14
pstudy 1 --pool $P --use both   --subset same_decision
pstudy 1 --pool $P --use policy --subset decision
# (e) 模型到底在哪一步起作用（全部 --use policy，actor 只看 (s,a)，advantage 来自真实数据 critic）：
#     first1&decision = 真实决策状态 + 模式控制器动作，完全不用动力学模型；decision = 含模型生成的后续状态
pstudy 2 --pool $P  --use policy --subset "first1&decision"          # 选中分支，无模型
pstudy 2 --pool $PR --use policy --subset "first1&decision"          # 两个分支，无模型
pstudy 2 --pool $P  --use policy --subset "first2&decision"          # + 1 步模型状态
pstudy 2 --pool $P  --use policy --subset random0.03                 # first1&decision 的同尺寸随机对照
pstudy 3 --pool $P  --use policy --subset decision --shadow
# (d) 分支覆盖池（随机选模式，两个分支都生成）
pstudy 3 --pool $PR --use both   --subset all
pstudy 3 --pool $PR --use both   --subset decision
pstudy 3 --pool $PR --use policy --subset decision
python -m experiments.mode_dyna.summarize --output $OUT --paired-ref pool-none | tee $OUT/summary2.txt
```

### 数据价值研究第三批（2026-10-23，第二批结果之后：模型不是必需的，增益 = 决策状态上被选中模式的动作喂给 actor）

```bash
D=$MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz; P=$MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5.npz; OUT=$MBORL_DATA_ROOT/mode-dyna/pool-study
pstudy() { gpu=$1; shift; CUDA_VISIBLE_DEVICES=$gpu nohup python -m experiments.mode_dyna.pool_study --data $D --output $OUT --device cuda "$@" > $OUT/log3_$(echo "$@" | tr ' -/&' '____' | tail -c 80).txt 2>&1 & }
# (f) "只在决策状态"是否必要：同样的无模型动作增强放到全部起点 / 非决策起点
pstudy 0 --pool $P --use policy --subset first1
pstudy 0 --pool $P --use policy --subset "first1&nondecision"
# (g) 与 LOM 式重加权的直接对照：决策状态上、同一被选模式的**真实**动作（不采新动作）
pstudy 1 --pool $P --use policy --subset "first1&decision" --shadow-mode-match
# (h) 更锐的 AWR 能否替代：真实数据 + IQL β∈{10,30}
pstudy 1 --pool $P --use none --iql-beta 10 --learners iql
pstudy 1 --pool $P --use none --iql-beta 30 --learners iql
# (i) 增强量：决策状态上每个起点只有 1 个动作样本；把 5 个池的 first1&decision 合并（5 倍样本，不刷新）
PS="$P $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s1.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s2.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s3.npz $MBORL_DATA_ROOT/mode-dyna/fork_k3/pool_h5_s4.npz"
pstudy 2 --pool $PS --use policy --subset "first1&decision"            # 目录名带 -stream5（这里不刷新，只是 5 倍池）
python -m experiments.mode_dyna.summarize --output $OUT --paired-ref pool-none | tee $OUT/summary3.txt
```
