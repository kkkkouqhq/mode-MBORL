# mode-MBORL

## LOM(ICLR 2025)复现指南

本仓库提供论文 [Learning on One Mode: Addressing Multi-modality in Offline Reinforcement Learning](https://openreview.net/forum?id=upkxzurnLC)(官方代码 [MianchuWang/LOM](https://github.com/MianchuWang/LOM))的完整复现环境,基于 [pixi](https://pixi.sh) 管理,无需 root 权限,适合实验室 GPU 服务器 + NAS 存储的场景。

环境已在 Linux x86_64 上完整验证:mujoco-py 2.1.2.14 编译通过、D4RL 数据集下载与加载正常、LOM 训练可正常启动(Python 3.9 / torch 2.3.0+cu121 / gym 0.23.1 / d4rl master,与论文要求一致)。

### 一、快速开始

```bash
# 1. 安装 pixi(如果服务器上还没有)
curl -fsSL https://pixi.sh/install.sh | bash
source ~/.bashrc

# 2. 克隆本仓库并安装环境(全部装在 ./.pixi 下,不污染系统)
git clone <本仓库地址> && cd mode-mborl
pixi install

# 3. 一次性初始化:下载 MuJoCo 2.1.0、克隆 LOM(固定 commit e7cf8a3)、
#    安装 d4rl + mjrl、触发 mujoco-py 编译
pixi run setup

# 4. 自检(依赖导入 + 环境 rollout;check-data 会额外下载一个数据集验证)
pixi run check
pixi run check-data

# 5. 配置 NAS 路径(数据集、日志、checkpoint 全部落在 NAS 上)
export LOM_NAS_ROOT=/mnt/nas/$USER/lom     # 改成你的 NAS 挂载点
# 建议写进 ~/.bashrc

# 6. 单个任务训练:pixi run train <env_name> [seed] [gpu_id]
pixi run train halfcheetah-full-replay-v2 0 0

# 7. 复现论文完整表格:15 个 D4RL locomotion 任务 x 5 个种子,
#    自动在所有可见 GPU 上轮询分发
pixi run train-all
# 自定义:SEEDS="0 1 2" MAX_PARALLEL_PER_GPU=2 pixi run train-all
```

长时间实验建议放在 `tmux` / `nohup` 里跑,例如:

```bash
tmux new -s lom
export LOM_NAS_ROOT=/mnt/nas/$USER/lom
pixi run train-all
```

### 二、目录与产物(全部在 `$LOM_NAS_ROOT` 下)

| 路径 | 内容 |
|---|---|
| `datasets/` | D4RL 数据集(hdf5,通过 `D4RL_DATASET_DIR` 指向 NAS,只需下载一次) |
| `runs/<env>_seed<k>_<时间戳>/` | 每次实验的工作目录:`gmm_<env>.pth`(GMM 预训练权重)+ `experiments/.../log.txt`、`progress.csv`(评估曲线) |
| `launcher-logs/` | 批量运行时每个任务的 stdout(tqdm 进度等) |

评估指标看 `progress.csv` 里的 `eval/normalized_score`(D4RL 归一化分数,论文表格里报告的就是它,10 个评估 episode 的均值,每 1 万步评估一次)。论文结果为多种子均值,请对每个任务的最终 normalized score 跨种子取平均后与论文 Table 1 对比。

### 三、训练流程说明(对应代码逻辑)

每个 run 分两个阶段,均由 `LOM/train.py` 自动完成:

1. **GMM 行为策略预训练**(agent 构造时):20 万步极大似然拟合混合高斯行为策略,结束后保存 `gmm_<env>.pth`;
2. **主训练** 100 万步,每步依次更新:TD3-BC 风格的 Q 网络、mode 价值网络(评估每个高斯分量的期望回报)、以及在最优 mode 上做加权模仿的最终策略。

每个任务的超参数(K、num_mixtures、beta 等)已硬编码在 `LOM/agents/lom.py` 的 `hyperparams` 字典中,与论文一致,无需手动指定。想接 wandb 的话,在训练命令后追加参数:`pixi run train halfcheetah-full-replay-v2 0 0 --enable_wandb 1`(需先 `wandb login`)。

### 四、环境的关键坑(本仓库已解决,供参考)

复现这类老 D4RL 项目的难点全在 mujoco-py,本环境已经处理好:

- **Cython 3 不兼容**:mujoco-py 2.1.2.14 只能用 Cython 0.29,已在 `pixi.toml` 固定;
- **GCC ≥ 14 编译失败**:新 GCC 把 mujoco-py 生成的 C 代码中的指针类型不匹配当成错误,已固定 conda-forge `gcc 12`;
- **Mesa ≥ 25 移除了 OSMesa**:导致 `GL/osmesa.h: No such file` 编译错误,已固定 `mesalib < 25`;
- **缺 `libGL.so` 链接符号**:通过 conda-forge `libgl-devel` 提供,无需系统 `libgl1-mesa-dev`;
- **numpy ≥ 1.24 移除 `np.bool`/`np.float`**:已固定 numpy 1.23;
- **d4rl 官方 setup.py 依赖地狱**(dm_control / flow / carla):以 `--no-deps` 方式安装 d4rl + mjrl,只保留 locomotion 任务所需依赖;`import d4rl` 时打印的 Flow/CARLA/dm_control 警告属正常现象,不影响本论文用到的 MuJoCo locomotion 环境;
- **无显示器的服务器渲染**:默认 `MUJOCO_GL=osmesa`,headless 可用。

所有环境变量(`MUJOCO_PY_MUJOCO_PATH`、`LD_LIBRARY_PATH`、`CPATH`、`MUJOCO_GL`)由 pixi 激活时自动设置,`pixi run` / `pixi shell` 内无需手动 export。

### 五、文件说明

- `pixi.toml` / `pixi.lock` — 锁定的环境定义(提交 lock 文件保证跨机器一致);
- `scripts/setup.sh` — 一次性初始化(MuJoCo 210 / LOM 源码 / d4rl);
- `scripts/check_env.py` — 环境自检;
- `scripts/train_one.sh` — 单任务训练,产物写入 NAS;
- `scripts/run_all.sh` — 多任务多种子批量复现,按 GPU 轮询分发;
- `LOM/` — setup 时克隆的官方代码(已 gitignore,固定在 commit `e7cf8a3`)。
