# LOM / MOPO 复现环境(pixi + D4RL v2)

> 本文件原为 LOM/MOPO 复现分支的 README,整理时移到 `docs/`。下文的命令都在**仓库根目录**执行。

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
export MBORL_DATA_ROOT=/mnt/nas/$USER/mborl-data   # 改成你的 NAS 路径(旧名 LOM_NAS_ROOT 仍兼容)
# 建议写进 ~/.bashrc

# 6. 单个任务训练:pixi run train <env_name> [seed] [gpu_id]
pixi run train halfcheetah-full-replay-v2 0 0

# 7. 复现论文完整表格:15 个 D4RL locomotion 任务 x 5 个种子,
#    在指定 GPU 上轮询分发(共享服务器上请先用 nvidia-smi 确认空闲卡)
GPUS="0 1 2 3" pixi run train-all
# 其他选项:SEEDS="0 1 2" MAX_PARALLEL_PER_GPU=2 pixi run train-all
# 不设 GPUS 时默认使用本机全部 GPU(仅适合独占整台机器时)
```

长时间实验建议放在 `tmux` / `nohup` 里跑,例如:

```bash
tmux new -s lom
export MBORL_DATA_ROOT=/mnt/nas/$USER/mborl-data
pixi run train-all
```

### 二、目录与产物(全部在 `$MBORL_DATA_ROOT` 下)

`MBORL_DATA_ROOT` 是**所有算法**实验数据的根目录(LOM、MOPO 以及以后复现的其他算法各占一个子目录,共用一份数据集)。早期版本叫 `LOM_NAS_ROOT`,脚本仍然识别这个旧名字,已有的数据目录不需要改名或搬动。

| 路径 | 内容 |
|---|---|
| `datasets/` | D4RL 数据集(hdf5,通过 `D4RL_DATASET_DIR` 指向 NAS,只需下载一次) |
| `runs/<env>_seed<k>_<时间戳>/` | 每次实验的工作目录:`gmm_<env>.pth`(GMM 预训练权重)+ `experiments/.../log.txt`、`progress.csv`(评估曲线) |
| `mopo-runs/log/<task>/<algo>&.../seed_<k>&.../` | OfflineRL-Kit(MOPO 等)的结果:`record/policy_training_progress.csv`、tensorboard、模型 |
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
- **无显示器的服务器渲染**:默认 `MUJOCO_GL=osmesa`,headless 可用;
- **V100 上报 `CUDA-capable device(s) is/are busy or unavailable`**:容器若自带 CUDA ≥ 13 工具包(CUDA 13 已放弃 Volta/V100 支持),其 compat `libcuda` 可能抢在真实驱动库之前被加载。本环境已在 `LD_LIBRARY_PATH` 中把 `/usr/lib/x86_64-linux-gnu`(驱动库位置)置于前面规避。注意 `pixi run` 必须在本仓库目录下执行,否则会用到容器全局的 pixi 环境(其新版 torch 不支持 V100)。

所有环境变量(`MUJOCO_PY_MUJOCO_PATH`、`LD_LIBRARY_PATH`、`CPATH`、`MUJOCO_GL`)由 pixi 激活时自动设置,`pixi run` / `pixi shell` 内无需手动 export。

### 五、MOPO 复现(以及其他 model-based 基线)

**不要用 [tianheyu927/mopo](https://github.com/tianheyu927/mopo) 官方仓库**:它基于 Python 3.6.5 + TensorFlow 1.14(GPU 版只支持 CUDA 10)+ ray 0.7.1 + MuJoCo 2.0,TF 1.14 没有为 Ampere 及之后的 GPU(RTX 30/40、A100 等)编译的 CUDA 内核,在现代显卡上无法用 GPU 运行。而且 MOPO 论文原文的数字是在 **d4rl v0** 数据集上报告的,与 LOM 使用的 v2 不可直接比较。

本仓库改用 [OfflineRL-Kit](https://github.com/yihaosun1124/OfflineRL-Kit) 的 PyTorch 实现(setup 时自动克隆并固定 commit `951302e`),它在 d4rl v2 上复现并公开了 MOPO 的基准结果(4 seeds),与 LOM 的评测口径一致,且直接复用本环境(同一套 torch / gym / d4rl / mujoco-py):

```bash
# 单任务:pixi run train-mopo <env_name> [seed] [gpu_id]
pixi run train-mopo halfcheetah-medium-replay-v2 1 0

# 完整基准:9 个 locomotion 任务 x 4 seeds,自动分发到所有 GPU
pixi run train-all-mopo
```

每个任务的 rollout-length / penalty-coef 已按 OfflineRL-Kit 的推荐值写进 `scripts/train_mopo.sh`,无需手动指定。日志(csv + tensorboard)与模型写入 `$MBORL_DATA_ROOT/mopo-runs/log/<task>/mopo&.../`,评估指标为 `eval/normalized_episode_reward`。OfflineRL-Kit 在 d4rl v2 上的 MOPO 参考结果(可用于和你自己的复现对照):halfcheetah-medium 72.4±4.2、hopper-medium 62.8±38.1、walker2d-medium 84.1±3.2 等,完整表格见其 README。

OfflineRL-Kit 同时提供 COMBO、RAMBO、MOBILE、CQL、IQL、TD3+BC、EDAC 等实现(`OfflineRL-Kit/run_example/`),做 model-based 对比实验时可以直接按 `train_mopo.sh` 的模式扩展。

结果查看:

```bash
pixi run summarize-mopo        # 多种子汇总,与 OfflineRL-Kit 的参考分数对照
pixi run tensorboard           # 训练曲线(浏览器打开 http://<服务器>:6006)
python scripts/summarize_results.py --algo combo   # 其他 OfflineRL-Kit 算法同理
```

**和 LOM 对比时的口径**:两者都用 D4RL v2 数据集、`get_normalized_score` 归一化、每次评估 10 个 episode、取最后 10 次评估的均值、4 个种子,可直接同表比较。注意 OfflineRL-Kit 只为 medium / medium-replay / medium-expert 共 9 个任务提供了调好的 MOPO 超参;expert 与 full-replay 任务需要自行调 `--penalty-coef` 和 `--rollout-length`,否则对比表只能覆盖 9 个重叠任务。MOPO 默认训练 3000 epoch × 1000 步(3M 梯度步,model-based 方法的惯例),比 LOM 的 1M 步长,写报告时注明即可。

### 六、通用方法:复现其他离线 RL 算法时怎么做

- **调用 D4RL**:`import gym, d4rl` 后 `env = gym.make("hopper-medium-v2")`;`d4rl.qlearning_dataset(env)` 返回 `observations / actions / rewards / next_observations / terminals` 五个 numpy 数组(model-based 算法请用 OfflineRL-Kit 的 `offlinerlkit.utils.load_dataset.qlearning_dataset`,它修正了 `next_observations` 在轨迹边界处的错位);评估分数用 `env.get_normalized_score(return) * 100`。数据集只需下载一次,位置由 `D4RL_DATASET_DIR` 决定(本仓库脚本统一指向 `$MBORL_DATA_ROOT/datasets`)。
- **存数据**:算法代码放代码仓库(git 管理),实验产物统一写到 `$MBORL_DATA_ROOT/<算法>-runs/`,每次运行一个带任务名、种子、时间戳的目录,内含逐次评估的 csv + 最终模型。汇总脚本对任何遵循"目录名含 seed、csv 含归一化分数列"的布局都容易扩展。
- **结果口径**:一律报告"最后 10 次评估均值,N 个种子的 mean ± std",与论文对齐;不同算法要在同一组任务、同样的种子数量、同样的评估 episode 数下比较。
- **wandb**:LOM 自带(`--enable_wandb 1`);OfflineRL-Kit 只有 tensorboard/csv,需要 wandb 时在 `run_*.py` 里 `wandb.init(project=..., config=vars(args))`,并在 `Logger` 之外把每个 epoch 的 `eval/*` 用 `wandb.log` 上传即可(约 10 行改动)。

### 七、文件说明

- `pixi.toml` / `pixi.lock` — 锁定的环境定义(提交 lock 文件保证跨机器一致);
- `scripts/setup.sh` — 一次性初始化(MuJoCo 210 / LOM 源码 / d4rl);
- `scripts/check_env.py` — 环境自检;
- `scripts/train_one.sh` — LOM 单任务训练,产物写入 NAS;
- `scripts/run_all.sh` — LOM 多任务多种子批量复现,按 GPU 轮询分发;
- `scripts/train_mopo.sh` / `scripts/run_all_mopo.sh` — MOPO 对应的单任务 / 批量脚本(含每任务超参);
- `scripts/summarize_results.py` — 多种子结果汇总,支持 LOM 与任意 OfflineRL-Kit 算法,内置论文/基准参考分数;
- `LOM/` — setup 时克隆的 LOM 官方代码(已 gitignore,固定在 commit `e7cf8a3`);
- `OfflineRL-Kit/` — setup 时克隆的 model-based 基线库(已 gitignore,固定在 commit `951302e`)。
