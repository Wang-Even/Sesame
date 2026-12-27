# 在 MuJoCo 训练 PPO 速度教师

[速度教师](../sesame_research/walking/velocity_ppo.py)直接在 MuJoCo 学习直行，每档速度独立训练。训练从解析的对角小跑步态开始，不需要 Isaac 示范、预训练权重或已有的 `motion.npz`。跟踪 PPO 和 SuperMimic 在下一阶段读取教师生成的参考。仓库提供本次更新的代码和配置，下面的输出文件由运行命令生成。

## 教师与跟踪器的区别

| 模块 | 输入与输出 |
| --- | --- |
| PPO 速度教师 | 输入 14 维状态特征，包括目标速度、位移误差、航向、姿态和步态相位。每 0.24 秒更新 17 个步态参数，按 50 Hz 输出 8 个关节目标。 |
| [原生 MuJoCo 环境](../sesame_research/walking/physics.py) | 从原始 URDF 构建自由基座模型。每条命令持续 40 个 0.5 ms 物理步。位移由仿真给出。 |
| [轨迹采集](../sesame_research/walking/collect_teacher.py) | 加载每档入选的教师，记录 10 秒标称轨迹，校验关节映射、冻结指令重放和不同起姿的表现。 |
| [GPU 跟踪入口](../sesame_research/walking/train_gpu.py) | 两种跟踪方法可指定同一个参考目录，在参考角上学习残差。加载时校验速度、轨迹哈希和教师权重标识。 |

## 训练和采集

在仓库根目录按[课程环境说明](COURSE_RUN.md)准备 Python 环境及上游依赖，并用 Git LFS 取回 URDF 引用的 STL 文件。原生步进模块还需要支持 OpenMP 的 GCC。教师使用 GPU 0 做网络计算，CPU 做 MuJoCo 物理步进。默认每档 36 个环境、144 轮，合计 435,456 个控制步。训练前及运行期间会检查可用显存和主机内存。

以下命令会依次训练三档教师并采集轨迹。选择新的输出目录，已有训练档位和 `release` 目录不会被覆盖。

```bash
set -eu
py=.venv_supermimic_research/bin/python
run=runs/mujoco_ppo_teacher_20261227
mkdir "$run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 "$py" -u -m sesame_research.walking.velocity_ppo "$run" > "$run/train.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$py" -u -m sesame_research.walking.collect_teacher "$run" > "$run/collect.log" 2>&1
```

教师训练支持用 `--speeds` 选择档位。完整采集要求同一运行目录包含 `010`、`030`、`050` 三档。只有入选权重通过标称起姿、3 组闭环起姿和 3 组固定指令回放检查，且每组轨迹池都有足够合格样本时才会发布数据。检查要求无跌倒、实测髋间距至少 20°、非足部接触比例至多 1%。另有 12 组起姿只用于复核，查看 `release/paired_starts.csv` 可对照闭环和开环表现。

## 生成的文件

| 路径（相对运行目录） | 内容 |
| --- | --- |
| `training/<档位>/best.pt`、`final.pt` | 入选与末轮教师权重，另有配置、逐轮更新和验证记录 |
| `release/references/teacher/<档位>/motion.npz` | `board` 为 500 × 8 目标角，`state` 为含初始帧的 501 × 46 状态，`speed` 为目标速度 |
| 同目录的 `commands.csv`、`selection.json` | 带时间戳的关节目标、实测速度、选模记录和来源哈希 |
| `release/episodes/`、`release/mjlab/` | 分开的训练、验证和测试起姿池，共筛选 24、12、12 条示范。[打包器](../sesame_research/walking/pack_teacher.py)核对数组、顺序、四元数和跨集合重复。 |
| `release/episode_pool.csv`、`release/summary.json` | 全部候选、筛选结果和各档汇总 |

板端目标角按 `L1 L2 L3 L4 R1 R2 R3 R4` 排列，单位为度。仿真关节角按 `R1 R3 R2 R4 L1 L3 L2 L4` 排列，单位为弧度。板端映射尚未经实机标定。筛选后的示范不能用来估计任意起姿的通过率。

已有数据可以只做离线校验，以下命令不启动仿真或训练。

```bash
"$py" -m sesame_research.walking.pack_teacher "$run/release" --validate-only
```

[制图脚本](../reports/sesame_mujoco_teacher/build.py)读取上述固定目录及默认预算的记录，可生成训练与轨迹曲线。更换运行目录或训练预算时需相应调整脚本中的路径和预算检查。

## 接入跟踪训练

GPU 入口选择 `--references "$run/release/references"`，并分别使用 `--method ppo` 与 `--method supermimic`。例如下面的命令会启动 0.3 m/s 档的两个跟踪训练，顺序运行。原有 `--source` 用于旧实验的训练目录，不能与 `--references` 同时指定。

```bash
for method in ppo supermimic; do
  CUDA_VISIBLE_DEVICES=0 TORCH_COMPILE_DISABLE=1 "$py" -m sesame_research.walking.train_gpu \
    "$run/trackers" --method "$method" --speed 0.3 --references "$run/release/references"
done
```

多片段训练可单独使用 `release/mjlab/{train,validation,test}`。每条参考包含 501 帧。原有 mjlab 任务的单回合上限为 9 秒，评估完整 10 秒时应同时调整回合时限和评估步数。
