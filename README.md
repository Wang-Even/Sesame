# 上海交通大学强化学习课程作业

Sesame 是一台具有 8 个主动关节的小型四足机器人。本项目在 Isaac 中比较平地直行策略，在 MuJoCo 中研究参考轨迹生成与跟踪。[实验报告（PDF）](reports/course_rerun_20261116/report.pdf) · [训练、评估与模型权重](docs/COURSE_RUN.md) · [项目介绍](INTRODUCTION.md) · [报告 LaTeX 源码包](reports/course_rerun_20261116/sesame_report_latex.zip)

[MuJoCo PPO 速度教师与参考轨迹](docs/MUJOCO_PPO_TEACHER.md)　从速度指令训练 0.1、0.3、0.5 m/s 三档教师，采集 10 秒示范，供跟踪 PPO 和 SuperMimic 使用。

## 最终训练曲线与视频

### MuJoCo 四组策略对照

PPO 和三组 SuperMimic 各训练 2,097,152 个真实环境步。左图展示训练期间的验证结果，右图展示四组最终权重在相同测试轨迹上的运动。点击图片可打开完整曲线或视频。

| 验证曲线 | 四组同步回放 |
| --- | --- |
| [![四组策略的验证回报和跟踪误差](reports/course_rerun_20261116/supermimic_comparison.png)](reports/course_rerun_20261116/supermimic_comparison.pdf) | [![四组策略跟踪同一条 Codex 测试轨迹](docs/demo-previews/mujoco-final.png)](runs/course_motion_evaluation_dense_20261116/four_policy_replay.mp4) |
| [曲线 PDF](reports/course_rerun_20261116/supermimic_comparison.pdf) · [曲线数据 CSV](reports/course_rerun_20261116/supermimic_curve_data.csv) · [训练结束时的测试结果](reports/course_rerun_20261116/supermimic_test_results.csv) | [完整视频 · 72 秒](runs/course_motion_evaluation_dense_20261116/four_policy_replay.mp4) · [复测明细](runs/course_motion_evaluation_dense_20261116/per_clip.csv) · [复测设置](runs/course_motion_evaluation_dense_20261116/protocol.json) |

视频由 11 月 16 日 `final.pt` 独立复测保存的机身位姿和关节角离线渲染。四行共享同一时间轴和距离刻度，绿色虚线表示参考机身沿 X 轴的位移。每条轨迹 6 秒，依次播放原始参考（0:00）、DeepSeek 参考（0:24）和 Codex 参考（0:48）各 4 条。训练结束时的测试和这次复测分别记录。

更多曲线见 [SuperMimic 消融](reports/course_rerun_20261116/supermimic_ablation.png) · [延长 PPO 训练时间](reports/course_rerun_20261116/ppo_extended_time_comparison.png) · [Isaac 平地行走基线](reports/course_rerun_20261116/baselines/baseline_learning_curves.png) · [动作平滑实验](reports/course_rerun_20261116/improvements/motion_training_curves.png)。

### 12 月动作跟踪与周期步态

| 实验 | 学习曲线 | 测试视频 |
| --- | --- | --- |
| **SuperMimic 三任务联合训练**<br>浅蹲、鞠躬和单周期慢步共用一个策略。训练 1,048,576 步，最终验证回报 19.63/20。 | [![三任务验证回报](runs/codex_openloop_20261206/tracker/validation_curve.png)](runs/codex_openloop_20261206/tracker/validation_curve.pdf) [PDF](runs/codex_openloop_20261206/tracker/validation_curve.pdf) · [CSV](runs/codex_openloop_20261206/tracker/validation_curve.csv) | [![浅蹲、鞠躬与慢步闭环推理](runs/codex_openloop_20261206/tracker/media/policy_inference_preview.jpg)](runs/codex_openloop_20261206/tracker/media/policy_inference.mp4) [第 2 次推理](runs/codex_openloop_20261206/tracker/media/policy_inference.mp4) · [第 3 次推理](runs/codex_openloop_20261206/tracker/evaluation_repeats/attempt3/policy_inference.mp4) |
| **SuperMimic 左前腿抬起**<br>训练 1,048,576 步，最终验证回报 19.84/20。视频并排展示参考动作、闭环策略和冻结的关节指令。 | [![抬腿验证回报](runs/codex_leg_lift_20261206/tracker/validation_curve.png)](runs/codex_leg_lift_20261206/tracker/validation_curve.pdf) [PDF](runs/codex_leg_lift_20261206/tracker/validation_curve.pdf) · [CSV](runs/codex_leg_lift_20261206/tracker/validation_curve.csv) | [![抬腿三种执行方式](runs/codex_leg_lift_20261206/media/leg_lift.jpg)](runs/codex_leg_lift_20261206/media/leg_lift.mp4) [测试程序 006](runs/codex_leg_lift_20261206/media/leg_lift.mp4) · [足底高度](runs/codex_leg_lift_20261206/media/foot_clearance.png) |
| **Isaac 周期步态与 PPO**<br>普通 PPO、加入相位的 PPO 和残差 PPO 各用 3 个种子，每个模型训练 2,048,000 步。固定参考无需训练。 | [![三个种子的平均训练回报](runs/codex_periodic_ppo_20261207/figures/training_return.png)](runs/codex_periodic_ppo_20261207/figures/training_return.pdf) [PDF](runs/codex_periodic_ppo_20261207/figures/training_return.pdf) · [CSV](runs/codex_periodic_ppo_20261207/figures/training_return.csv) | [![四种控制方法直行对比](runs/codex_periodic_ppo_20261207/media/four_controller_rollouts.jpg)](runs/codex_periodic_ppo_20261207/media/four_controller_rollouts.mp4) [四种控制方法 · 10 秒](runs/codex_periodic_ppo_20261207/media/four_controller_rollouts.mp4) |

**如何看动作完成情况**　跟踪回报和任务通过率分别统计。三任务闭环重复测试中，浅蹲和鞠躬均通过 5/5，慢步通过 1/5。第 2 次慢步前进 11.80 mm，达到要求。第 3 次前进 8.14 mm，未达标。抬腿测试有 1/3 通过全部条件，视频中的 006 号程序连续抬脚 0.94 秒，但起始承重时间不足。

<details>
<summary>参考动作、固定指令回放与运动曲线</summary>

| 实验 | 参考与回放视频 | 运动曲线 |
| --- | --- | --- |
| 浅蹲、鞠躬与慢步 | [开环动作](runs/codex_openloop_20261206/media/open_loop_skills.mp4) · [整数角表](runs/codex_openloop_20261206/servo_tables/replay.mp4) · [冻结策略指令](runs/codex_openloop_20261206/tracker/media/policy_frozen_serial.mp4) · [延长浅蹲和鞠躬过渡时间](runs/codex_openloop_20261206/support_followup/postures_serial_nominal.mp4) | [开环执行](runs/codex_openloop_20261206/media/trajectory_comparison.png) · [角表执行](runs/codex_openloop_20261206/servo_tables/trajectory_comparison.png) · [策略跟踪](runs/codex_openloop_20261206/tracker/media/trajectory_comparison.png) |
| 抬腿与步态 | [抬腿参考](runs/codex_leg_lift_20261206/media/reference.mp4) · [两拍与四拍步态](runs/codex_leg_lift_20261206/gait_comparison/gaits.mp4) | [足端接触时序](runs/codex_leg_lift_20261206/gait_comparison/foot_contacts.png) |
| 周期步态与 PPO | [十周期参考动作](runs/codex_periodic_ppo_20261207/reference/ten_cycle_reference.mp4) | [十周期轨迹](runs/codex_periodic_ppo_20261207/reference/ten_cycle_trajectories.png) · [固定参数](runs/codex_periodic_ppo_20261207/figures/example_nominal.png) · [随机参数](runs/codex_periodic_ppo_20261207/figures/example_randomized.png) · [关节修正量](runs/codex_periodic_ppo_20261207/figures/residual_example.png) · [接触时序](runs/codex_periodic_ppo_20261207/gait/contact_timing.png) · [迁移前移距离](runs/codex_periodic_ppo_20261207/transfer_replay/forward_displacement.png) |

每张运动曲线图的同目录下都有同名 PDF。MP4 由 Git LFS 管理，若本地只有指针文件，可在仓库根目录执行 `git lfs pull --include="runs/**/*.mp4"`。

</details>

## 平地行走基线

三种策略跟踪同一条沿世界 +X 方向、速度为 0.10 m/s 的指令。下列视频使用相同的仿真初态和物理参数，训练种子为 42，测试种子为 25042。动图展示片段，点击可打开完整 MP4。

| 方法 | 控制方式 | 策略推理视频 |
| --- | --- | --- |
| **PPO** | 根据当前策略采集的交互数据更新策略，连续输出 8 个关节的位置偏移。 | [![PPO 行走预览](docs/demo-previews/ppo.gif)](runs/offpolicy_heading_20261107/videos/ppo_seed42/offpolicy_ppo_seed42_seed25042.mp4) [完整视频 · 10 秒](runs/offpolicy_heading_20261107/videos/ppo_seed42/offpolicy_ppo_seed42_seed25042.mp4) |
| **SAC** | 从经验回放中采样，结合回报与策略熵学习连续关节动作。 | [![SAC 行走预览](docs/demo-previews/sac.gif)](runs/offpolicy_heading_20261107/videos/sac_seed42/offpolicy_sac_seed42_seed25042.mp4) [完整视频 · 10 秒](runs/offpolicy_heading_20261107/videos/sac_seed42/offpolicy_sac_seed42_seed25042.mp4) |
| **DQN** | 采用分支 Double DQN，每个关节从 5 档离散位置偏移中选择动作。 | [![DQN 行走预览](docs/demo-previews/dqn.gif)](runs/offpolicy_heading_20261107/videos/dqn_seed42/offpolicy_dqn_seed42_seed25042.mp4) [完整视频 · 10 秒](runs/offpolicy_heading_20261107/videos/dqn_seed42/offpolicy_dqn_seed42_seed25042.mp4) |

## 参考轨迹生成与奖励设计

| 实验 | 视频内容 | 仿真演示 |
| --- | --- | --- |
| **Codex 参考轨迹与控制器检验** | 左侧为 Codex 生成的运动学参考，右侧为反馈与 PD 控制器的物理仿真执行。6 秒内参考前进 0.600 m，执行前进 0.585 m，对应报告图 6。 | [![Codex 参考与执行预览](docs/demo-previews/codex-reference.gif)](runs/agent32_collection_20261114/reference_vs_execution.mp4) [完整视频 · 6 秒](runs/agent32_collection_20261114/reference_vs_execution.mp4) |
| **PPO 航向奖励对照** | 并排展示加入绝对航向奖励前后两组策略的行走方向，用于观察机器人直行时的偏航。 | [![航向奖励前后对照预览](docs/demo-previews/heading-reward.gif)](runs/ppo_heading_20261105/comparison_videos/ppo_heading_comparison_seed15042.mp4) [完整视频 · 10 秒](runs/ppo_heading_20261105/comparison_videos/ppo_heading_comparison_seed15042.mp4) |

## SuperMimic 早期实验录像

以下两段录像保留了早期权重的推理表现。最终报告第 5 节的四组对照采用 2,097,152 个真实环境步预算，结果见报告第 5.5 节。

早期训练记录见 [11 月 13 日两组对照](runs/agent_reference_comparison_20261113/learning_curves.png) · [11 月 14 日 Agent 参考训练](runs/supermimic_agent32_seed42_20261114/validation_curves.png) · [11 月 15 日曲线汇总](reports/supermimic_results_20261115/learning_curves_overview.png)。11 月 14 日的曲线采用训练时的奖励，下面第二段视频在修改奖励后复测。

| 实验 | 权重与测试条件 | 策略推理视频 |
| --- | --- | --- |
| **PPO 与 SuperMimic 对照** | 使用 2026 年 11 月 13 日实验的两组最终权重，对比它们在 8 条测试轨迹上的运动。 | [![早期 PPO 与 SuperMimic 对照预览](docs/demo-previews/early-ppo-supermimic.gif)](runs/evaluation_videos_20261114/videos/policy_comparison_all8.mp4) [完整视频 · 72 秒](runs/evaluation_videos_20261114/videos/policy_comparison_all8.mp4) |
| **使用 Agent 参考的 SuperMimic** | 使用 11 月 14 日训练的 `best.pt`（1,048,576 步），在移除足端误差与关节限位奖励项后复测，展示 4 条轨迹。 | [![早期 Agent 参考训练的 SuperMimic 预览](docs/demo-previews/early-agent-supermimic.gif)](runs/supermimic_agent32_seed42_20261114/evaluation_no_foot_no_limit_20261115/best_policy_all4.mp4) [完整视频 · 24 秒](runs/supermimic_agent32_seed42_20261114/evaluation_no_foot_no_limit_20261115/best_policy_all4.mp4) |
