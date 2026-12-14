"""Static report diagram; no model or numerical experiment is executed."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
FONT = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig, ax = plt.subplots(figsize=(12, 5.8))
ax.set(xlim=(0, 12), ylim=(0, 5.8))
ax.axis('off')


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.07,rounding_size=.10',
                              edgecolor=color, facecolor=color+'0e', lw=1.7))
    ax.text(x+w/2, y+h-.2, title, ha='center', va='top', fontproperties=FONT,
            fontsize=12, color=color, weight='bold')
    ax.text(x+w/2, y+.14, body, ha='center', va='bottom', fontproperties=FONT,
            fontsize=10, color='#263445', linespacing=1.6)


def arrow(start, end, color='#526474', style='-'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14,
                                lw=1.5, color=color, linestyle=style))

box(.2, 3.95, 3.0, 1.4, '参考动作来源', '原始参考 / DeepSeek / Codex\nAgent 组：生成、检查、物理验证', '#235d9e')
box(4.4, 3.95, 3.1, 1.4, '跟踪任务', '目标：参考姿态与运动\n输出：8 维关节动作', '#235d9e')
box(8.7, 3.95, 3.0, 1.4, '统一评估', '相同保留轨迹、奖励与时长\n回报—训练时间；RMSE 等', '#235d9e')
arrow((3.3, 4.65), (4.25, 4.65))
arrow((7.6, 4.65), (8.55, 4.65))

box(.2, 1.6, 3.0, 1.4, '1. 物理仿真采样', '当前策略执行动作\n状态转移进入回放缓存', '#116a57')
box(4.4, 1.6, 3.1, 1.4, '2. 学习世界模型', '根据真实仿真转移\n学习短期动力学预测', '#116a57')
box(8.7, 1.6, 3.0, 1.4, '3. 更新策略', '在模型中展开 H 步\n反向传播回报，Critic 补充远期价值', '#116a57')
arrow((3.3, 2.3), (4.25, 2.3), '#116a57')
arrow((7.6, 2.3), (8.55, 2.3), '#116a57')
arrow((7.1, 3.85), (10.0, 3.15), '#526474', '--')
ax.text(8.35, 3.68, '参考决定跟踪奖励', fontproperties=FONT, fontsize=9, va='center')
ax.plot([10.2, 10.2, 1.7, 1.7], [1.48, .93, .93, 1.35], color='#116a57', lw=1.5)
arrow((1.7, 1.35), (1.7, 1.5), '#116a57')
ax.text(5.95, .65, '持续交替：新策略继续采集，世界模型继续学习', ha='center',
        fontproperties=FONT, fontsize=10, color='#116a57')
ax.text(5.95, .17, 'PPO 对照直接用物理仿真数据更新策略；DeepSeek / Codex 改变参考数据来源，训练算法保持一致。',
        ha='center', fontproperties=FONT, fontsize=10, color='#354557')
fig.tight_layout(pad=.5)
fig.savefig(OUT/'method_flow.png', dpi=180, bbox_inches='tight')
fig.savefig(OUT/'method_flow.pdf', bbox_inches='tight')
plt.close(fig)
