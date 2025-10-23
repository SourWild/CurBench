#!/usr/bin/env python3
"""
AGI-ELO Curriculum Learning 原理图可视化
对比：不使用AGI-ELO vs 使用AGI-ELO的vanilla curriculum learning
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import matplotlib.patches as mpatches

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建大图
fig = plt.figure(figsize=(20, 14))

# ============================================================================
# 左侧：不使用AGI-ELO的Vanilla Curriculum Learning
# ============================================================================

ax1 = plt.subplot(1, 2, 1)
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 14)
ax1.axis('off')
ax1.set_title('Without AGI-ELO\n(Random or Simple Difficulty Estimation)', 
              fontsize=18, fontweight='bold', pad=20)

# 标题框
title_box1 = FancyBboxPatch((0.5, 12.5), 9, 1.2, 
                            boxstyle="round,pad=0.1", 
                            edgecolor='red', facecolor='#ffe6e6', linewidth=3)
ax1.add_patch(title_box1)
ax1.text(5, 13.1, 'Vanilla Curriculum Learning', 
         ha='center', va='center', fontsize=14, fontweight='bold')

# 步骤1: 数据集
y_pos = 11
dataset_box = FancyBboxPatch((1, y_pos), 8, 1.2,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor='lightblue', linewidth=2)
ax1.add_patch(dataset_box)
ax1.text(5, y_pos+0.6, 'Training Dataset (90,000 images)', 
         ha='center', va='center', fontsize=12, fontweight='bold')

# 箭头
arrow1 = FancyArrowPatch((5, y_pos), (5, y_pos-0.8),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='black')
ax1.add_patch(arrow1)

# 步骤2: 简单难度估计
y_pos = 9
simple_box = FancyBboxPatch((0.5, y_pos), 9, 1.5,
                           boxstyle="round,pad=0.1",
                           edgecolor='orange', facecolor='#fff4e6', linewidth=2)
ax1.add_patch(simple_box)
ax1.text(5, y_pos+1.1, 'Simple Difficulty Estimation', 
         ha='center', va='center', fontsize=12, fontweight='bold', color='red')
ax1.text(5, y_pos+0.6, '❌ Random Order', ha='center', va='center', fontsize=10)
ax1.text(5, y_pos+0.2, '❌ Image Size/Color/Edges (Heuristic)', 
         ha='center', va='center', fontsize=10)

# 箭头
arrow2 = FancyArrowPatch((5, y_pos), (5, y_pos-0.8),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='black')
ax1.add_patch(arrow2)

# 步骤3: 排序结果（不准确）
y_pos = 7
sort_box = FancyBboxPatch((0.5, y_pos), 9, 1.2,
                         boxstyle="round,pad=0.1",
                         edgecolor='gray', facecolor='lightgray', linewidth=2)
ax1.add_patch(sort_box)
ax1.text(5, y_pos+0.6, '⚠️ Inaccurate Difficulty Ranking', 
         ha='center', va='center', fontsize=11, fontweight='bold', color='red')

# 可视化样本顺序（不准确）
sample_y = y_pos - 0.5
colors_inaccurate = ['green', 'red', 'green', 'orange', 'red', 'green', 'orange', 'red']
labels_inaccurate = ['E', 'H', 'E', 'M', 'H', 'E', 'M', 'H']
for i, (color, label) in enumerate(zip(colors_inaccurate, labels_inaccurate)):
    circle = Circle((1.5 + i*1.0, sample_y), 0.3, color=color, alpha=0.6, ec='black', linewidth=1.5)
    ax1.add_patch(circle)
    ax1.text(1.5 + i*1.0, sample_y, label, ha='center', va='center', 
             fontsize=9, fontweight='bold', color='white')

# 箭头
arrow3 = FancyArrowPatch((5, y_pos-0.8), (5, y_pos-1.8),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='black')
ax1.add_patch(arrow3)

# 步骤4: 训练过程
y_pos = 4.5
train_box = FancyBboxPatch((0.5, y_pos), 9, 1.5,
                          boxstyle="round,pad=0.1",
                          edgecolor='purple', facecolor='#f3e6ff', linewidth=2)
ax1.add_patch(train_box)
ax1.text(5, y_pos+1.1, 'Progressive Training', 
         ha='center', va='center', fontsize=12, fontweight='bold')
ax1.text(5, y_pos+0.65, 'Epoch 1-50: Easy → Hard (但顺序不准)', 
         ha='center', va='center', fontsize=9)
ax1.text(5, y_pos+0.2, 'Epoch 50+: All data', 
         ha='center', va='center', fontsize=9)

# 箭头
arrow4 = FancyArrowPatch((5, y_pos), (5, y_pos-1.2),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='black')
ax1.add_patch(arrow4)

# 步骤5: 结果（较差）
y_pos = 2.5
result_box = FancyBboxPatch((1, y_pos), 8, 1.8,
                           boxstyle="round,pad=0.1",
                           edgecolor='red', facecolor='#ffe6e6', linewidth=3)
ax1.add_patch(result_box)
ax1.text(5, y_pos+1.3, '❌ Suboptimal Results', 
         ha='center', va='center', fontsize=13, fontweight='bold', color='red')
ax1.text(5, y_pos+0.85, 'Test Acc: 48-50%', 
         ha='center', va='center', fontsize=11)
ax1.text(5, y_pos+0.45, 'Train-Valid Gap: Large', 
         ha='center', va='center', fontsize=10)
ax1.text(5, y_pos+0.05, 'Reason: Inaccurate difficulty order', 
         ha='center', va='center', fontsize=9, style='italic')

# 问题标注
problem_text = "Problems:\n• No ground truth difficulty\n• Heuristics unreliable\n• May train on hard samples too early\n• Suboptimal convergence"
ax1.text(0.3, 5.5, problem_text, fontsize=9, color='red', 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
         verticalalignment='top')

# ============================================================================
# 右侧：使用AGI-ELO的Vanilla Curriculum Learning
# ============================================================================

ax2 = plt.subplot(1, 2, 2)
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 14)
ax2.axis('off')
ax2.set_title('With AGI-ELO\n(Multi-Model Rating System)', 
              fontsize=18, fontweight='bold', pad=20)

# 标题框
title_box2 = FancyBboxPatch((0.5, 12.5), 9, 1.2, 
                            boxstyle="round,pad=0.1", 
                            edgecolor='green', facecolor='#e6ffe6', linewidth=3)
ax2.add_patch(title_box2)
ax2.text(5, 13.1, 'AGI-ELO Enhanced Curriculum', 
         ha='center', va='center', fontsize=14, fontweight='bold')

# 步骤1: 数据集（相同）
y_pos = 11
dataset_box2 = FancyBboxPatch((1, y_pos), 8, 1.2,
                             boxstyle="round,pad=0.1",
                             edgecolor='black', facecolor='lightblue', linewidth=2)
ax2.add_patch(dataset_box2)
ax2.text(5, y_pos+0.6, 'Training Dataset (90,000 images)', 
         ha='center', va='center', fontsize=12, fontweight='bold')

# 箭头
arrow5 = FancyArrowPatch((5, y_pos), (5, y_pos-0.8),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='black')
ax2.add_patch(arrow5)

# 步骤2: AGI-ELO评分系统（关键！）
y_pos = 9
elo_box = FancyBboxPatch((0.5, y_pos-0.5), 9, 2.3,
                        boxstyle="round,pad=0.1",
                        edgecolor='green', facecolor='#e6ffe6', linewidth=3)
ax2.add_patch(elo_box)
ax2.text(5, y_pos+1.3, '✨ AGI-ELO Rating System ✨', 
         ha='center', va='center', fontsize=12, fontweight='bold', color='green')

# AGI-ELO的三个模型
model_y = y_pos + 0.7
models = ['Model A', 'Model B', 'Model C']
model_colors = ['#ffcccc', '#ccffcc', '#ccccff']
for i, (model, color) in enumerate(zip(models, model_colors)):
    model_box = FancyBboxPatch((1.2 + i*2.5, model_y-0.35), 2, 0.6,
                              boxstyle="round,pad=0.05",
                              edgecolor='black', facecolor=color, linewidth=1.5)
    ax2.add_patch(model_box)
    ax2.text(2.2 + i*2.5, model_y, model, ha='center', va='center', fontsize=9, fontweight='bold')

# ELO rating计算
ax2.text(5, y_pos+0.05, '→ Multi-model predictions → ELO ratings', 
         ha='center', va='center', fontsize=9, style='italic')
ax2.text(5, y_pos-0.3, 'Rating: 610-2020 (Higher = Harder)', 
         ha='center', va='center', fontsize=9, color='blue', fontweight='bold')

# 箭头
arrow6 = FancyArrowPatch((5, y_pos-0.6), (5, y_pos-1.4),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='green')
ax2.add_patch(arrow6)

# 步骤3: 准确的排序
y_pos = 6.5
sort_box2 = FancyBboxPatch((0.5, y_pos), 9, 1.2,
                          boxstyle="round,pad=0.1",
                          edgecolor='green', facecolor='#e6ffe6', linewidth=2)
ax2.add_patch(sort_box2)
ax2.text(5, y_pos+0.6, '✅ Accurate Difficulty Ranking (Based on ELO)', 
         ha='center', va='center', fontsize=11, fontweight='bold', color='green')

# 可视化样本顺序（准确）
sample_y = y_pos - 0.5
colors_accurate = ['green', 'green', 'green', 'orange', 'orange', 'red', 'red', 'red']
labels_accurate = ['E', 'E', 'E', 'M', 'M', 'H', 'H', 'H']
for i, (color, label) in enumerate(zip(colors_accurate, labels_accurate)):
    circle = Circle((1.5 + i*1.0, sample_y), 0.3, color=color, alpha=0.6, ec='black', linewidth=1.5)
    ax2.add_patch(circle)
    ax2.text(1.5 + i*1.0, sample_y, label, ha='center', va='center', 
             fontsize=9, fontweight='bold', color='white')

# 箭头
arrow7 = FancyArrowPatch((5, y_pos-0.8), (5, y_pos-1.8),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='green')
ax2.add_patch(arrow7)

# 步骤4: 优化的训练过程
y_pos = 4
train_box2 = FancyBboxPatch((0.5, y_pos), 9, 1.5,
                           boxstyle="round,pad=0.1",
                           edgecolor='green', facecolor='#e6fff9', linewidth=2)
ax2.add_patch(train_box2)
ax2.text(5, y_pos+1.1, 'Optimized Progressive Training', 
         ha='center', va='center', fontsize=12, fontweight='bold', color='green')
ax2.text(5, y_pos+0.65, 'Epoch 1-40: Easy → Hard (准确顺序!)', 
         ha='center', va='center', fontsize=9)
ax2.text(5, y_pos+0.2, 'Epoch 40+: All data + Block shuffling', 
         ha='center', va='center', fontsize=9)

# 箭头
arrow8 = FancyArrowPatch((5, y_pos), (5, y_pos-1.2),
                        arrowstyle='->', mutation_scale=30, linewidth=2.5, color='green')
ax2.add_patch(arrow8)

# 步骤5: 结果（更好）
y_pos = 2.1
result_box2 = FancyBboxPatch((1, y_pos), 8, 2.2,
                            boxstyle="round,pad=0.1",
                            edgecolor='green', facecolor='#e6ffe6', linewidth=3)
ax2.add_patch(result_box2)
ax2.text(5, y_pos+1.6, '✅ Superior Results', 
         ha='center', va='center', fontsize=13, fontweight='bold', color='green')
ax2.text(5, y_pos+1.15, 'Test Acc: 52-55% (+4-7%!)', 
         ha='center', va='center', fontsize=11, fontweight='bold')
ax2.text(5, y_pos+0.75, 'Train-Valid Gap: Reduced', 
         ha='center', va='center', fontsize=10)
ax2.text(5, y_pos+0.35, 'Better convergence & generalization', 
         ha='center', va='center', fontsize=9, style='italic')

# 优势标注
advantage_text = "✅ Advantages:\n• Ground truth difficulty (ELO)\n• Reliable sample ordering\n• Smooth easy→hard progression\n• Better model convergence\n• Higher final accuracy"
ax2.text(0.3, 5, advantage_text, fontsize=9, color='green', 
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
         verticalalignment='top')

# ============================================================================
# 底部：关键对比
# ============================================================================

fig.text(0.5, 0.08, 'Key Difference: AGI-ELO provides ACCURATE difficulty ratings from multi-model predictions', 
         ha='center', fontsize=14, fontweight='bold', color='blue',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, pad=0.5))

# 图例
legend_elements = [
    mpatches.Circle((0, 0), 0.3, color='green', alpha=0.6, label='Easy (E) - Low ELO'),
    mpatches.Circle((0, 0), 0.3, color='orange', alpha=0.6, label='Medium (M) - Mid ELO'),
    mpatches.Circle((0, 0), 0.3, color='red', alpha=0.6, label='Hard (H) - High ELO'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, 
          fontsize=11, frameon=True, fancybox=True, shadow=True,
          bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.12, 1, 0.98])
plt.savefig('/home/student/CurBench/agi_elo_comparison_diagram.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("\n✅ 原理图已保存: /home/student/CurBench/agi_elo_comparison_diagram.png")
print("   尺寸: 6000x4200 像素 (高分辨率)")

# 显示图片
plt.show()

# ============================================================================
# 创建第二张图：详细的AGI-ELO工作流程
# ============================================================================

fig2, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')
ax.set_title('AGI-ELO Rating System - Detailed Workflow', 
             fontsize=20, fontweight='bold', pad=20)

# 步骤1: 多个预训练模型
y_pos = 10
title_box = FancyBboxPatch((1, y_pos), 8, 0.8,
                          boxstyle="round,pad=0.1",
                          edgecolor='blue', facecolor='lightblue', linewidth=2)
ax.add_patch(title_box)
ax.text(5, y_pos+0.4, 'Step 1: Multiple Pre-trained Models', 
        ha='center', va='center', fontsize=14, fontweight='bold')

# 三个模型
model_y = y_pos - 1.5
model_names = ['ResNet-18', 'VGG-16', 'EfficientNet']
model_accs = ['Acc: 45%', 'Acc: 42%', 'Acc: 48%']
for i, (name, acc) in enumerate(zip(model_names, model_accs)):
    model_box = FancyBboxPatch((1.5 + i*2.5, model_y-0.4), 2, 0.8,
                              boxstyle="round,pad=0.05",
                              edgecolor='black', facecolor='lightgreen', linewidth=2)
    ax.add_patch(model_box)
    ax.text(2.5 + i*2.5, model_y+0.1, name, ha='center', va='center', 
            fontsize=10, fontweight='bold')
    ax.text(2.5 + i*2.5, model_y-0.2, acc, ha='center', va='center', fontsize=8)

# 箭头
for i in range(3):
    arrow = FancyArrowPatch((2.5 + i*2.5, model_y-0.5), (2.5 + i*2.5, model_y-1.3),
                           arrowstyle='->', mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow)

# 步骤2: 对每个样本预测
y_pos = 6.5
pred_box = FancyBboxPatch((0.8, y_pos), 8.4, 1.2,
                         boxstyle="round,pad=0.1",
                         edgecolor='purple', facecolor='#f3e6ff', linewidth=2)
ax.add_patch(pred_box)
ax.text(5, y_pos+0.8, 'Step 2: Predict on All Training Samples', 
        ha='center', va='center', fontsize=13, fontweight='bold')
ax.text(5, y_pos+0.3, 'Each model makes predictions on 90,000 images', 
        ha='center', va='center', fontsize=10)

# 示例样本
sample_y = y_pos - 0.8
ax.text(1.5, sample_y, 'Sample A:', ha='left', va='center', fontsize=9, fontweight='bold')
ax.text(3.5, sample_y, '✓✗✓', ha='center', va='center', fontsize=12, color='green')
ax.text(5.5, sample_y, '→ ELO: 650 (Easy)', ha='left', va='center', fontsize=9)

sample_y -= 0.4
ax.text(1.5, sample_y, 'Sample B:', ha='left', va='center', fontsize=9, fontweight='bold')
ax.text(3.5, sample_y, '✓✗✗', ha='center', va='center', fontsize=12, color='orange')
ax.text(5.5, sample_y, '→ ELO: 1350 (Medium)', ha='left', va='center', fontsize=9)

sample_y -= 0.4
ax.text(1.5, sample_y, 'Sample C:', ha='left', va='center', fontsize=9, fontweight='bold')
ax.text(3.5, sample_y, '✗✗✗', ha='center', va='center', fontsize=12, color='red')
ax.text(5.5, sample_y, '→ ELO: 1850 (Hard)', ha='left', va='center', fontsize=9)

# 箭头
arrow = FancyArrowPatch((5, y_pos-1.5), (5, y_pos-2.3),
                       arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax.add_patch(arrow)

# 步骤3: ELO评分计算
y_pos = 3.5
elo_calc_box = FancyBboxPatch((1, y_pos), 8, 1.5,
                             boxstyle="round,pad=0.1",
                             edgecolor='orange', facecolor='#fff4e6', linewidth=2)
ax.add_patch(elo_calc_box)
ax.text(5, y_pos+1.1, 'Step 3: ELO Rating Calculation', 
        ha='center', va='center', fontsize=13, fontweight='bold')
ax.text(5, y_pos+0.7, 'Based on how many models correctly predict each sample', 
        ha='center', va='center', fontsize=10)
ax.text(5, y_pos+0.3, 'All correct → Low ELO (Easy)', 
        ha='center', va='center', fontsize=9, color='green')
ax.text(5, y_pos-0.1, 'All wrong → High ELO (Hard)', 
        ha='center', va='center', fontsize=9, color='red')

# 箭头
arrow = FancyArrowPatch((5, y_pos), (5, y_pos-0.8),
                       arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax.add_patch(arrow)

# 步骤4: 生成tmp.csv
y_pos = 1.5
csv_box = FancyBboxPatch((1.5, y_pos), 7, 1.2,
                        boxstyle="round,pad=0.1",
                        edgecolor='green', facecolor='#e6ffe6', linewidth=3)
ax.add_patch(csv_box)
ax.text(5, y_pos+0.8, 'Step 4: Generate tmp.csv', 
        ha='center', va='center', fontsize=13, fontweight='bold', color='green')
ax.text(5, y_pos+0.3, 'Name | Rating', 
        ha='center', va='center', fontsize=10, family='monospace')
ax.text(5, y_pos-0.05, 'img001.JPEG | 650.2', 
        ha='center', va='center', fontsize=9, family='monospace')

plt.tight_layout()
plt.savefig('/home/student/CurBench/agi_elo_workflow_detailed.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✅ 详细流程图已保存: /home/student/CurBench/agi_elo_workflow_detailed.png\n")

plt.show()

print("="*70)
print("📊 两张原理图已生成：")
print("  1. agi_elo_comparison_diagram.png - 对比有无AGI-ELO")
print("  2. agi_elo_workflow_detailed.png - AGI-ELO详细工作流程")
print("="*70)

