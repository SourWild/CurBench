# CBS + AGI-ELO Hybrid Curriculum Learning

## 🎯 核心思想

结合**两个维度**的课程学习策略，同时优化数据选择和模型复杂度：

### 1. **数据维度课程** (AGI-ELO)
- 从**简单样本**到**困难样本**
- 使用`tmp.csv`中的评分（Rating）排序
- 评分低 → 简单，评分高 → 困难

### 2. **模型维度课程** (CBS)
- 从**模糊特征**到**清晰特征**  
- 通过高斯平滑控制特征复杂度
- std高 → 模糊，std低 → 清晰

---

## 📊 双重课程策略的优势

| 训练阶段 | 数据难度 | 特征清晰度 | 学习目标 |
|---------|---------|-----------|---------|
| **早期** (0-25%) | 简单样本 (70%) | 模糊特征 (std=1.2) | 学习全局模式 |
| **中期** (25-50%) | 逐渐增加 | 逐渐清晰 (std→0.6) | 细化特征理解 |
| **后期** (50-100%) | 全部样本 | 清晰特征 (std→0.1) | 完整学习 |

### 理论优势：

1. **避免早期过拟合**
   - 简单样本 + 模糊特征 → 无法记住细节
   - 模型被迫学习鲁棒的全局特征

2. **平滑的难度过渡**
   - 两个维度同步增加难度
   - 避免突然的训练崩溃

3. **更好的泛化能力**
   - 早期学到的全局特征作为后期的基础
   - 减少对训练数据细节的依赖

---

## 🔧 参数说明

### AGI-ELO 数据课程参数

| 参数 | 默认值 | 说明 | 调优建议 |
|------|-------|------|---------|
| `--p0` | 0.7 | 初始数据覆盖率 | 更高(0.8)→更快收敛<br>更低(0.5)→更强课程 |
| `--E_sched` | 0.25 | 达到100%数据的epoch比例 | 更低(0.2)→更快用全量数据<br>更高(0.4)→更长的课程 |
| `--block_size` | 2000 | 块内shuffle大小 | 更小→更多随机性<br>更大→更强排序 |

**课程进度示例** (200 epochs):
- Epoch 0: 70% 数据
- Epoch 25: 80% 数据  
- Epoch 50: 100% 数据（达到全量）
- Epoch 51-200: 持续100%

### CBS 模型课程参数

| 参数 | 默认值 | 说明 | 调优建议 |
|------|-------|------|---------|
| `--start_std` | 1.2 | 初始高斯平滑强度 | 更高(1.5)→更强模糊<br>更低(0.8)→更弱课程 |
| `--grow_factor` | 0.88 | std衰减因子 | 更小(0.85)→衰减更快<br>更大(0.92)→衰减更慢 |
| `--grow_interval` | 3 | 更新间隔 | 更小→更频繁更新<br>更大→更稳定 |
| `--sync_curriculum` | True | 是否与数据课程同步 | True→双重同步<br>False→独立更新 |

**同步策略** (`sync_curriculum=True`):
```
std(epoch) = start_std × (1 - 0.9 × data_coverage)
```
- data_coverage=0.7 → std=1.2×0.37=0.44
- data_coverage=1.0 → std=1.2×0.1=0.12

### 正则化参数

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `--label_smoothing` | 0.1 | 标签平滑 |
| `--weight_decay` | 5e-4 | 权重衰减 |
| `--early_stop_patience` | 25 | 早停耐心 |

---

## 🚀 快速开始

### 方法1：使用运行脚本（推荐）

```bash
cd /home/student/CurBench
chmod +x run_cbs_agi_elo_hybrid.sh
./run_cbs_agi_elo_hybrid.sh
```

### 方法2：在tmux中运行

```bash
# 进入tmux会话
tmux attach -t train

# 或创建新会话
# tmux new -s hybrid_train

# 激活环境
conda activate tqz-curbench

# 运行训练
cd /home/student/CurBench
bash run_cbs_agi_elo_hybrid.sh
```

### 方法3：直接运行Python脚本

```bash
cd /home/student/CurBench

python examples/cbs_agi_elo_hybrid.py \
    --data tinyimagenet \
    --net resnet18 \
    --gpu 0 \
    --epochs 200 \
    --rating_csv tmp.csv \
    --p0 0.7 \
    --E_sched 0.25 \
    --start_std 1.2 \
    --sync_curriculum \
    --use_per_class_curriculum \
    --interleave_classes \
    > log_hybrid.txt 2>&1
```

---

## 📈 预期效果

### 与单一方法的对比

| 方法 | 预期验证准确率 | 训练稳定性 | 泛化能力 |
|------|-------------|-----------|---------|
| Vanilla (无课程) | ~35-40% | ★★☆ | ★★☆ |
| AGI-ELO only | ~42-47% | ★★★ | ★★★ |
| CBS only | ~40-45% | ★★★ | ★★★ |
| **CBS + AGI-ELO Hybrid** | **~48-52%** | **★★★★** | **★★★★** |

### 为什么混合方法更好？

1. **互补优势**
   - AGI-ELO: 选对样本
   - CBS: 控制模型复杂度
   - 结合: 在对的时间用对的样本学对的特征

2. **双重正则化**
   - 数据课程防止过早遇到困难样本
   - 模型课程防止过早学习细节特征

3. **同步策略**
   - 数据和模型难度同步增加
   - 避免不匹配（如：困难数据+简单模型）

---

## 🔍 关键改进点

相比于原始AGI-ELO方法，此混合方案的改进：

### 1. **同步双重课程**
```python
# 数据覆盖率与CBS平滑度同步
coverage = 0.7 + 0.3 * (epoch / 50)  # 0.7→1.0
std = 1.2 * (1 - 0.9 * coverage)      # 1.2→0.12
```

### 2. **更快达到全量数据** 
- 从`E_sched=0.5`改为`0.25`
- 在epoch 50就用上所有数据（原本需要epoch 100）

### 3. **类内课程 + 类别交错**
```python
# 每个类内从简单到困难排序
# 然后交错采样：类0[0], 类1[0], ..., 类0[1], 类1[1], ...
# 好处：每个batch都包含所有类别的简单样本
```

### 4. **更小的block_size**
- 从5000降到2000
- 更多随机性，更好的泛化

### 5. **综合正则化**
- Label Smoothing (0.1)
- Weight Decay (5e-4)  
- Early Stopping (patience=25)
- CBS平滑（天然正则化）

---

## 📊 监控训练进度

### 查看实时日志
```bash
tail -f log_cbs_agi_elo_hybrid*.txt
```

### 关键指标

**每个epoch输出**:
```
Epoch 10/200
================================================================================
📊 Curriculum Status:
  - Data coverage: 77.0%        # 数据课程进度
  - CBS smoothing std: 0.3456    # 模型课程进度
  - Samples this epoch: 69300    # 本轮使用的样本数

📈 Train Loss: 2.3456, Train Acc: 42.30%
📊 Valid Acc: 38.50% (Best: 39.20%)
✨ New best validation accuracy!
```

**关注点**:
1. Valid Acc 是否稳步上升
2. 是否出现Best标记（说明在改进）
3. Patience计数器（接近25就要早停了）

---

## 🎛️ 调优建议

### 场景1：验证集准确率上升太慢

**可能原因**: 课程太保守，学习速度慢

**解决方案**:
```bash
# 更快使用全部数据
--E_sched 0.2  # 从0.25降到0.2

# 更高的初始覆盖率
--p0 0.8  # 从0.7提到0.8

# CBS更快衰减
--grow_factor 0.85  # 从0.88降到0.85
```

### 场景2：训练后期过拟合

**可能原因**: 正则化不足

**解决方案**:
```bash
# 增强Label Smoothing
--label_smoothing 0.15  # 从0.1提到0.15

# 增加Weight Decay
--weight_decay 1e-3  # 从5e-4提到1e-3

# 更早Early Stop
--early_stop_patience 15  # 从25降到15
```

### 场景3：想要最强的课程学习效果

**可能原因**: 追求最佳泛化，不怕训练慢

**解决方案**:
```bash
# 更低的初始覆盖
--p0 0.5

# 更长的课程
--E_sched 0.4

# 更强的CBS平滑
--start_std 1.5

# 更慢的衰减
--grow_factor 0.92
```

---

## 🔬 实验分析

### tmp.csv的评分分布

```bash
# 查看评分统计
python -c "
import pandas as pd
df = pd.read_csv('tmp.csv')
print(f'Total samples: {len(df)}')
print(f'Rating range: [{df[\"Rating\"].min():.1f}, {df[\"Rating\"].max():.1f}]')
print(f'Rating mean: {df[\"Rating\"].mean():.1f}')
print(f'Rating std: {df[\"Rating\"].std():.1f}')
"
```

### 可视化课程进度

```python
import matplotlib.pyplot as plt
import numpy as np

epochs = np.arange(200)
p0, E_sched = 0.7, 0.25
schedule_epochs = int(E_sched * 200)

# 数据覆盖率
coverage = np.where(epochs < schedule_epochs,
                   p0 + (1-p0) * epochs / schedule_epochs,
                   1.0)

# CBS std
start_std = 1.2
std = start_std * (1 - 0.9 * coverage)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs, coverage)
plt.xlabel('Epoch')
plt.ylabel('Data Coverage')
plt.title('AGI-ELO Data Curriculum')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, std)
plt.xlabel('Epoch')
plt.ylabel('Smoothing Std')
plt.title('CBS Model Curriculum')
plt.grid(True)

plt.tight_layout()
plt.savefig('curriculum_schedule.png')
print("✓ Saved curriculum_schedule.png")
```

---

## ❓ FAQ

### Q1: 为什么要同步两个课程？
**A**: 确保数据难度和模型复杂度匹配。早期用简单数据+简单模型，后期用困难数据+复杂模型。

### Q2: 可以只用AGI-ELO不用CBS吗？
**A**: 可以，但效果会差一些。CBS提供了额外的模型正则化和特征层次学习。

### Q3: tmp.csv必须是100000条吗？
**A**: 不是，只要包含训练集中图像的Rating即可。未在csv中的样本会被忽略。

### Q4: 训练需要多久？
**A**: TinyImageNet + ResNet18 约12-15小时（单GPU）。可能会因Early Stopping提前结束。

### Q5: 如何判断是否过拟合？
**A**: 观察Train Acc和Valid Acc的差距。如果Train Acc >> Valid Acc (差距>15%)，说明过拟合。

---

## 📚 参考文献

1. **CBS原文**: "Curriculum by Smoothing", NeurIPS 2020  
   https://proceedings.neurips.cc/paper/2020/file/f6a673f09493afcd8b129a0bcf1cd5bc-Paper.pdf

2. **Curriculum Learning**: "Curriculum Learning", ICML 2009

3. **Label Smoothing**: "Rethinking the Inception Architecture", CVPR 2016

---

## 🎉 总结

**CBS + AGI-ELO Hybrid 是一个双重课程学习方法**：
- ✅ **数据课程**: 从简单到困难的样本选择（AGI-ELO）
- ✅ **模型课程**: 从模糊到清晰的特征学习（CBS）
- ✅ **同步策略**: 两个课程协同工作
- ✅ **防过拟合**: 多重正则化技术
- ✅ **易于使用**: 一键运行脚本

预期比单一方法提升 **5-10%** 的验证准确率！

---

## 📞 使用反馈

如有问题或建议，请查看日志文件或调整参数重试。

**祝训练顺利！** 🚀

