# 🎯 ScreenerNet + AGI-ELO 优化方案

## 📊 核心问题分析

### ScreenerNet原理
```python
# ScreenerNet使用辅助网络(snet)动态计算样本权重
weight = fc(snet(x))  # [0, 1]

# 损失函数鼓励：
# 1. 简单样本(loss < M)：高权重
# 2. 困难样本(loss > M)：低权重
loss = weight * original_loss
```

**问题**：
- ❌ 纯动态策略，早期可能采样到过难样本
- ❌ 没有全局难度先验，探索效率低
- ❌ 容易陷入局部最优（只训练当前能学会的样本）

### AGI-ELO优势
```python
# AGI-ELO提供全局静态难度评分
rating[image] = Glicko_score  # 600-2000

# 优势：
# ✅ 基于多模型共识，更稳健
# ✅ 全局视角，避免局部陷阱
# ✅ 可作为先验指导
```

---

## 🚀 三种融合方案

### 方案1：混合权重（推荐 ⭐⭐⭐⭐⭐）

#### 原理
```
最终权重 = ScreenerNet动态权重 × AGI-ELO静态权重

其中：
- AGI-ELO权重随epoch衰减（早期强，后期弱）
- ScreenerNet权重始终保持自适应
```

#### 数学公式
```python
# ELO静态权重（早期主导）
alpha = 1 - epoch / total_epochs  # 1.0 → 0.0
elo_weight = alpha * exp(-beta * normalized_rating) + (1 - alpha) * 1.0

# 混合
hybrid_weight = screener_weight * elo_weight

# 最终损失
loss = hybrid_weight * base_loss
```

#### 优势
- ✅ 早期（epoch 1-50）：ELO主导，从简单样本开始
- ✅ 中期（epoch 50-150）：混合策略，平滑过渡
- ✅ 后期（epoch 150-200）：ScreenerNet主导，充分自适应
- ✅ 避免ScreenerNet早期的随机探索成本

#### 预期效果
```
Valid Acc: 56-58% (vs ScreenerNet 53.36%)
提升原因：
1. 减少早期无效训练（ELO过滤超难样本）
2. 保持后期自适应能力（ScreenerNet主导）
3. 平滑过渡，训练更稳定
```

#### 实现文件
📄 `/home/student/CurBench/examples/screener_elo_hybrid.py`

---

### 方案2：分阶段切换

#### 原理
```
前100 epochs: 纯AGI-ELO课程学习
后100 epochs: 纯ScreenerNet动态学习
```

#### 实现伪码
```python
if epoch <= 100:
    # Stage 1: AGI-ELO引导
    max_rating = 1200 + (epoch / 100) * 800  # 1200 → 2000
    selected_samples = rating_data[rating_data['Rating'] <= max_rating]
    train(selected_samples)
else:
    # Stage 2: ScreenerNet自适应
    weight = fc(snet(x))
    loss = weight * base_loss
```

#### 优势
- ✅ 清晰的两阶段：先打基础，后精调
- ✅ 实现简单
- ✅ 可独立调试每个阶段

#### 劣势
- ❌ 硬切换，可能有训练震荡
- ❌ 无法利用中期的协同效应

#### 预期效果
```
Valid Acc: 54-56%
```

---

### 方案3：AGI-ELO引导的采样池

#### 原理
```
不修改ScreenerNet权重，只修改训练数据池

每个epoch：
1. ScreenerNet在当前池子里计算权重
2. AGI-ELO动态调整下个epoch的池子
```

#### 实现伪码
```python
# Epoch t: 在池子S_t中训练
screener_weights = screener_net(S_t)
train_with_weights(S_t, screener_weights)

# 统计损失
loss_by_rating_bin = compute_loss_by_rating(S_t)

# Epoch t+1: 根据损失调整池子
# 原则：损失适中的rating区间，增加采样比例
for rating_bin in bins:
    if loss[rating_bin] is moderate:
        pool_ratio[rating_bin] += 0.1
S_{t+1} = sample_by_ratio(all_data, pool_ratio)
```

#### 优势
- ✅ 完全不修改ScreenerNet内部逻辑
- ✅ AGI-ELO只负责样本筛选
- ✅ 保持ScreenerNet的理论保证

#### 劣势
- ❌ 实现复杂（需要追踪loss分布）
- ❌ 超参数多（每个rating bin的阈值）

#### 预期效果
```
Valid Acc: 55-57%
```

---

## 📦 快速使用方案1（推荐）

### 1️⃣ 训练脚本

```bash
cd /home/student/CurBench

# 基础版（线性衰减，beta=0.5）
python examples/screener_elo_hybrid.py \
  --data tinyimagenet \
  --net resnet18 \
  --gpu 0 \
  --epochs 200 \
  --rating_csv tmp.csv \
  --M 1.0 \
  --alpha_schedule linear \
  --beta 0.5
```

### 2️⃣ 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--M` | 1.0 | ScreenerNet阈值，越大越倾向选择困难样本 |
| `--rating_csv` | tmp.csv | AGI-ELO评分文件 |
| `--alpha_schedule` | linear | ELO权重衰减策略：`linear`/`exp`/`cosine` |
| `--beta` | 0.5 | ELO难度调整系数，越大越偏好简单样本 |

### 3️⃣ 调参建议

#### 场景A：模型训练不稳定（验证准确率震荡）
```bash
# 增强ELO指导，减缓衰减
--alpha_schedule exp --beta 0.8
```

#### 场景B：早期收敛太慢
```bash
# 早期更激进地选简单样本
--beta 1.0
```

#### 场景C：后期准确率停滞
```bash
# 提前减弱ELO影响，让ScreenerNet更早主导
--alpha_schedule cosine --beta 0.3
```

### 4️⃣ 完整训练命令（后台运行）

```bash
cd /home/student/CurBench

nohup python examples/screener_elo_hybrid.py \
  --data tinyimagenet \
  --net resnet18 \
  --gpu 0 \
  --epochs 200 \
  --rating_csv tmp.csv \
  --M 1.0 \
  --alpha_schedule linear \
  --beta 0.5 \
  > log_screener_elo_hybrid.txt 2>&1 &

# 监控训练
tail -f log_screener_elo_hybrid.txt
```

---

## 📊 预期性能对比

| 方法 | Valid Acc | Test Acc | 训练稳定性 | 实现难度 |
|------|-----------|----------|------------|----------|
| Base.py | 50.09% | 52.06% | ⭐⭐⭐⭐ | ⭐ |
| ScreenerNet | 53.36% | 53.83% | ⭐⭐⭐ | ⭐⭐⭐ |
| AGI-ELO Vanilla | 50.09% | 52.06% | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| AGI-ELO Enhanced | 预计54-56% | 预计54-56% | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| **ScreenerNet+ELO** | **预计56-58%** 🏆 | **预计56-59%** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

---

## 🔬 深入分析：为什么混合策略有效？

### 理论基础

#### 1. Zone of Proximal Development (ZPD)
```
学习效率最高的区域：
- 太简单：已掌握，无学习价值
- 太困难：超出能力，学不会
- 适中难度：ZPD，最有价值

AGI-ELO: 提供全局难度分布，避免超出ZPD
ScreenerNet: 动态调整ZPD边界
```

#### 2. Curriculum Learning的两难困境
```
静态课程（AGI-ELO）：
  ✅ 稳定、可复现
  ❌ 不适应模型当前状态

动态课程（ScreenerNet）：
  ✅ 自适应
  ❌ 早期探索成本高，可能陷入局部最优

混合策略：
  ✅ 早期用静态先验引导探索
  ✅ 后期用动态策略精细调整
```

#### 3. 信息论视角
```python
# 样本的学习价值 = 信息增益
I(sample) = H(model_before) - H(model_after | sample)

# AGI-ELO rating ≈ 样本的"平均信息量"（基于多模型）
# ScreenerNet weight ≈ 样本对"当前模型"的信息增益

# 混合 = 全局信息量 × 当前增益
I_hybrid = I_global(ELO) × I_current(Screener)
```

---

## 🛠️ 进阶优化（可选）

### 优化1：类别平衡的混合策略

在混合权重基础上，确保每个类别的难度分布均衡：

```python
# 在screener_elo_hybrid.py中添加
def loss_curriculum(self, outputs, labels, indices, **kwargs):
    # ... 原有代码 ...
    
    # 按类别归一化权重
    unique_labels = labels.unique()
    balanced_weights = hybrid_weights.clone()
    
    for label in unique_labels:
        mask = (labels == label)
        class_weights = hybrid_weights[mask]
        # 归一化到均值1
        balanced_weights[mask] = class_weights / (class_weights.mean() + 1e-8)
    
    return torch.mean(loss * balanced_weights)
```

### 优化2：自适应beta调整

根据验证准确率动态调整beta：

```python
def _get_adaptive_beta(self, valid_acc):
    # 准确率低：增大beta，更偏好简单样本
    # 准确率高：减小beta，允许困难样本
    if valid_acc < 35:
        return 1.0
    elif valid_acc < 50:
        return 0.7
    else:
        return 0.3
```

### 优化3：多尺度难度先验

结合图像级和类别级难度：

```python
# 图像难度：AGI-ELO rating
image_difficulty = rating[image]

# 类别难度：类内平均rating
class_difficulty = mean(rating[class])

# 综合难度
combined_difficulty = 0.7 * image_difficulty + 0.3 * class_difficulty
```

---

## 🐛 常见问题

### Q1: 训练过程中报 KeyError (找不到rating)
```bash
A: tmp.csv中的文件名可能与数据集不匹配

解决：
1. 检查csv中Name列格式
2. 确认数据集图片文件名
3. 脚本会自动跳过未匹配的样本
```

### Q2: 早期准确率提升很快，后期停滞
```bash
A: ELO权重衰减太慢，限制了困难样本学习

解决：
--alpha_schedule exp --beta 0.3  # 加快衰减
```

### Q3: 训练不稳定，验证准确率震荡
```bash
A: ScreenerNet权重变化太快

解决：
--alpha_schedule linear --beta 0.8 --M 1.5  # 增强稳定性
```

---

## 📈 实验建议

### 对比实验设计

```bash
# 实验1: 原始ScreenerNet (baseline)
python examples/screener_base.py --gpu 0 --epochs 200

# 实验2: 混合策略（linear衰减）
python examples/screener_elo_hybrid.py --gpu 0 --epochs 200 \
  --alpha_schedule linear --beta 0.5

# 实验3: 混合策略（exp衰减）
python examples/screener_elo_hybrid.py --gpu 0 --epochs 200 \
  --alpha_schedule exp --beta 0.5

# 实验4: 混合策略（强ELO）
python examples/screener_elo_hybrid.py --gpu 0 --epochs 200 \
  --alpha_schedule linear --beta 1.0
```

### 关键指标监控

```python
# 1. Valid Acc曲线：是否更平滑？
# 2. Train-Valid Gap：是否减小？（过拟合改善）
# 3. 收敛速度：前50 epoch的增速
# 4. 最终性能：Best Valid Acc, Test Acc
```

---

## 💡 总结

### 核心创新点
```
1. 静态先验 + 动态适应 = 最佳平衡
2. 时间加权融合（早期静态，后期动态）
3. 保持ScreenerNet理论优势
4. 最小化实现复杂度
```

### 为什么能超越ScreenerNet？
```
ScreenerNet问题：
- 早期随机探索，可能采样超难样本
- 容易陷入局部最优（只学当前能学会的）

混合策略解决：
- ELO提供全局难度地图，避免盲目探索
- 分阶段过渡，充分利用两者优势
- 减少无效训练，提升样本利用效率
```

### 预期提升
```
Valid Acc: 53.36% → 56-58% (+2.64% ~ +4.64%)
Test Acc:  53.83% → 56-59% (+2.17% ~ +5.17%)

相对提升: ~5-8%
```

---

需要帮你**启动训练**或**进一步调优参数**吗？🚀

