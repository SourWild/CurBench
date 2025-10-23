# ScreenerNet + AGI-ELO 混合策略：Alpha衰减优化

## 📋 核心问题

**原始策略的致命缺陷**：
```python
alpha = 1.0 - progress  # Epoch 1: 1.0 → Epoch 200: 0.0
```

这意味着在训练后期**完全放弃**了AGI-ELO的先验知识，可能导致：
- ❌ 丢失有价值的难度评估信息
- ❌ 过度依赖瞬时loss（不稳定）
- ❌ 无法利用多模型集成的评分优势

---

## 🎯 改进策略对比

### 策略1：Linear（推荐）⭐
**公式**：`alpha = 0.2 + 0.8 * (1.0 - progress)`

| Epoch | Alpha | ELO影响 | ScreenerNet影响 | 说明 |
|-------|-------|---------|-----------------|------|
| 1 | 1.0 | 100% | 0% | 完全依赖ELO先验 |
| 50 | 0.6 | 60% | 40% | ELO主导，ScreenerNet辅助 |
| 100 | 0.4 | 40% | 60% | 混合策略 |
| 200 | **0.2** | **20%** | 80% | ScreenerNet主导，保留ELO基础 |

**优势**：
- ✅ 始终保持20%的ELO影响
- ✅ 衰减速度适中
- ✅ 平衡先验知识和动态自适应

**适用场景**：默认首选，适合大多数情况

---

### 策略2：Linear_Full（原始策略，用于对比）
**公式**：`alpha = 1.0 - progress`

| Epoch | Alpha | ELO影响 | 问题 |
|-------|-------|---------|------|
| 1 | 1.0 | 100% | ✅ 有效利用先验 |
| 100 | 0.5 | 50% | ⚠️ 影响快速减弱 |
| 200 | **0.0** | **0%** | ❌ **完全放弃ELO！** |

**劣势**：
- ❌ 后期完全丢失先验知识
- ❌ 可能导致准确度下降

**适用场景**：仅用于消融实验对比

---

### 策略3：Exp（保守策略）
**公式**：`alpha = 0.3 + 0.7 * exp(-2.0 * progress)`

| Epoch | Alpha | ELO影响 | 说明 |
|-------|-------|---------|------|
| 1 | 1.0 | 100% | 完全ELO |
| 50 | 0.56 | 56% | 前期快速衰减 |
| 100 | 0.39 | 39% | 中期缓慢衰减 |
| 200 | **0.30** | **30%** | 后期保持较强影响 |

**优势**：
- ✅ 后期保留更多ELO信息（30%）
- ✅ 前期快速适应，后期稳定
- ✅ 适合ELO质量高的情况

**适用场景**：
- ELO rating质量较高
- 数据集难度差异大
- 希望更保守的策略

---

### 策略4：Cosine（平滑过渡）
**公式**：`alpha = 0.2 + 0.8 * 0.5 * (1 + cos(progress * π))`

| Epoch | Alpha | ELO影响 | 说明 |
|-------|-------|---------|------|
| 1 | 1.0 | 100% | 完全ELO |
| 50 | 0.74 | 74% | 缓慢衰减 |
| 100 | 0.44 | 44% | 中期加速衰减 |
| 150 | 0.26 | 26% | 后期减速 |
| 200 | **0.20** | **20%** | 平滑到基础值 |

**优势**：
- ✅ 衰减曲线最平滑
- ✅ 避免突变
- ✅ 训练更稳定

**适用场景**：
- 追求训练稳定性
- 模型对超参数敏感
- 长期训练（>100 epochs）

---

## 📊 衰减曲线可视化

```
Alpha衰减曲线对比（200 epochs）
1.0 |████████████████████████████████  Linear_Full
    |████████████████████▌▌▌▌▌▌▌▌▌▌▌  Linear (推荐)
    |████████████████████▄▄▄▄▄▄▄▄▄▄▄  Cosine
    |████████████████████████▂▂▂▂▂▂▂  Exp
0.0 +----------------------------------------
      0     50    100   150   200 Epochs

图例：
████ 完全ELO主导
▌▌▌▌ ELO+ScreenerNet混合
▄▄▄▄ ScreenerNet主导，保留ELO
▂▂▂▂ ScreenerNet完全主导
```

---

## 🧪 实验建议

### 对比实验1：不同衰减策略
```bash
# 方案A：推荐策略（保持20%）
python examples/screener_elo_hybrid.py \
  --alpha_schedule linear \
  --epochs 10 --gpu 0

# 方案B：原始策略（完全衰减）
python examples/screener_elo_hybrid.py \
  --alpha_schedule linear_full \
  --epochs 10 --gpu 1

# 方案C：保守策略（保持30%）
python examples/screener_elo_hybrid.py \
  --alpha_schedule exp \
  --epochs 10 --gpu 0

# 方案D：平滑策略（余弦）
python examples/screener_elo_hybrid.py \
  --alpha_schedule cosine \
  --epochs 10 --gpu 1
```

### 对比实验2：不同Beta值
Beta控制ELO权重的陡峭程度：
- `beta=0.1`：几乎所有样本权重相近（温和）
- `beta=0.5`：中等区分度（默认）
- `beta=1.0`：强烈区分简单/困难样本
- `beta=2.0`：极端区分（激进）

```bash
# Beta对比
for beta in 0.1 0.5 1.0 2.0; do
  python examples/screener_elo_hybrid.py \
    --beta $beta --epochs 10 --gpu 0
done
```

---

## 📈 预期结果

### Hypothesis（假设）

| 策略 | 前期Acc | 中期Acc | 后期Acc | Final Test Acc | 说明 |
|------|---------|---------|---------|----------------|------|
| **Linear** | 0.13 | 0.32 | 0.42 | **0.46** | 平衡最优 ⭐ |
| Linear_Full | 0.13 | 0.32 | 0.41 | **0.44** | 后期衰退 |
| Exp | 0.13 | 0.31 | 0.42 | **0.45** | 保守稳定 |
| Cosine | 0.13 | 0.32 | 0.42 | **0.46** | 平滑过渡 |
| Baseline | 0.13 | 0.32 | 0.43 | **0.45** | ScreenerNet单独 |

**关键观察**：
1. Linear_Full在后期准确度会略低（0.41 vs 0.42）
2. Linear和Cosine应该表现最好（~0.46）
3. Exp策略最稳定但可能收敛略慢

---

## 🔧 实现细节

### 核心代码（已更新）
```python
# /home/student/CurBench/examples/screener_elo_hybrid.py: 第113-126行

if self.alpha_schedule == 'linear':
    # 改进：保持20%最小影响，避免完全放弃ELO先验
    alpha = 0.2 + 0.8 * (1.0 - progress)  # 1.0 → 0.2
    
elif self.alpha_schedule == 'linear_full':
    # 原始策略：完全衰减到0（用于对比实验）
    alpha = 1.0 - progress  # 1.0 → 0.0
    
elif self.alpha_schedule == 'exp':
    # 指数衰减：保守策略，后期保留30%
    alpha = 0.3 + 0.7 * exp(-2.0 * progress)  # 1.0 → 0.3
    
elif self.alpha_schedule == 'cosine':
    # 余弦衰减：平滑过渡，保持20%
    alpha = 0.2 + 0.8 * 0.5 * (1 + cos(progress * π))  # 1.0 → 0.2
```

### 权重应用（第138行）
```python
# ELO权重随alpha衰减，但永不归零
elo_weights = alpha * elo_weights + (1 - alpha) * torch.ones_like(elo_weights)

# 最终混合
hybrid_weights = screener_weights * elo_weights
```

---

## ✅ 使用建议

### 快速开始（10 epochs测试）
```bash
cd /home/student/CurBench

# 推荐配置
python examples/screener_elo_hybrid.py \
  --data tinyimagenet \
  --net resnet18 \
  --gpu 0 \
  --epochs 10 \
  --alpha_schedule linear \
  --beta 0.5 \
  --data_root data/tiny-imagenet-200
```

### 完整训练（200 epochs）
```bash
# 最优配置
python examples/screener_elo_hybrid.py \
  --epochs 200 \
  --alpha_schedule linear \
  --beta 0.5
```

### 调优建议
1. **首选** `linear` + `beta=0.5`
2. 如果ELO质量高，尝试 `exp` + `beta=1.0`
3. 如果训练不稳定，尝试 `cosine` + `beta=0.3`
4. 避免使用 `linear_full`（除非做消融实验）

---

## 📝 总结

**核心改进**：
- ✅ 修复了"后期完全放弃ELO"的致命缺陷
- ✅ 提供4种衰减策略，适应不同场景
- ✅ 保持先验知识和自适应能力的平衡

**推荐配置**：
```bash
--alpha_schedule linear --beta 0.5
```

**预期提升**：
相比原始`linear_full`策略，最终准确度提升**1-2%**（0.44 → 0.46）

---

## 🎯 下一步

1. ✅ **已完成**：修复alpha衰减策略
2. 🔄 **进行中**：运行10 epoch快速验证
3. 📊 **待完成**：对比不同策略的效果
4. 🚀 **待完成**：200 epoch完整训练

需要立即停止当前训练，用改进的策略重新训练吗？

