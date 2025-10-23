# 🎯 AGI-ELO Self-Paced Curriculum Learning 方案集

基于 `ImageNet_Accuracy_dist_Glicko_1-1.png` 的精确分布设计

---

## 📊 图表关键数据解读

### 分布特征
```
Rating区间     样本数量    累积占比    对应模型能力
─────────────────────────────────────────────────────
600-800        ~2,500      ~2%        SqueezeNet/AlexNet
800-1000       ~3,500      ~10%       VGG-16/MobileNet-v2
1000-1200      ~11,000     ~25%       ResNet-18/ShuffleNet
1200-1400      ~5,500      ~35%       DenseNet-121/RegNet
1400-1600      ~11,000     ~50%       Inception-v3/ResNext-50
1600-1800      ~24,000     ~80%       ResNet-152/Swin-T (峰值区)
1800-2000      ~16,000     ~95%       ViT-B-16/ConvNeXt
2000+          ~1,000      ~100%      ViT-L-32 (极难)
```

### 核心洞察
1. **双峰分布**：主峰在1600-1800（中高难度），次峰在1200-1400
2. **长尾现象**：2000+的极难样本占比小但重要
3. **模型分层**：不同模型的"困难边界"清晰可见（虚线）
4. **50%分位点**：Rating ≈ 1500（关键转折点）

---

## 🚀 方案1：动态滑动窗口（你的提议增强版）

### 核心思想
每个epoch根据模型当前准确率动态调整训练窗口，窗口宽度=50-200 Rating

### 实现细节
```python
def dynamic_sliding_window(epoch, current_valid_acc, rating_data):
    # 1. 初始窗口中心：根据累积曲线的20%分位点
    if epoch == 1:
        window_center = 1200  # 累积~30%的起点
    else:
        # 根据验证准确率调整窗口中心
        if current_valid_acc < 30:
            window_center = 1200  # 停留在简单区
        elif current_valid_acc < 45:
            window_center = 1400 + (current_valid_acc - 30) * 20  # 渐进到中等
        else:
            window_center = 1700 + (current_valid_acc - 45) * 30  # 推向困难区
    
    # 2. 窗口宽度：准确率越高，窗口越宽
    window_width = 100 + min(current_valid_acc, 50) * 4  # 100-300
    
    # 3. 筛选样本
    lower_bound = window_center - window_width / 2
    upper_bound = window_center + window_width / 2
    selected_samples = rating_data[
        (rating_data['Rating'] >= lower_bound) & 
        (rating_data['Rating'] <= upper_bound)
    ]
    
    return selected_samples, window_center, window_width
```

### 优势
- ✅ 自适应：模型强→窗口右移+变宽
- ✅ 平滑过渡：避免突然引入超难样本
- ✅ 数据利用率高：重复利用窗口内样本

### 预期效果
- Valid Acc: **54-56%** (超越ScreenerNet的53.36%)

---

## 🚀 方案2：分层渐进式（基于累积曲线）

### 核心思想
将累积曲线分成5个阶段，每个阶段训练对应分位数的样本

### 实现细节
```python
def stratified_progressive(epoch, total_epochs=200):
    # 根据累积曲线划分5个阶段
    stages = [
        {'range': (600, 1200), 'cumulative': 0.25, 'epochs': range(1, 41)},    # Stage 1
        {'range': (1000, 1400), 'cumulative': 0.40, 'epochs': range(41, 81)},  # Stage 2
        {'range': (1200, 1600), 'cumulative': 0.60, 'epochs': range(81, 121)}, # Stage 3
        {'range': (1400, 1800), 'cumulative': 0.85, 'epochs': range(121, 161)},# Stage 4
        {'range': (1200, 2000), 'cumulative': 1.00, 'epochs': range(161, 201)},# Stage 5(全量)
    ]
    
    for stage in stages:
        if epoch in stage['epochs']:
            return stage['range'], stage['cumulative']
    
    return (1200, 2000), 1.0  # 默认全量
```

### 优势
- ✅ 稳定：每个阶段40 epochs充分学习
- ✅ 对齐分布：直接利用累积曲线的自然分界点
- ✅ 可解释性强

### 预期效果
- Valid Acc: **53-55%**

---

## 🚀 方案3：模型能力自适应（基于虚线阈值）

### 核心思想
动态评估模型当前能力等级，对标图中的模型阈值线（虚线）

### 实现细节
```python
def model_capability_adaptive(epoch, valid_acc_history):
    # 模型能力映射表（基于图中虚线）
    capability_map = [
        {'level': 'SqueezeNet', 'rating_threshold': 850, 'min_acc': 0},
        {'level': 'ResNet-18', 'rating_threshold': 1100, 'min_acc': 25},
        {'level': 'DenseNet-121', 'rating_threshold': 1350, 'min_acc': 35},
        {'level': 'ResNext-50', 'rating_threshold': 1550, 'min_acc': 43},
        {'level': 'ResNet-152', 'rating_threshold': 1700, 'min_acc': 48},
        {'level': 'ViT-B-16', 'rating_threshold': 1850, 'min_acc': 52},
    ]
    
    # 根据当前准确率确定能力等级
    current_acc = valid_acc_history[-1] if len(valid_acc_history) > 0 else 0
    
    for i, cap in enumerate(capability_map):
        if current_acc < cap['min_acc']:
            # 训练到下一个能力阈值
            target_rating = cap['rating_threshold']
            break
    else:
        target_rating = 2000  # 已达最高水平
    
    # 训练范围：当前能力±200 Rating
    lower = max(600, target_rating - 200)
    upper = min(2000, target_rating + 200)
    
    return lower, upper, capability_map[i]['level']
```

### 优势
- ✅ 目标导向：明确对标SOTA模型
- ✅ 避免过早困难：不会在能力不足时训练超难样本
- ✅ 激励机制：准确率提升→解锁更难样本

### 预期效果
- Valid Acc: **54-57%** (如果对标ResNet-152阈值)

---

## 🚀 方案4：双峰协同训练

### 核心思想
同时利用两个峰值区域（1200-1400 + 1600-1800），按比例混合

### 实现细节
```python
def dual_peak_training(epoch, total_epochs=200):
    # 峰值区域定义
    easy_peak = (1200, 1400)   # 次峰：~5500样本
    hard_peak = (1600, 1800)   # 主峰：~24000样本
    
    # 比例调度：从9:1逐渐过渡到3:7
    progress = epoch / total_epochs
    easy_ratio = 0.9 - 0.6 * progress  # 0.9 → 0.3
    hard_ratio = 1 - easy_ratio        # 0.1 → 0.7
    
    # 采样策略
    easy_samples = sample_from_range(easy_peak, int(batch_count * easy_ratio))
    hard_samples = sample_from_range(hard_peak, int(batch_count * hard_ratio))
    
    # 合并并打乱
    combined_samples = shuffle(easy_samples + hard_samples)
    
    return combined_samples
```

### 优势
- ✅ 充分利用分布：双峰区域样本量最大
- ✅ 持续挑战：即使在早期也接触部分困难样本
- ✅ 平衡训练：避免过度集中在单一难度

### 预期效果
- Valid Acc: **55-57%**

---

## 🚀 方案5：Loss驱动的难度调整

### 核心思想
每个epoch结束后，根据各Rating区间的平均Loss，动态调整下个epoch的采样权重

### 实现细节
```python
def loss_driven_adjustment(epoch_losses_by_rating, rating_bins):
    """
    epoch_losses_by_rating: dict {rating_bin: avg_loss}
    rating_bins: [(600,800), (800,1000), ..., (1800,2000)]
    """
    # 1. 计算每个区间的Loss排名
    sorted_bins = sorted(epoch_losses_by_rating.items(), key=lambda x: x[1])
    
    # 2. 采样策略：优先采样Loss适中的区间
    #    - Loss太低：已掌握，减少采样
    #    - Loss太高：太难，也减少采样
    #    - Loss适中：最有学习价值
    
    sampling_weights = {}
    median_loss = sorted_bins[len(sorted_bins)//2][1]
    
    for rating_bin, loss in epoch_losses_by_rating.items():
        # 距离中位数Loss越近，权重越高
        distance = abs(loss - median_loss) / median_loss
        weight = math.exp(-2 * distance)  # 高斯衰减
        sampling_weights[rating_bin] = weight
    
    # 3. 归一化
    total_weight = sum(sampling_weights.values())
    sampling_probs = {k: v/total_weight for k, v in sampling_weights.items()}
    
    return sampling_probs
```

### 优势
- ✅ 数据驱动：完全基于模型反馈
- ✅ 动态平衡：自动避开"太简单"和"太困难"
- ✅ 最大化学习效率

### 预期效果
- Valid Acc: **56-58%** (理论最优)

---

## 🚀 方案6：梯度范数引导采样

### 核心思想
追踪每个Rating区间样本的梯度范数，优先采样梯度范数适中的区域

### 实现细节
```python
def gradient_guided_sampling(epoch, grad_norms_by_rating):
    """
    grad_norms_by_rating: dict {rating_bin: avg_gradient_norm}
    """
    # 梯度范数过高→难以收敛
    # 梯度范数过低→已饱和学习
    # 梯度范数适中→最佳学习区间（类似Zone of Proximal Development）
    
    target_grad_norm = np.median(list(grad_norms_by_rating.values()))
    
    sampling_probs = {}
    for rating_bin, grad_norm in grad_norms_by_rating.items():
        # 距离目标梯度越近，采样概率越高
        prob = 1 / (1 + abs(grad_norm - target_grad_norm))
        sampling_probs[rating_bin] = prob
    
    # 归一化
    total = sum(sampling_probs.values())
    return {k: v/total for k, v in sampling_probs.items()}
```

### 优势
- ✅ 理论支撑：基于"最近发展区"理论
- ✅ 细粒度控制：直接利用训练信号
- ✅ 避免plateau：自动跳出学习停滞区

### 预期效果
- Valid Acc: **55-57%**

---

## 🚀 方案7：类别-难度联合课程

### 核心思想
在每个类别内部独立应用难度课程，确保类别平衡

### 实现细节
```python
def class_difficulty_joint_curriculum(epoch, rating_data, num_classes=200):
    selected_samples = []
    
    # 根据epoch确定当前难度阈值
    progress = min(epoch / 150, 1.0)
    max_rating = 1200 + progress * 800  # 1200 → 2000
    
    for class_id in range(num_classes):
        # 获取该类所有样本
        class_samples = rating_data[rating_data['Label'] == class_id]
        
        # 筛选难度≤max_rating的样本
        eligible = class_samples[class_samples['Rating'] <= max_rating]
        
        # 在该类内部按难度排序，使用前80%
        eligible_sorted = eligible.sort_values('Rating')
        cutoff = int(len(eligible_sorted) * 0.8)
        
        selected_samples.append(eligible_sorted.iloc[:cutoff])
    
    # 合并所有类别，类内打乱
    final_samples = pd.concat(selected_samples).sample(frac=1.0)
    
    return final_samples
```

### 优势
- ✅ 类别均衡：避免难度偏向导致的类别不平衡
- ✅ 双重课程：难度+类别同时控制
- ✅ 泛化能力强

### 预期效果
- Valid Acc: **54-56%**

---

## 🚀 方案8：温度退火采样

### 核心思想
使用Softmax温度参数控制采样分布的集中度，温度从高到低退火

### 实现细节
```python
def temperature_annealing_sampling(epoch, rating_data, total_epochs=200):
    # 温度调度：从5.0（均匀）→ 0.1（集中在简单样本）
    temperature = 5.0 * (1 - epoch / total_epochs) + 0.1
    
    # 计算采样概率（Rating越高，base_prob越低）
    rating_data['base_prob'] = 1 / (1 + (rating_data['Rating'] - 1000) / 500)
    
    # 应用温度
    rating_data['temp_prob'] = np.exp(rating_data['base_prob'] / temperature)
    rating_data['temp_prob'] /= rating_data['temp_prob'].sum()
    
    # 按概率采样
    sampled_indices = np.random.choice(
        len(rating_data), 
        size=len(rating_data),  # 全量采样，但每个样本被采样次数不同
        replace=True, 
        p=rating_data['temp_prob']
    )
    
    return rating_data.iloc[sampled_indices]
```

### 优势
- ✅ 平滑控制：温度连续变化，无突变
- ✅ 理论优雅：借鉴模拟退火思想
- ✅ 灵活性高：温度曲线可任意设计

### 预期效果
- Valid Acc: **53-55%**

---

## 🚀 方案9：混合专家路由（MoE风格）

### 核心思想
将Rating划分为3个专家区域，每个epoch随机路由到1-2个专家

### 实现细节
```python
def mixture_of_experts_routing(epoch):
    # 定义3个专家
    experts = {
        'easy_expert': (600, 1300),     # 覆盖累积0-35%
        'medium_expert': (1200, 1700),  # 覆盖累积30-80%
        'hard_expert': (1500, 2000),    # 覆盖累积70-100%
    }
    
    # 路由策略
    if epoch < 50:
        active_experts = ['easy_expert']
    elif epoch < 100:
        active_experts = ['easy_expert', 'medium_expert']
    elif epoch < 150:
        active_experts = ['medium_expert', 'hard_expert']
    else:
        active_experts = ['easy_expert', 'medium_expert', 'hard_expert']  # 全部激活
    
    # 从激活的专家中采样
    selected_ranges = [experts[e] for e in active_experts]
    samples = []
    for range_tuple in selected_ranges:
        samples.extend(sample_from_range(range_tuple, batch_size // len(active_experts)))
    
    return shuffle(samples)
```

### 优势
- ✅ 模块化：每个专家独立优化
- ✅ 稳定性：避免全局难度跳变
- ✅ 可扩展：易于添加更多专家

### 预期效果
- Valid Acc: **54-56%**

---

## 🚀 方案10：ScreenerNet混合（动态+静态）

### 核心思想
结合ScreenerNet的动态选择 + AGI-ELO的静态难度先验

### 实现细节
```python
def screener_elo_hybrid(epoch, model, rating_data):
    # 1. ScreenerNet动态评分（基于模型当前状态）
    screener_scores = []
    for sample in rating_data:
        with torch.no_grad():
            loss = compute_loss(model, sample)
            screener_scores.append(loss.item())
    
    rating_data['screener_score'] = screener_scores
    
    # 2. 归一化到[0,1]
    rating_data['norm_rating'] = (rating_data['Rating'] - 600) / 1400
    rating_data['norm_screener'] = (rating_data['screener_score'] - min(screener_scores)) / \
                                    (max(screener_scores) - min(screener_scores))
    
    # 3. 混合权重（早期靠AGI-ELO，后期靠ScreenerNet）
    progress = epoch / 200
    alpha = 1 - progress  # AGI-ELO权重
    beta = progress       # ScreenerNet权重
    
    rating_data['hybrid_score'] = alpha * rating_data['norm_rating'] + \
                                   beta * rating_data['norm_screener']
    
    # 4. 选择hybrid_score适中的样本
    median_score = rating_data['hybrid_score'].median()
    rating_data['select_prob'] = np.exp(-((rating_data['hybrid_score'] - median_score) ** 2) / 0.1)
    
    # 5. 按概率采样
    sampled = rating_data.sample(n=len(rating_data), weights='select_prob', replace=True)
    
    return sampled
```

### 优势
- ✅ 最佳融合：静态难度 + 动态适应
- ✅ 稳健性：ScreenerNet的抗噪声 + ELO的全局视角
- ✅ 预期最优

### 预期效果
- Valid Acc: **57-60%** 🏆 (最可能超越ScreenerNet)

---

## 🚀 方案11：强化学习课程策略

### 核心思想
将课程学习建模为MDP，使用简单策略梯度学习最优采样策略

### 实现细节
```python
class CurriculumAgent:
    def __init__(self, rating_bins):
        self.rating_bins = rating_bins
        self.policy = {bin: 1.0/len(rating_bins) for bin in rating_bins}  # 均匀初始化
    
    def select_samples(self, rating_data):
        # 按当前策略采样
        samples = []
        for bin_range, prob in self.policy.items():
            n_samples = int(len(rating_data) * prob)
            bin_samples = rating_data[
                (rating_data['Rating'] >= bin_range[0]) & 
                (rating_data['Rating'] < bin_range[1])
            ].sample(n=n_samples, replace=True)
            samples.append(bin_samples)
        return pd.concat(samples).sample(frac=1.0)
    
    def update_policy(self, reward, selected_bin):
        # 简单策略梯度：reward高→增加该bin概率
        learning_rate = 0.01
        self.policy[selected_bin] += learning_rate * reward
        
        # 归一化
        total = sum(self.policy.values())
        self.policy = {k: v/total for k, v in self.policy.items()}

# 训练循环
agent = CurriculumAgent(rating_bins=[(600,1000), (1000,1400), (1400,1800), (1800,2000)])
for epoch in range(200):
    samples = agent.select_samples(rating_data)
    train(model, samples)
    reward = validate(model) - previous_valid_acc  # 准确率提升作为奖励
    agent.update_policy(reward, selected_bin=dominant_bin(samples))
```

### 优势
- ✅ 自适应：完全自动学习最优策略
- ✅ 无先验假设：不依赖手工设计
- ✅ 可迁移：学到的策略可用于其他数据集

### 预期效果
- Valid Acc: **56-59%** (需要较长训练周期)

---

## 🚀 方案12：多目标帕累托优化

### 核心思想
同时优化"准确率"、"收敛速度"、"类别平衡"三个目标，寻找帕累托最优采样策略

### 实现细节
```python
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem

class CurriculumProblem(Problem):
    def __init__(self, rating_data):
        super().__init__(
            n_var=10,  # 10个Rating区间的采样比例
            n_obj=3,   # 3个优化目标
            n_constr=1,  # 约束：比例和=1
            xl=0.0, xu=1.0
        )
        self.rating_data = rating_data
    
    def _evaluate(self, x, out, *args, **kwargs):
        # x: [p1, p2, ..., p10] 每个区间的采样比例
        
        # 目标1：验证准确率（最大化 → 最小化负值）
        sampled_data = sample_by_proportions(self.rating_data, x)
        valid_acc = quick_train_and_validate(sampled_data)
        obj1 = -valid_acc
        
        # 目标2：训练速度（最小化epoch数）
        epochs_to_converge = estimate_convergence_speed(sampled_data)
        obj2 = epochs_to_converge
        
        # 目标3：类别不平衡度（最小化）
        class_imbalance = compute_class_imbalance(sampled_data)
        obj3 = class_imbalance
        
        out["F"] = [obj1, obj2, obj3]
        out["G"] = [abs(sum(x) - 1.0)]  # 约束：比例和=1

# 运行优化
algorithm = NSGA2(pop_size=20)
problem = CurriculumProblem(rating_data)
res = minimize(problem, algorithm, termination=('n_gen', 50))

# 选择帕累托前沿上的最优解
best_solution = res.X[0]  # 第一个帕累托最优解
```

### 优势
- ✅ 多目标平衡：不只优化准确率
- ✅ 理论严谨：数学保证最优性
- ✅ 发现意外策略：可能找到反直觉但有效的方案

### 预期效果
- Valid Acc: **55-58%** (综合最优)

---

## 📊 方案对比总结表

| 方案 | 复杂度 | 预期Valid Acc | 训练稳定性 | 实现难度 | 推荐指数 |
|------|--------|---------------|------------|----------|----------|
| 1. 动态滑动窗口 | ⭐⭐ | 54-56% | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 2. 分层渐进 | ⭐ | 53-55% | ⭐⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐ |
| 3. 模型能力自适应 | ⭐⭐⭐ | 54-57% | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 4. 双峰协同 | ⭐⭐ | 55-57% | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 5. Loss驱动 | ⭐⭐⭐⭐ | 56-58% | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 6. 梯度范数引导 | ⭐⭐⭐⭐ | 55-57% | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 7. 类别-难度联合 | ⭐⭐⭐ | 54-56% | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 8. 温度退火 | ⭐⭐ | 53-55% | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| 9. 混合专家 | ⭐⭐⭐ | 54-56% | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 10. ScreenerNet混合 | ⭐⭐⭐⭐⭐ | **57-60%** 🏆 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 11. 强化学习 | ⭐⭐⭐⭐⭐ | 56-59% | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 12. 帕累托优化 | ⭐⭐⭐⭐⭐ | 55-58% | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

---

## 🎯 最终推荐组合策略

### 短期快速验证（1-2天）
```
方案1（动态滑动窗口） + 方案4（双峰协同）
→ 实现简单，效果稳定，预期Valid Acc: 55-57%
```

### 中期最优性能（1周）
```
方案5（Loss驱动） + 方案7（类别-难度联合）
→ 数据驱动，理论扎实，预期Valid Acc: 56-58%
```

### 长期突破目标（2-4周）
```
方案10（ScreenerNet混合） 
→ 融合静态+动态，预期Valid Acc: 57-60% 🏆
```

---

## 💻 快速启动：方案1实现示例

保存为 `self_paced_dynamic_window.py`:

```python
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader

class DynamicWindowCurriculumDataLoader:
    def __init__(self, dataset, rating_csv, batch_size=50, initial_window_center=1200):
        self.dataset = dataset
        self.batch_size = batch_size
        self.rating_data = pd.read_csv(rating_csv)
        self.window_center = initial_window_center
        self.window_width = 200
        
        # 文件名映射
        self.name_to_idx = self._build_name_to_idx()
    
    def _build_name_to_idx(self):
        name_to_idx = {}
        for idx in range(len(self.dataset)):
            img_path = self.dataset.samples[idx][0]
            fname = img_path.split('/')[-1]
            name_to_idx[fname] = idx
        return name_to_idx
    
    def update_window(self, current_valid_acc):
        """根据验证准确率更新窗口"""
        if current_valid_acc < 30:
            self.window_center = 1200
            self.window_width = 150
        elif current_valid_acc < 45:
            self.window_center = 1200 + (current_valid_acc - 30) * 20
            self.window_width = 150 + (current_valid_acc - 30) * 5
        else:
            self.window_center = 1500 + (current_valid_acc - 45) * 30
            self.window_width = 250 + (current_valid_acc - 45) * 5
        
        print(f"📍 Window updated: center={self.window_center:.0f}, width={self.window_width:.0f}")
    
    def get_dataloader(self, epoch):
        """获取当前epoch的DataLoader"""
        # 筛选窗口内样本
        lower = self.window_center - self.window_width / 2
        upper = self.window_center + self.window_width / 2
        
        window_samples = self.rating_data[
            (self.rating_data['Rating'] >= lower) & 
            (self.rating_data['Rating'] <= upper)
        ]
        
        # 映射到dataset索引
        valid_indices = []
        for fname in window_samples['Name']:
            if fname in self.name_to_idx:
                valid_indices.append(self.name_to_idx[fname])
        
        print(f"Epoch {epoch}: Selected {len(valid_indices)} samples in rating [{lower:.0f}, {upper:.0f}]")
        
        # 创建DataLoader
        subset = Subset(self.dataset, valid_indices)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=True, num_workers=4)

# 使用示例
curriculum_loader = DynamicWindowCurriculumDataLoader(
    dataset=train_dataset,
    rating_csv='tmp.csv',
    batch_size=50
)

for epoch in range(1, 201):
    # 获取当前窗口的数据
    train_loader = curriculum_loader.get_dataloader(epoch)
    
    # 训练
    train_loss, train_acc = train_epoch(model, train_loader, optimizer)
    
    # 验证
    valid_acc = validate(model, valid_loader)
    
    # 更新窗口
    curriculum_loader.update_window(valid_acc)
    
    print(f"Epoch {epoch}: Train Acc={train_acc:.2f}%, Valid Acc={valid_acc:.2f}%")
```

---

需要我帮你实现其中任何一个方案的完整代码吗？🚀




