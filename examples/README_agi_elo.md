# 渐进式 AGI ELO 课程学习

这个脚本实现了基于 AGI ELO 评分的渐进式覆盖率 vanilla curriculum 学习。

## 核心特性

### 1. 渐进式覆盖率
- **初始覆盖率 p0**: 训练开始时只使用最简单的前 p0% 样本
- **线性增长**: 随 epoch 增加，逐步扩展到更难的样本
- **完全覆盖**: 在 E_sched × total_epochs 后使用全部样本

### 2. 分段打乱
- **块内打乱**: 将排序后的样本按块切分，块内随机打乱
- **保持趋势**: 整体仍保持易→难的课程顺序
- **避免过拟合**: 防止模型过度依赖固定的样本顺序

### 3. 与基线对齐
- **数据管道一致**: 使用与 BaseTrainer 相同的数据加载和预处理
- **标签映射一致**: 确保训练/验证/测试的标签映射完全一致
- **公平比较**: 与基线方法在相同条件下比较

## 使用方法

### 基本用法（自动检测数据路径）
```bash
python examples/base_vanilla_agi_elo.py \
    --data tinyimagenet \
    --net resnet18 \
    --gpu 0 \
    --epochs 200 \
    --rating_csv tmp.csv \
    --batch_size 50
```

### 渐进式课程参数
```bash
python examples/base_vanilla_agi_elo.py \
    --data tinyimagenet \
    --net resnet18 \
    --gpu 0 \
    --epochs 200 \
    --rating_csv tmp.csv \
    --batch_size 50 \
    --p0 0.3 \              # 初始覆盖率 30%
    --E_sched 0.5 \         # 前 50% epoch 达到 100% 覆盖率
    --block_size 5000 \     # 分段打乱的块大小
    --shuffle_within_blocks # 启用块内打乱
```

### 快速测试（2 epoch）
```bash
python examples/base_vanilla_agi_elo.py \
    --data tinyimagenet \
    --net resnet18 \
    --gpu 0 \
    --epochs 2 \
    --rating_csv tmp.csv \
    --batch_size 50 \
    --p0 0.3 \
    --E_sched 0.5 \
    --block_size 5000
```

## 参数说明

### 必需参数
- `--data`: 数据集名称 (tinyimagenet)
- `--data_root`: 数据集根路径
- `--net`: 网络架构 (resnet18, resnet50, etc.)
- `--gpu`: GPU 索引
- `--epochs`: 训练轮数
- `--rating_csv`: ELO 评分文件路径

### 渐进式课程参数
- `--p0`: 初始覆盖率 (默认: 0.3, 即 30%)
- `--E_sched`: 达到 100% 覆盖率所需的 epoch 比例 (默认: 0.5, 即前 50% epoch)
- `--block_size`: 分段打乱的块大小 (默认: 5000)
- `--shuffle_within_blocks`: 是否在块内打乱 (默认: True)

### 其他参数
- `--batch_size`: 批次大小 (默认: 50)
- `--seed`: 随机种子 (默认: 42)

## 覆盖率计算

覆盖率函数: `p(e) = min(1, p0 + (1-p0) * e / (E_sched * total_epochs))`

### 示例 (p0=0.3, E_sched=0.5, epochs=200)
- Epoch 0: coverage = 0.3 (使用前 30% 最简单样本)
- Epoch 50: coverage = 0.7 (使用前 70% 样本)
- Epoch 100: coverage = 1.0 (使用全部样本)
- Epoch 101-199: coverage = 1.0 (继续使用全部样本)

## 分段打乱机制

1. **排序**: 按 ELO 评分从低到高排序 (简单→困难)
2. **分块**: 将排序后的样本按 `block_size` 切分
3. **块内打乱**: 在每个块内随机打乱样本顺序
4. **拼接**: 按块顺序拼接，保持整体易→难趋势

## 输出示例

```
Progressive curriculum: p0=0.3, E_sched=0.5, block_size=5000
Found 90000 images from rating CSV in training subset
Total training subset size: 90000
Epoch 0: coverage=0.300, n_samples=27000
Epoch 1: coverage=1.000, n_samples=90000

=== Epoch 1/200 ===
Batch 0, Loss: 5.3939
...
Train Loss: 3.9872, Train Acc: 15.80%
Valid Acc: 6.91%
```

## 与基线比较

### 基线方法
- 随机顺序训练
- 每个 epoch 使用全部样本
- 无课程学习

### 渐进式 ELO 课程
- 按难度排序训练
- 渐进式增加样本覆盖率
- 分段打乱避免过拟合

## 推荐配置

### 保守配置 (适合快速实验)
```bash
--p0 0.3 --E_sched 0.5 --block_size 5000
```

### 激进配置 (适合长期训练)
```bash
--p0 0.5 --E_sched 0.3 --block_size 3000
```

### 稳定配置 (适合生产环境)
```bash
--p0 0.4 --E_sched 0.4 --block_size 4000
```

## 注意事项

1. **数据一致性**: 确保 `rating_csv` 中的文件名与数据集中的文件名完全匹配
2. **内存使用**: 大 `block_size` 会增加内存使用，建议根据 GPU 内存调整
3. **训练时间**: 渐进式课程可能比基线训练时间稍长，因为需要动态调整数据加载
4. **随机性**: 使用相同的 `--seed` 确保结果可复现

## 故障排除

### 常见错误
1. **FileNotFoundError**: 检查 `--data_root` 路径是否正确
2. **KeyError**: 检查 `rating_csv` 中的文件名是否与数据集匹配
3. **CUDA OOM**: 减小 `--batch_size` 或 `--block_size`

### 性能调优
1. **num_workers**: 根据 CPU 核心数调整 DataLoader 的 num_workers
2. **pin_memory**: 在 GPU 训练时启用 pin_memory=True
3. **混合精度**: 可考虑使用 torch.cuda.amp 加速训练
