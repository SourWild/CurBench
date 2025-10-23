"""
CBS + AGI-ELO Hybrid Curriculum Learning

结合两种课程学习策略：
1. CBS (Curriculum by Smoothing): 从模糊到清晰的模型课程
2. AGI-ELO: 从简单到困难的数据课程

双重课程策略：
- 数据维度：使用AGI-ELO评分选择简单到困难的样本
- 模型维度：使用CBS从模糊特征到清晰特征学习

理论优势：
- 早期：简单样本 + 模糊特征 → 学习基础模式
- 中期：中等难度 + 逐渐清晰 → 细化特征理解
- 后期：所有样本 + 清晰特征 → 完整学习

优化策略：
1. 更快达到全量数据 (E_sched=0.25)
2. 更高的初始覆盖率 (p0=0.7)
3. CBS的平滑衰减与数据课程同步
4. 类内课程 + 类别交错采样
5. Label Smoothing + Early Stopping
"""

import argparse
import os
import pandas as pd
import numpy as np
import random
from collections import defaultdict
from torch.utils.data import DataLoader, Subset
import torch
import torch.nn as nn

from curbench.datasets.vision import tinyimagenet
if not hasattr(tinyimagenet.TinyImageNet, "__len__"):
    def __len__(self):
        return len(self.samples) if hasattr(self, "samples") else len(self.data)
    tinyimagenet.TinyImageNet.__len__ = __len__

from curbench.algorithms import BaseTrainer
from curbench.algorithms.cbs import CBS
from curbench.algorithms.utils import KernelConv2d

# -------------------------
# 命令行参数
# -------------------------
parser = argparse.ArgumentParser(description='CBS + AGI-ELO Hybrid Curriculum')
parser.add_argument('--data', type=str, default='tinyimagenet')
parser.add_argument('--data_root', type=str, default=None)
parser.add_argument('--net', type=str, default='resnet18')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--batch_size', type=int, default=50)
parser.add_argument('--rating_csv', type=str, default='tmp.csv')

# AGI-ELO 数据课程参数
parser.add_argument('--p0', type=float, default=0.7, 
                    help='Initial data coverage ratio')
parser.add_argument('--E_sched', type=float, default=0.25,
                    help='Epoch ratio to reach full data (0.25 = reach 100% at epoch 50/200)')
parser.add_argument('--block_size', type=int, default=2000,
                    help='Block size for shuffling')
parser.add_argument('--use_per_class_curriculum', action='store_true', default=True)
parser.add_argument('--interleave_classes', action='store_true', default=True)

# CBS 模型课程参数
parser.add_argument('--kernel_size', type=int, default=3,
                    help='Gaussian kernel size for CBS')
parser.add_argument('--start_std', type=float, default=1.2,
                    help='Initial smoothing std (higher = more blur)')
parser.add_argument('--grow_factor', type=float, default=0.88,
                    help='CBS std decay factor per interval')
parser.add_argument('--grow_interval', type=int, default=3,
                    help='Epochs between CBS updates')

# 同步策略
parser.add_argument('--sync_curriculum', action='store_true', default=True,
                    help='Synchronize CBS smoothing with data difficulty')

# 防过拟合
parser.add_argument('--label_smoothing', type=float, default=0.1)
parser.add_argument('--early_stop_patience', type=int, default=25)
parser.add_argument('--weight_decay', type=float, default=5e-4)

args = parser.parse_args()

# -------------------------
# 自动检测数据路径
# -------------------------
if args.data_root is None:
    possible_paths = [
        'data/tiny-imagenet-200',
        '/home/student/CurBench/data/tiny-imagenet-200',
    ]
    for path in possible_paths:
        if os.path.exists(path) and os.path.exists(os.path.join(path, 'train')):
            args.data_root = path
            break
    if args.data_root is None:
        args.data_root = 'data/tiny-imagenet-200'

# -------------------------
# 打印配置
# -------------------------
print("\n" + "="*80)
print("🚀 CBS + AGI-ELO Hybrid Curriculum Learning")
print("="*80)
print(f"Dataset: {args.data} @ {args.data_root}")
print(f"Network: {args.net}")
print(f"Epochs: {args.epochs}, Batch: {args.batch_size}")
print(f"\n📊 AGI-ELO Data Curriculum:")
print(f"  - Initial coverage (p0): {args.p0}")
print(f"  - Full data at: epoch {int(args.E_sched * args.epochs)}")
print(f"  - Block size: {args.block_size}")
print(f"  - Per-class curriculum: {args.use_per_class_curriculum}")
print(f"  - Class interleaving: {args.interleave_classes}")
print(f"\n🔧 CBS Model Curriculum:")
print(f"  - Initial smoothing (std): {args.start_std}")
print(f"  - Decay factor: {args.grow_factor}")
print(f"  - Update interval: {args.grow_interval} epochs")
print(f"  - Kernel size: {args.kernel_size}")
print(f"  - Sync with data: {args.sync_curriculum}")
print(f"\n🛡️ Regularization:")
print(f"  - Label smoothing: {args.label_smoothing}")
print(f"  - Weight decay: {args.weight_decay}")
print(f"  - Early stop patience: {args.early_stop_patience}")
print("="*80 + "\n")

# -------------------------
# 初始化 BaseTrainer
# -------------------------
print("🔧 Initializing BaseTrainer...")
trainer = BaseTrainer(
    data_name=args.data,
    net_name=args.net,
    gpu_index=args.gpu,
    num_epochs=args.epochs,
    random_seed=args.seed,
    data_root=args.data_root
)

model_trainer = trainer.trainer
device = model_trainer.device

# -------------------------
# 应用 CBS 模型修改
# -------------------------
print("\n🧠 Applying CBS to model...")
cbs = CBS(args.kernel_size, args.start_std, args.grow_factor, args.grow_interval)
cbs.model_prepare(
    model_trainer.net, 
    device, 
    args.epochs,
    model_trainer.criterion,
    model_trainer.optimizer,
    model_trainer.lr_scheduler
)
model_trainer.net = cbs.net
print(f"✓ Replaced {sum(1 for m in model_trainer.net.modules() if isinstance(m, KernelConv2d))} Conv2d layers with KernelConv2d")

# -------------------------
# 应用 Label Smoothing 和 Weight Decay
# -------------------------
if args.label_smoothing > 0:
    model_trainer.criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    print(f"✓ Applied Label Smoothing (α={args.label_smoothing})")

if args.weight_decay > 0:
    model_trainer.optimizer = torch.optim.SGD(
        model_trainer.net.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=args.weight_decay
    )
    print(f"✓ Applied Weight Decay ({args.weight_decay})")

# -------------------------
# 读取 AGI-ELO 评分
# -------------------------
print("\n📊 Loading AGI-ELO ratings...")
rating_df = pd.read_csv(args.rating_csv)
print(f"✓ Loaded {len(rating_df)} ratings")
print(f"  Rating range: [{rating_df['Rating'].min():.1f}, {rating_df['Rating'].max():.1f}]")

name_to_rating = dict(zip(rating_df['Name'], rating_df['Rating']))

# -------------------------
# 构建文件名映射
# -------------------------
print("\n🗂️ Building filename to index mapping...")
base_train_subset = trainer.trainer.dataset[0]
underlying = getattr(base_train_subset, 'dataset', None)
subset_indices = getattr(base_train_subset, 'indices', None)

name_to_subset_idx = {}
name_to_label = {}

# Reconstruct from dataset structure
if hasattr(underlying, 'root') and hasattr(underlying, 'train'):
    tiny_root = args.data_root
    wnids_file = os.path.join(tiny_root, 'wnids.txt')
    data_dir = os.path.join(tiny_root, 'train')
    
    with open(wnids_file, 'r') as f:
        wnids = [line.strip() for line in f if line.strip()]
    
    wnid_to_idx = {wnid: idx for idx, wnid in enumerate(wnids)}
    
    rebuilt_image_paths = []
    rebuilt_labels = []
    for wnid in wnids:
        cls_dir = os.path.join(data_dir, wnid, 'images')
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.endswith('.JPEG'):
                rebuilt_image_paths.append(os.path.join(cls_dir, fname))
                rebuilt_labels.append(wnid_to_idx[wnid])
    
    for subset_pos, orig_idx in enumerate(subset_indices):
        if 0 <= orig_idx < len(rebuilt_image_paths):
            fname = os.path.basename(rebuilt_image_paths[orig_idx])
            name_to_subset_idx[fname] = subset_pos
            name_to_label[fname] = rebuilt_labels[orig_idx]

print(f"✓ Mapped {len(name_to_subset_idx)} images")

# -------------------------
# 按 AGI-ELO 构建数据课程
# -------------------------
print("\n📚 Building AGI-ELO curriculum...")

if args.use_per_class_curriculum and args.interleave_classes:
    class_to_samples = defaultdict(list)
    
    for fname, subset_idx in name_to_subset_idx.items():
        if fname not in name_to_rating:
            continue
        label = name_to_label[fname]
        rating = name_to_rating[fname]
        class_to_samples[label].append((subset_idx, rating, fname))
    
    print(f"✓ Found {len(class_to_samples)} classes")
    
    for label in class_to_samples:
        class_to_samples[label].sort(key=lambda x: x[1])
    
    interleaved_indices = []
    class_labels = sorted(class_to_samples.keys())
    max_samples = max(len(class_to_samples[label]) for label in class_labels)
    
    for i in range(max_samples):
        for label in class_labels:
            samples = class_to_samples[label]
            if i < len(samples):
                subset_idx, rating, fname = samples[i]
                interleaved_indices.append(subset_idx)
    
    sorted_subset_indices = interleaved_indices
    print(f"✓ Interleaved {len(sorted_subset_indices)} samples")
else:
    sorted_items = [(name_to_subset_idx[fname], name_to_rating[fname]) 
                    for fname in name_to_rating.keys() if fname in name_to_subset_idx]
    sorted_items.sort(key=lambda x: x[1])
    sorted_subset_indices = [idx for idx, _ in sorted_items]
    print(f"✓ Sorted {len(sorted_subset_indices)} samples")

# -------------------------
# 块内shuffle
# -------------------------
def block_shuffle_indices(indices, block_size, seed=42):
    random.seed(seed)
    shuffled_indices = []
    for i in range(0, len(indices), block_size):
        block = list(indices[i:i+block_size])
        random.shuffle(block)
        shuffled_indices.extend(block)
    return shuffled_indices

print(f"\n🎲 Applying block shuffling (block_size={args.block_size})...")
shuffled_indices = block_shuffle_indices(sorted_subset_indices, args.block_size, seed=args.seed + 1)

# -------------------------
# 渐进式课程DataLoader
# -------------------------
class HybridCurriculumDataLoader:
    def __init__(self, base_dataset, sorted_indices, batch_size, 
                 p0, E_sched, block_size, total_epochs, seed=42):
        self.base_dataset = base_dataset
        self.sorted_indices = sorted_indices
        self.batch_size = batch_size
        self.p0 = p0
        self.E_sched = E_sched
        self.block_size = block_size
        self.total_epochs = total_epochs
        self.seed = seed
        
        self._precompute_epoch_indices()
    
    def _precompute_epoch_indices(self):
        self.epoch_indices = []
        self.epoch_coverages = []
        schedule_epochs = int(self.E_sched * self.total_epochs)
        
        for epoch in range(self.total_epochs):
            if epoch < schedule_epochs:
                coverage = self.p0 + (1 - self.p0) * epoch / schedule_epochs
            else:
                coverage = 1.0
            coverage = min(1.0, coverage)
            
            n_samples = int(len(self.sorted_indices) * coverage)
            epoch_indices = self.sorted_indices[:n_samples]
            
            epoch_indices = block_shuffle_indices(
                epoch_indices, self.block_size, self.seed + epoch
            )
            
            self.epoch_indices.append(epoch_indices)
            self.epoch_coverages.append(coverage)
            
            if epoch % 20 == 0 or epoch < 5:
                print(f"  Epoch {epoch}: coverage={coverage:.3f}, samples={len(epoch_indices)}")
    
    def get_dataloader(self, epoch):
        if epoch >= len(self.epoch_indices):
            epoch = len(self.epoch_indices) - 1
        
        epoch_indices = self.epoch_indices[epoch]
        epoch_dataset = Subset(self.base_dataset, epoch_indices)
        
        return DataLoader(
            epoch_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
    
    def get_coverage(self, epoch):
        if epoch >= len(self.epoch_coverages):
            return 1.0
        return self.epoch_coverages[epoch]

progressive_loader = HybridCurriculumDataLoader(
    base_dataset=base_train_subset,
    sorted_indices=shuffled_indices,
    batch_size=args.batch_size,
    p0=args.p0,
    E_sched=args.E_sched,
    block_size=args.block_size,
    total_epochs=args.epochs,
    seed=args.seed
)

# -------------------------
# 同步的 CBS 课程调度器
# -------------------------
class SyncedCBSScheduler:
    def __init__(self, cbs_module, start_std, grow_factor, grow_interval, 
                 total_epochs, sync_with_data=True, data_loader=None):
        self.cbs = cbs_module
        self.start_std = start_std
        self.grow_factor = grow_factor
        self.grow_interval = grow_interval
        self.total_epochs = total_epochs
        self.sync_with_data = sync_with_data
        self.data_loader = data_loader
        self.current_std = start_std
    
    def update(self, epoch):
        if self.sync_with_data and self.data_loader is not None:
            # 同步策略：std 与数据难度相关
            # 数据覆盖率越高，std越小（越清晰）
            coverage = self.data_loader.get_coverage(epoch)
            # std从start_std线性下降到start_std * 0.1
            self.current_std = self.start_std * (1.0 - 0.9 * coverage)
        else:
            # 原始CBS策略：每隔grow_interval更新
            if epoch > 0 and epoch % self.grow_interval == 0:
                self.current_std *= self.grow_factor
        
        # 应用到所有KernelConv2d
        for module in self.cbs.net.modules():
            if isinstance(module, KernelConv2d):
                module.model_curriculum(self.current_std)
        
        return self.current_std

cbs_scheduler = SyncedCBSScheduler(
    cbs, args.start_std, args.grow_factor, args.grow_interval,
    args.epochs, args.sync_curriculum, progressive_loader
)

# -------------------------
# 训练循环
# -------------------------
print("\n" + "="*80)
print("🎯 Starting Hybrid Curriculum Training")
print("="*80 + "\n")

best_valid_acc = 0.0
patience_counter = 0
best_model_state = None

for epoch in range(args.epochs):
    print(f"\n{'='*80}")
    print(f"Epoch {epoch+1}/{args.epochs}")
    print(f"{'='*80}")
    
    # 更新 CBS 平滑度
    current_std = cbs_scheduler.update(epoch)
    data_coverage = progressive_loader.get_coverage(epoch)
    
    print(f"📊 Curriculum Status:")
    print(f"  - Data coverage: {data_coverage:.1%}")
    print(f"  - CBS smoothing std: {current_std:.4f}")
    print(f"  - Samples this epoch: {len(progressive_loader.epoch_indices[epoch])}")
    
    # 获取当前epoch的DataLoader
    current_train_loader = progressive_loader.get_dataloader(epoch)
    
    # 训练
    model_trainer.net.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for batch_idx, (data, target) in enumerate(current_train_loader):
        data, target = data.to(device), target.to(device)
        
        model_trainer.optimizer.zero_grad()
        output = model_trainer.net(data)
        loss = model_trainer.criterion(output, target)
        
        loss.backward()
        model_trainer.optimizer.step()
        
        train_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        train_correct += pred.eq(target.view_as(pred)).sum().item()
        train_total += target.size(0)
        
        if batch_idx % 200 == 0:
            print(f'  Batch {batch_idx}/{len(current_train_loader)}, Loss: {loss.item():.4f}')
    
    train_acc = 100. * train_correct / train_total
    avg_loss = train_loss / len(current_train_loader)
    
    print(f'\n📈 Train Loss: {avg_loss:.4f}, Train Acc: {train_acc:.2f}%')
    
    # 验证
    if hasattr(model_trainer, 'valid_loader') and model_trainer.valid_loader is not None:
        model_trainer.net.eval()
        valid_correct = 0
        valid_total = 0
        
        with torch.no_grad():
            for data, target in model_trainer.valid_loader:
                data, target = data.to(device), target.to(device)
                output = model_trainer.net(data)
                pred = output.argmax(dim=1, keepdim=True)
                valid_correct += pred.eq(target.view_as(pred)).sum().item()
                valid_total += target.size(0)
        
        valid_acc = 100. * valid_correct / valid_total
        print(f'📊 Valid Acc: {valid_acc:.2f}% (Best: {best_valid_acc:.2f}%)')
        
        # Early Stopping
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            patience_counter = 0
            best_model_state = model_trainer.net.state_dict().copy()
            print(f'✨ New best validation accuracy!')
        else:
            patience_counter += 1
            print(f'⏳ Patience: {patience_counter}/{args.early_stop_patience}')
            
            if patience_counter >= args.early_stop_patience:
                print(f'\n🛑 Early stopping at epoch {epoch+1}')
                model_trainer.net.load_state_dict(best_model_state)
                break
    
    # 学习率调度
    if hasattr(model_trainer, 'lr_scheduler') and model_trainer.lr_scheduler is not None:
        model_trainer.lr_scheduler.step()

# -------------------------
# 最终评估
# -------------------------
print("\n" + "="*80)
print("📊 Final Evaluation")
print("="*80 + "\n")

trainer.evaluate()

print("\n✅ Training completed!")
print(f"\n📈 Best Validation Accuracy: {best_valid_acc:.2f}%")
print(f"\n🎯 Hybrid Curriculum Strategy:")
print(f"  ✓ AGI-ELO Data Curriculum (p0={args.p0}, E_sched={args.E_sched})")
print(f"  ✓ CBS Model Curriculum (std: {args.start_std} → {current_std:.4f})")
print(f"  ✓ Synchronized dual curriculum: {args.sync_curriculum}")
print(f"  ✓ Anti-overfitting techniques applied")

