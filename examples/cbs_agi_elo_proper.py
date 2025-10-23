"""
CBS + AGI-ELO Proper Integration (正确集成版本)

这个版本正确使用CBSTrainer框架，同时集成AGI-ELO数据课程

关键改进：
1. 使用CBSTrainer而不是BaseTrainer
2. 通过自定义CBS类来实现数据课程
3. 保持CBS原有的训练流程完整性
"""

import argparse
import os
import pandas as pd
import random
from collections import defaultdict
from torch.utils.data import Subset
import torch
import torch.nn as nn

from curbench.datasets.vision import tinyimagenet
if not hasattr(tinyimagenet.TinyImageNet, "__len__"):
    def __len__(self):
        return len(self.samples) if hasattr(self, "samples") else len(self.data)
    tinyimagenet.TinyImageNet.__len__ = __len__

from curbench.algorithms.cbs import CBS
from curbench.algorithms.base import BaseCL

# -------------------------
# 扩展CBS类以支持AGI-ELO数据课程
# -------------------------
class CBS_AGIELO(CBS):
    """CBS with AGI-ELO data curriculum"""
    
    def __init__(self, kernel_size, start_std, grow_factor, grow_interval,
                 rating_csv='tmp.csv', p0=0.7, E_sched=0.25, block_size=2000,
                 use_per_class=True, interleave=True, sync_curriculum=True):
        super(CBS_AGIELO, self).__init__(kernel_size, start_std, grow_factor, grow_interval)

        self.name = 'cbs_agielo'
        
        # AGI-ELO parameters
        self.rating_csv = rating_csv
        self.p0 = p0
        self.E_sched = E_sched
        self.block_size = block_size
        self.use_per_class = use_per_class
        self.interleave = interleave
        self.sync_curriculum = sync_curriculum
        
        # 保存start_std用于同步策略（父类CBS已经保存了，但我们需要确保）
        self.start_std = start_std
        
        # 数据相关
        self.name_to_rating = {}
        self.sorted_indices = []
        self.name_to_subset_idx = {}
        self.name_to_label = {}
        self.epoch_indices = []
        self.epoch_coverages = []
        
        print(f"\n🎯 CBS_AGIELO Configuration:")
        print(f"  - CBS: kernel={kernel_size}, std={start_std}, factor={grow_factor}, interval={grow_interval}")
        print(f"  - AGI-ELO: p0={p0}, E_sched={E_sched}, block_size={block_size}")
        print(f"  - Sync curriculum: {sync_curriculum}")
    
    def data_prepare(self, loader, **kwargs):
        """准备数据并加载AGI-ELO评分"""
        super().data_prepare(loader, **kwargs)
        
        # 注意：self.epochs 在 model_prepare 时才设置，这里先不预计算
        print(f"\n📊 Loading AGI-ELO ratings from {self.rating_csv}...")
        rating_df = pd.read_csv(self.rating_csv)
        self.name_to_rating = dict(zip(rating_df['Name'], rating_df['Rating']))
        print(f"✓ Loaded {len(self.name_to_rating)} ratings")
        print(f"  Range: [{rating_df['Rating'].min():.1f}, {rating_df['Rating'].max():.1f}]")
        
        # 构建文件名到索引的映射
        self._build_filename_mapping()
        
        # 构建课程顺序
        self._build_curriculum_order()
    
    def model_prepare(self, net, device, epochs, criterion, optimizer, lr_scheduler, **kwargs):
        """CBS模型准备 + 预计算epoch索引"""
        # 调用父类CBS的model_prepare（会替换Conv2d）
        super().model_prepare(net, device, epochs, criterion, optimizer, lr_scheduler, **kwargs)
        
        # 现在self.epochs已经设置，预计算epoch索引
        self._precompute_epoch_indices()
    
    def _build_filename_mapping(self):
        """构建文件名到数据集索引的映射"""
        print("\n🗂️  Building filename mappings...")
        
        # 直接从self.dataset访问（这是CLDataset包装后的）
        base_dataset = self.dataset.dataset
        
        # 尝试直接从数据集获取文件路径
        if hasattr(base_dataset, 'samples'):
            # torchvision ImageFolder style
            print(f"Debug: Found 'samples' attribute with {len(base_dataset.samples)} items")
            for subset_idx, (img_path, label) in enumerate(base_dataset.samples):
                fname = os.path.basename(img_path)
                self.name_to_subset_idx[fname] = subset_idx
                self.name_to_label[fname] = label
        
        elif hasattr(base_dataset, 'imgs'):
            # Alternative ImageFolder style  
            print(f"Debug: Found 'imgs' attribute with {len(base_dataset.imgs)} items")
            for subset_idx, (img_path, label) in enumerate(base_dataset.imgs):
                fname = os.path.basename(img_path)
                self.name_to_subset_idx[fname] = subset_idx
                self.name_to_label[fname] = label
        
        else:
            # 从实际数据集对象重建
            print("Debug: Trying to iterate dataset directly...")
            # 获取数据集大小
            dataset_len = len(base_dataset)
            print(f"Debug: Dataset length = {dataset_len}")
            
            # 采样一些数据点来建立映射
            # 对于TinyImageNet这样的数据集，通常可以通过某种方式访问路径
            if hasattr(base_dataset, '__getitem__'):
                # 尝试获取前几个样本
                sample = base_dataset[0]
                print(f"Debug: Sample type = {type(sample)}")
                
            # Fallback: 手动从文件系统重建
            # 关键：使用find命令获取与ImageFolder相同的顺序
            print("Debug: Rebuilding from filesystem with correct order...")
            possible_roots = [
                '/home/student/CurBench/data/tiny-imagenet-200',
                'data/tiny-imagenet-200',
            ]
            
            for data_root in possible_roots:
                train_dir = os.path.join(data_root, 'train')
                if os.path.isdir(train_dir):
                    print(f"Debug: Found data at {data_root}")
                    
                    # ImageFolder按类别文件夹名排序，然后每个类别内文件名排序
                    all_samples = []
                    class_dirs = sorted([d for d in os.listdir(train_dir) 
                                       if os.path.isdir(os.path.join(train_dir, d))])
                    
                    for class_idx, class_name in enumerate(class_dirs):
                        class_path = os.path.join(train_dir, class_name, 'images')
                        if os.path.isdir(class_path):
                            img_files = sorted([f for f in os.listdir(class_path) 
                                              if f.endswith('.JPEG')])
                            for fname in img_files:
                                all_samples.append((fname, class_idx))
                    
                    print(f"Debug: Found {len(all_samples)} total samples, dataset_len={dataset_len}")
                    
                    # 映射索引
                    for subset_idx in range(min(len(all_samples), dataset_len)):
                        fname, label = all_samples[subset_idx]
                        self.name_to_subset_idx[fname] = subset_idx
                        self.name_to_label[fname] = label
                    break
        
        print(f"✓ Mapped {len(self.name_to_subset_idx)} images")
    
    def _build_curriculum_order(self):
        """构建基于AGI-ELO评分的课程顺序"""
        print("\n📚 Building curriculum order...")
        
        if self.use_per_class and self.interleave:
            # 类内课程 + 交错
            class_to_samples = defaultdict(list)
            
            for fname, subset_idx in self.name_to_subset_idx.items():
                if fname not in self.name_to_rating:
                    continue
                label = self.name_to_label[fname]
                rating = self.name_to_rating[fname]
                class_to_samples[label].append((subset_idx, rating))
            
            print(f"✓ Found {len(class_to_samples)} classes")
            
            if len(class_to_samples) == 0:
                print("⚠️  Warning: No samples matched! Falling back to simple sorting...")
                # Fallback to simple sorting
                sorted_items = [(subset_idx, self.name_to_rating[fname]) 
                               for fname, subset_idx in self.name_to_subset_idx.items()
                               if fname in self.name_to_rating]
                sorted_items.sort(key=lambda x: x[1])
                self.sorted_indices = [idx for idx, _ in sorted_items]
                print(f"✓ Sorted {len(self.sorted_indices)} samples by difficulty")
                return
            
            # 每个类内排序
            for label in class_to_samples:
                class_to_samples[label].sort(key=lambda x: x[1])
            
            # 交错采样
            interleaved = []
            class_labels = sorted(class_to_samples.keys())
            max_samples = max(len(class_to_samples[label]) for label in class_labels)
            
            for i in range(max_samples):
                for label in class_labels:
                    if i < len(class_to_samples[label]):
                        interleaved.append(class_to_samples[label][i][0])
            
            self.sorted_indices = interleaved
            print(f"✓ Interleaved {len(self.sorted_indices)} samples")
        else:
            # 简单全局排序
            sorted_items = []
            for fname in self.name_to_rating.keys():
                if fname in self.name_to_subset_idx:
                    sorted_items.append((
                        self.name_to_subset_idx[fname],
                        self.name_to_rating[fname]
                    ))
            sorted_items.sort(key=lambda x: x[1])
            self.sorted_indices = [idx for idx, _ in sorted_items]
            print(f"✓ Sorted {len(self.sorted_indices)} samples")
    
    def _block_shuffle(self, indices, seed):
        """块内shuffle"""
        random.seed(seed)
        shuffled = []
        for i in range(0, len(indices), self.block_size):
            block = list(indices[i:i+self.block_size])
            random.shuffle(block)
            shuffled.extend(block)
        return shuffled
    
    def _precompute_epoch_indices(self):
        """预计算每个epoch的数据索引"""
        print("\n🎲 Precomputing epoch curricula...")
        
        schedule_epochs = int(self.E_sched * self.epochs)
        
        for epoch in range(self.epochs):
            # 计算覆盖率
            if epoch < schedule_epochs:
                coverage = self.p0 + (1 - self.p0) * epoch / schedule_epochs
            else:
                coverage = 1.0
            coverage = min(1.0, coverage)
            
            # 选择样本
            n_samples = int(len(self.sorted_indices) * coverage)
            epoch_indices = self.sorted_indices[:n_samples]
            
            # 块内shuffle
            epoch_indices = self._block_shuffle(epoch_indices, self.epoch + epoch + 1)
            
            self.epoch_indices.append(epoch_indices)
            self.epoch_coverages.append(coverage)
            
            if epoch % 20 == 0 or epoch < 5:
                print(f"  Epoch {epoch}: coverage={coverage:.3f}, samples={len(epoch_indices)}")
    
    def data_curriculum(self, **kwargs):
        """返回当前epoch的数据加载器"""
        if self.epoch >= len(self.epoch_indices):
            epoch_idx = len(self.epoch_indices) - 1
        else:
            epoch_idx = self.epoch
        
        # 获取当前epoch的索引
        current_indices = self.epoch_indices[epoch_idx]
        
        # 创建当前epoch的Subset（使用原始数据集，不是CLDataset）
        # 然后用CLDataset重新包装以添加索引
        base_dataset = self.dataset.dataset  # 获取原始数据集
        epoch_subset = Subset(base_dataset, current_indices)
        
        # 用CLDataset包装，确保返回(data, label, index)格式
        epoch_cl_dataset = self.CLDataset(epoch_subset)
        
        # 返回DataLoader
        return self._dataloader(epoch_cl_dataset, shuffle=False)
    
    def model_curriculum(self, **kwargs):
        """CBS模型课程 + 可选的与数据同步"""
        self.epoch += 1
        
        if self.sync_curriculum:
            # 同步策略：std与数据覆盖率同步
            if self.epoch - 1 < len(self.epoch_coverages):
                coverage = self.epoch_coverages[self.epoch - 1]
                # std从start_std线性下降
                self.std = self.start_std * (1.0 - 0.9 * coverage)
            else:
                self.std = self.start_std * 0.1
        else:
            # 原始CBS策略
            if self.epoch > 1 and (self.epoch - 1) % self.grow_interval == 0:
                self.std *= self.grow_factor
        
        # 更新所有KernelConv2d
        for _, module in self.net.named_modules():
            if hasattr(module, 'model_curriculum'):
                module.model_curriculum(self.std)
        
        if self.epoch % 10 == 0 or self.epoch <= 3:
            coverage = self.epoch_coverages[min(self.epoch-1, len(self.epoch_coverages)-1)]
            print(f"\n📊 [Epoch {self.epoch}] Data coverage: {coverage:.1%}, CBS std: {self.std:.4f}")
        
        return self.net.to(self.device)


# -------------------------
# 自定义Trainer
# -------------------------
from curbench.algorithms.base import BaseTrainer

class CBS_AGIELO_Trainer(BaseTrainer):
    """CBS + AGI-ELO Trainer，直接继承BaseTrainer"""
    
    def __init__(self, data_name, net_name, gpu_index, num_epochs, random_seed,
                 kernel_size, start_std, grow_factor, grow_interval,
                 rating_csv='tmp.csv', p0=0.7, E_sched=0.25, block_size=2000,
                 use_per_class=True, interleave=True, sync_curriculum=False,
                 label_smoothing=0.1, weight_decay=5e-4):
        
        # 创建CBS_AGIELO对象
        cl = CBS_AGIELO(
            kernel_size, start_std, grow_factor, grow_interval,
            rating_csv, p0, E_sched, block_size,
            use_per_class, interleave, sync_curriculum
        )
        
        # 调用BaseTrainer的__init__（不传data_root）
        super().__init__(
            data_name, net_name, gpu_index, num_epochs, random_seed, cl
        )
        
        # 应用Label Smoothing
        if label_smoothing > 0:
            self.trainer.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            print(f"✓ Applied Label Smoothing (α={label_smoothing})")
        
        # 应用Weight Decay
        if weight_decay > 0:
            self.trainer.optimizer = torch.optim.SGD(
                self.trainer.net.parameters(),
                lr=0.01, momentum=0.9, weight_decay=weight_decay
            )
            print(f"✓ Applied Weight Decay ({weight_decay})")


# -------------------------
# 主程序
# -------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CBS + AGI-ELO Proper Integration')
    parser.add_argument('--data', type=str, default='tinyimagenet')
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--net', type=str, default='resnet18')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rating_csv', type=str, default='tmp.csv')
    
    # CBS参数
    parser.add_argument('--kernel_size', type=int, default=3)
    parser.add_argument('--start_std', type=float, default=1.2)
    parser.add_argument('--grow_factor', type=float, default=0.88)
    parser.add_argument('--grow_interval', type=int, default=3)
    
    # AGI-ELO参数
    parser.add_argument('--p0', type=float, default=0.7)
    parser.add_argument('--E_sched', type=float, default=0.25)
    parser.add_argument('--block_size', type=int, default=2000)
    parser.add_argument('--use_per_class', action='store_true', default=True)
    parser.add_argument('--interleave', action='store_true', default=True)
    parser.add_argument('--sync_curriculum', action='store_true')  # 默认False，需要明确指定
    
    # 正则化
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    
    args = parser.parse_args()
    
    # 自动检测数据路径
    if args.data_root is None:
        possible_paths = [
            'data/tiny-imagenet-200',
            '/home/student/CurBench/data/tiny-imagenet-200',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                args.data_root = path
                break
        if args.data_root is None:
            args.data_root = 'data/tiny-imagenet-200'
    
    print("\n" + "="*80)
    print("🚀 CBS + AGI-ELO Proper Integration")
    print("="*80)
    print(f"Dataset: {args.data} @ {args.data_root}")
    print(f"Network: {args.net}")
    print(f"Epochs: {args.epochs}")
    print("="*80 + "\n")
    
    # 创建Trainer
    trainer = CBS_AGIELO_Trainer(
        data_name=args.data,
        net_name=args.net,
        gpu_index=args.gpu,
        num_epochs=args.epochs,
        random_seed=args.seed,
        kernel_size=args.kernel_size,
        start_std=args.start_std,
        grow_factor=args.grow_factor,
        grow_interval=args.grow_interval,
        rating_csv=args.rating_csv,
        p0=args.p0,
        E_sched=args.E_sched,
        block_size=args.block_size,
        use_per_class=args.use_per_class,
        interleave=args.interleave,
        sync_curriculum=args.sync_curriculum,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay
    )
    
    print("\n" + "="*80)
    print("🎯 Starting Training")
    print("="*80 + "\n")
    
    # 训练
    trainer.fit()
    
    # 评估
    print("\n" + "="*80)
    print("📊 Final Evaluation")
    print("="*80 + "\n")
    
    trainer.evaluate()
    
    print("\n✅ Training completed!")

