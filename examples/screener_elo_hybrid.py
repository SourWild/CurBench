"""
ScreenerNet + AGI-ELO Hybrid Curriculum Learning

融合策略：
- ScreenerNet: 动态自适应样本权重（基于当前模型状态）
- AGI-ELO: 静态难度先验（基于多模型评分）

优势：
1. 早期：ELO指导，避免过早训练超难样本
2. 中期：混合策略，平滑过渡
3. 后期：ScreenerNet主导，充分自适应
"""

import sys
import os

# 🔥 确保使用当前目录的代码
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
import pandas as pd

# 🔥 强制删除可能存在的旧模块缓存
for mod in list(sys.modules.keys()):
    if 'curbench' in mod:
        del sys.modules[mod]

from curbench.algorithms.screener_net import ScreenerNet
from curbench.algorithms.base import BaseTrainer
import argparse


class ScreenerELOHybrid(ScreenerNet):
    """ScreenerNet + AGI-ELO 混合课程学习"""
    
    def __init__(self, M, rating_csv, alpha_schedule='linear', beta=0.5):
        """
        Args:
            M: ScreenerNet阈值参数
            rating_csv: AGI-ELO评分文件路径
            alpha_schedule: ELO权重衰减策略 ('linear', 'exp', 'cosine')
            beta: 难度调整系数
        """
        super().__init__(M)
        self.name = 'screener_elo_hybrid'
        self.rating_csv = rating_csv
        self.alpha_schedule = alpha_schedule
        self.beta = beta
        
        # 加载rating数据
        self.rating_data = None
        self.name_to_rating = {}
        self.rating_min = None
        self.rating_max = None
        
    
    def data_prepare(self, loader, **kwargs):
        super().data_prepare(loader)
        
        # 加载并归一化rating
        print(f"📊 Loading AGI-ELO ratings from {self.rating_csv}...")
        self.rating_data = pd.read_csv(self.rating_csv)
        self.name_to_rating = dict(zip(self.rating_data['Name'], self.rating_data['Rating']))
        self.rating_min = self.rating_data['Rating'].min()
        self.rating_max = self.rating_data['Rating'].max()
        
        print(f"  Rating range: [{self.rating_min:.1f}, {self.rating_max:.1f}]")
        print(f"  Loaded {len(self.name_to_rating)} sample ratings")
        
        # 构建索引到rating的映射
        self.idx_to_rating = {}
        
        # 获取真实的dataset（CLDataset → Subset → TinyImageNet）
        real_dataset = self.dataset.dataset if hasattr(self.dataset, 'dataset') else self.dataset
        
        # 如果是Subset，需要进一步解包
        if hasattr(real_dataset, 'dataset'):
            # Subset包装了TinyImageNet
            base_dataset = real_dataset.dataset
            indices_mapping = real_dataset.indices  # Subset的索引映射
        else:
            base_dataset = real_dataset
            indices_mapping = range(len(base_dataset))
        
        for idx, base_idx in enumerate(indices_mapping):
            if hasattr(base_dataset, 'samples'):
                # ImageFolder格式
                img_path = base_dataset.samples[base_idx][0]
            elif hasattr(base_dataset, 'images'):
                # TinyImageNet格式
                img_path = base_dataset.images[base_idx]
            else:
                continue
            
            fname = os.path.basename(img_path)
            if fname in self.name_to_rating:
                # 归一化到[0, 1]
                normalized_rating = (self.name_to_rating[fname] - self.rating_min) / \
                                     (self.rating_max - self.rating_min)
                self.idx_to_rating[idx] = normalized_rating
        
        print(f"  Mapped {len(self.idx_to_rating)} / {len(indices_mapping)} samples to ratings")
    
    
    def _get_elo_weights(self, indices, current_epoch):
        """
        根据AGI-ELO rating计算样本权重
        
        策略：
        - 早期：低rating（简单）样本权重高
        - 后期：所有样本权重趋于均匀
        """
        if not isinstance(indices, list):
            indices = indices.tolist()
        
        # 计算ELO权重衰减系数 alpha
        progress = current_epoch / self.epochs
        
        if self.alpha_schedule == 'linear':
            # 改进：保持20%最小影响，避免完全放弃ELO先验
            alpha = 0.2 + 0.8 * (1.0 - progress)  # 1.0 → 0.2
        elif self.alpha_schedule == 'linear_full':
            # 原始策略：完全衰减到0（用于对比实验）
            alpha = 1.0 - progress  # 1.0 → 0.0
        elif self.alpha_schedule == 'exp':
            # 指数衰减：保守策略，后期保留30%
            alpha = 0.3 + 0.7 * torch.exp(torch.tensor(-2.0 * progress)).item()  # 1.0 → 0.3
        elif self.alpha_schedule == 'cosine':
            # 余弦衰减：平滑过渡，保持20%
            alpha = 0.2 + 0.8 * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159))).item()  # 1.0 → 0.2
        else:
            alpha = 0.2 + 0.8 * (1.0 - progress)
        
        # 为每个样本计算ELO权重
        elo_weights = []
        for idx in indices:
            if idx in self.idx_to_rating:
                norm_rating = self.idx_to_rating[idx]  # [0, 1]
                # 难度越高（rating越高），权重越低
                # 使用beta调整陡峭程度
                weight = torch.exp(torch.tensor(-self.beta * norm_rating))
            else:
                weight = torch.tensor(1.0)  # 未知rating样本默认权重1
            
            elo_weights.append(weight)
        
        elo_weights = torch.stack(elo_weights).to(self.device)
        
        # 应用alpha衰减：早期ELO权重影响大，后期趋于1（无影响）
        elo_weights = alpha * elo_weights + (1 - alpha) * torch.ones_like(elo_weights)
        
        return elo_weights, alpha
    
    
    def loss_curriculum(self, outputs, labels, indices, **kwargs):
        """
        混合课程学习损失
        
        loss = screener_weight * elo_weight * base_loss
        """
        if not isinstance(indices, list):
            indices = indices.tolist()
        
        # 基础损失
        loss = self.criterion(outputs, labels)
        
        # ========== ScreenerNet动态权重 ==========
        self.snet.train()
        self.fc.train()
        data = next(iter(self._dataloader(Subset(self.dataset, indices), shuffle=False)))
        
        if isinstance(data, list):
            inputs = data[0].to(self.device)
            screener_weights = self.fc(self.snet(inputs)).squeeze()
        elif isinstance(data, dict):
            inputs = {k: v.to(self.device) for k, v in data.items() 
                      if k not in ['labels', 'indices']}
            screener_weights = self.fc(self.snet(**inputs)[0]).squeeze()
        else:
            inputs = data.to(self.device)
            screener_weights = self.fc(self.snet(inputs)).squeeze()
        
        # ScreenerNet损失
        loss_s = ((1.0 - screener_weights) ** 2.0) * loss.detach() + \
                 (screener_weights ** 2.0) * F.relu(self.M - loss.detach())
        
        self.optimizer_s.zero_grad()
        torch.mean(loss_s).backward()
        self.optimizer_s.step()
        
        # ========== AGI-ELO静态权重 ==========
        elo_weights, alpha = self._get_elo_weights(indices, kwargs.get('epoch', 1))
        
        # ========== 混合权重 ==========
        # 最终权重 = ScreenerNet权重 * ELO权重
        hybrid_weights = screener_weights.detach() * elo_weights
        
        # 归一化（保持总损失规模稳定）
        hybrid_weights = hybrid_weights / (hybrid_weights.mean() + 1e-8)
        
        # 每10个epoch打印一次权重信息
        if kwargs.get('batch_idx', 0) == 0 and kwargs.get('epoch', 1) % 10 == 0:
            print(f"\n  [Hybrid Weights] Epoch {kwargs.get('epoch', 1)}: "
                  f"alpha={alpha:.3f}, "
                  f"screener_w={screener_weights.mean():.3f}, "
                  f"elo_w={elo_weights.mean():.3f}, "
                  f"hybrid_w={hybrid_weights.mean():.3f}")
        
        return torch.mean(loss * hybrid_weights)


class ScreenerELOHybridTrainer(BaseTrainer):
    def __init__(self, data_name, net_name, gpu_index, num_epochs, random_seed, 
                 M, rating_csv, alpha_schedule='linear', beta=0.5, data_root=None):
        
        cl = ScreenerELOHybrid(
            M=M, 
            rating_csv=rating_csv, 
            alpha_schedule=alpha_schedule, 
            beta=beta
        )
        
        # 完全模仿 ScreenerNetTrainer 的实现
        super(ScreenerELOHybridTrainer, self).__init__(
            data_name, net_name, gpu_index, num_epochs, random_seed, cl, data_root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ScreenerNet + AGI-ELO Hybrid Training')
    
    # 基础参数
    parser.add_argument('--data', type=str, default='tinyimagenet')
    parser.add_argument('--net', type=str, default='resnet18')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_root', type=str, default='data/tiny-imagenet-200',
                        help='Path to dataset root directory')
    
    # ScreenerNet参数
    parser.add_argument('--M', type=float, default=1.0, 
                        help='ScreenerNet threshold parameter')
    
    # AGI-ELO参数
    parser.add_argument('--rating_csv', type=str, default='tmp.csv',
                        help='Path to AGI-ELO rating CSV file')
    parser.add_argument('--alpha_schedule', type=str, default='linear',
                        choices=['linear', 'linear_full', 'exp', 'cosine'],
                        help='ELO weight decay: linear(→0.2推荐), linear_full(→0.0), exp(→0.3), cosine(→0.2)')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='ELO difficulty adjustment coefficient')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🚀 ScreenerNet + AGI-ELO Hybrid Curriculum Learning")
    print("="*80)
    print(f"Dataset: {args.data}")
    print(f"Network: {args.net}")
    print(f"Epochs: {args.epochs}")
    print(f"ScreenerNet M: {args.M}")
    print(f"AGI-ELO Rating: {args.rating_csv}")
    print(f"Alpha Schedule: {args.alpha_schedule}")
    print(f"Beta: {args.beta}")
    print("="*80)
    
    trainer = ScreenerELOHybridTrainer(
        data_name=args.data,
        net_name=args.net,
        gpu_index=args.gpu,
        num_epochs=args.epochs,
        random_seed=args.seed,
        M=args.M,
        rating_csv=args.rating_csv,
        alpha_schedule=args.alpha_schedule,
        beta=args.beta,
        data_root=args.data_root
    )
    
    trainer.fit()
    trainer.evaluate()

