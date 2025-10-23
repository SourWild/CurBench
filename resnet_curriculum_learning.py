#!/usr/bin/env python3
"""
基于ResNet的动态窗口 + Soft Self-Paced Curriculum Learning 训练流程
结合 AGI-Elo 驱动的滑动窗口与动态采样温度机制
使用ResNet作为backbone，支持多种ResNet架构
"""

import os
import csv
import json
import math
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm


class BasicBlock(nn.Module):
    """ResNet BasicBlock"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class Bottleneck(nn.Module):
    """ResNet Bottleneck"""
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class ResNet(nn.Module):
    """ResNet主网络"""
    def __init__(self, block, num_blocks, num_classes, image_size, **kwargs):
        super(ResNet, self).__init__()
        self.in_planes = 64

        if image_size == 224:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False,
                                   stride=2 if image_size == 64 else 1)
            self.maxpool = nn.Identity()
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.maxpool(torch.relu(self.bn1(self.conv1(x))))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = torch.nn.functional.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def ResNet18(num_classes, image_size, **kwargs):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, image_size, **kwargs)


def ResNet34(num_classes, image_size, **kwargs):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes, image_size, **kwargs)


def ResNet50(num_classes, image_size, **kwargs):
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes, image_size, **kwargs)


def ResNet101(num_classes, image_size, **kwargs):
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes, image_size, **kwargs)


def ResNet152(num_classes, image_size, **kwargs):
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes, image_size, **kwargs)


class ImagePoolDataset(Dataset):
    """支持动态采样的图像池数据集"""
    
    def __init__(self, 
                 data_root: str,
                 ratings_df: pd.DataFrame,
                 transform=None,
                 subset_indices: Optional[List[int]] = None):
        """
        Args:
            data_root: 数据根目录
            ratings_df: 包含name, label, rating的DataFrame
            transform: 图像变换
            subset_indices: 子集索引，如果为None则使用全部数据
        """
        self.data_root = Path(data_root)
        self.ratings_df = ratings_df.reset_index(drop=True)
        self.transform = transform or self._default_transform()
        
        # 如果指定了子集，则只使用子集索引
        if subset_indices is not None:
            self.ratings_df = self.ratings_df.iloc[subset_indices].reset_index(drop=True)
        
        # 构建文件路径映射
        self._build_file_mapping()
    
    def _default_transform(self):
        """默认图像变换"""
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _build_file_mapping(self):
        """构建文件名到文件路径的映射"""
        self.file_mapping = {}
        
        # 遍历所有类别目录
        for class_dir in self.data_root.iterdir():
            if class_dir.is_dir():
                class_name = class_dir.name
                images_dir = class_dir / 'images'
                if images_dir.exists():
                    for img_file in images_dir.glob('*.JPEG'):
                        self.file_mapping[img_file.name] = img_file
                
                # 也检查类别目录下的直接文件
                for img_file in class_dir.glob('*.JPEG'):
                    self.file_mapping[img_file.name] = img_file
    
    def __len__(self):
        return len(self.ratings_df)
    
    def __getitem__(self, idx):
        """返回 (image, label, idx, rating)"""
        row = self.ratings_df.iloc[idx]
        name = row['Name']
        label = row['Label']
        rating = row['Rating']
        
        # 查找图像文件
        if name in self.file_mapping:
            img_path = self.file_mapping[name]
        else:
            # 如果找不到，尝试在验证集中查找
            val_img_path = self.data_root.parent / 'val' / 'images' / name
            if val_img_path.exists():
                img_path = val_img_path
            else:
                raise FileNotFoundError(f"Image not found: {name}")
        
        # 加载图像
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # 返回一个空白图像作为fallback
            image = Image.new('RGB', (64, 64), (0, 0, 0))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label, idx, rating


class ResNetCurriculumLearningTrainer:
    """基于ResNet的课程学习训练器"""
    
    def __init__(self, 
                 data_root: str,
                 val_root: str,
                 ratings_csv: str,
                 model_save_dir: str = './checkpoints',
                 log_dir: str = './logs',
                 resnet_arch: str = 'ResNet18',
                 **kwargs):
        """
        Args:
            data_root: 训练数据根目录
            val_root: 验证数据根目录
            ratings_csv: 评分CSV文件路径
            model_save_dir: 模型保存目录
            log_dir: 日志保存目录
            resnet_arch: ResNet架构选择 ('ResNet18', 'ResNet34', 'ResNet50', 'ResNet101', 'ResNet152')
        """
        self.data_root = data_root
        self.val_root = val_root
        self.model_save_dir = Path(model_save_dir)
        self.log_dir = Path(log_dir)
        self.resnet_arch = resnet_arch
        
        # 创建目录
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练参数
        self.config = {
            'initial_window_center_pct': kwargs.get('initial_window_center_pct', 5.0),
            'window_half_pct': kwargs.get('window_half_pct', 10.0),
            'num_epochs': kwargs.get('num_epochs', 80),
            'epochs_per_window': kwargs.get('epochs_per_window', 1),
            'batch_size': kwargs.get('batch_size', 64),
            'sigma0': kwargs.get('sigma0', 30.0),
            'sigma_final': kwargs.get('sigma_final', 1000.0),
            'replay_ratio': kwargs.get('replay_ratio', 0.15),
            'learning_rate': kwargs.get('learning_rate', 0.001),
            'weight_decay': kwargs.get('weight_decay', 1e-4),
            'image_size': kwargs.get('image_size', 64),
            'num_classes': kwargs.get('num_classes', 200),
        }
        
        # 加载和预处理数据
        self._load_ratings_data(ratings_csv)
        self._prepare_datasets()
        
        # 初始化模型和优化器
        self.model, self.optimizer, self.loss_fn = self.build_model()
        
        # 训练状态
        self.current_epoch = 0
        self.current_window_center = self.config['initial_window_center_pct']
        self.current_sigma = self.config['sigma0']
        self.replay_buffer = []
        self.training_history = []
        
        # 验证集评分缓存
        self.val_ratings_cache = {}
    
    def _load_ratings_data(self, ratings_csv: str):
        """加载评分数据并计算累积百分比"""
        print("Loading ratings data...")
        self.ratings_df = pd.read_csv(ratings_csv)
        
        # 按rating升序排序
        self.ratings_df = self.ratings_df.sort_values('Rating').reset_index(drop=True)
        
        # 计算累积百分比
        total_samples = len(self.ratings_df)
        self.ratings_df['cum_pct'] = np.arange(1, total_samples + 1) / total_samples * 100
        
        print(f"Loaded {total_samples} samples with ratings from {self.ratings_df['Rating'].min():.2f} to {self.ratings_df['Rating'].max():.2f}")
    
    def _prepare_datasets(self):
        """准备训练和验证数据集"""
        print("Preparing datasets...")
        
        # 训练集变换
        train_transform = transforms.Compose([
            transforms.Resize((self.config['image_size'], self.config['image_size'])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # 验证集变换
        val_transform = transforms.Compose([
            transforms.Resize((self.config['image_size'], self.config['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # 创建数据集
        self.train_dataset = ImagePoolDataset(
            self.data_root, self.ratings_df, train_transform
        )
        
        self.val_dataset = ImagePoolDataset(
            self.val_root, self.ratings_df, val_transform
        )
        
        print(f"Train dataset: {len(self.train_dataset)} samples")
        print(f"Val dataset: {len(self.val_dataset)} samples")
    
    def build_model(self):
        """构建ResNet模型、优化器和损失函数"""
        # 选择ResNet架构
        resnet_factory = {
            'ResNet18': ResNet18,
            'ResNet34': ResNet34,
            'ResNet50': ResNet50,
            'ResNet101': ResNet101,
            'ResNet152': ResNet152,
        }
        
        if self.resnet_arch not in resnet_factory:
            raise ValueError(f"Unsupported ResNet architecture: {self.resnet_arch}")
        
        model = resnet_factory[self.resnet_arch](
            num_classes=self.config['num_classes'],
            image_size=self.config['image_size']
        )
        
        # 移动到GPU（如果可用）
        if torch.cuda.is_available():
            model = model.cuda()
            print(f"Model moved to GPU: {torch.cuda.get_device_name()}")
        
        # 优化器
        optimizer = optim.Adam(
            model.parameters(), 
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=self.config['num_epochs'],
            eta_min=1e-6
        )
        
        loss_fn = nn.CrossEntropyLoss()
        
        print(f"Built {self.resnet_arch} model with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        return model, optimizer, loss_fn
    
    def get_window_samples(self, center_pct: float, half_pct: float) -> List[int]:
        """获取窗口内的样本索引"""
        start_pct = max(0, center_pct - half_pct)
        end_pct = min(100, center_pct + half_pct)
        
        mask = (self.ratings_df['cum_pct'] >= start_pct) & (self.ratings_df['cum_pct'] < end_pct)
        window_indices = self.ratings_df[mask].index.tolist()
        
        return window_indices
    
    def compute_sampling_weights(self, 
                                sample_indices: List[int], 
                                mu: float, 
                                sigma: float) -> np.ndarray:
        """计算soft sampling权重"""
        weights = []
        for idx in sample_indices:
            rating = self.ratings_df.iloc[idx]['Rating']
            weight = np.exp(-(rating - mu)**2 / (2 * sigma**2))
            weights.append(weight)
        
        # 归一化权重
        weights = np.array(weights)
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights = np.ones_like(weights) / len(weights)
        
        return weights
    
    def create_weighted_sampler(self, 
                               sample_indices: List[int], 
                               mu: float, 
                               sigma: float,
                               replay_indices: List[int] = None) -> WeightedRandomSampler:
        """创建加权随机采样器"""
        # 计算主窗口样本权重
        main_weights = self.compute_sampling_weights(sample_indices, mu, sigma)
        
        # 如果有replay buffer，添加replay样本
        if replay_indices and len(replay_indices) > 0:
            replay_weights = self.compute_sampling_weights(replay_indices, mu, sigma)
            
            # 合并权重
            all_indices = sample_indices + replay_indices
            all_weights = np.concatenate([main_weights, replay_weights])
            
            # 应用replay ratio
            main_ratio = 1 - self.config['replay_ratio']
            replay_ratio = self.config['replay_ratio']
            
            all_weights[:len(sample_indices)] *= main_ratio
            all_weights[len(sample_indices):] *= replay_ratio
            
            # 重新归一化
            all_weights = all_weights / all_weights.sum()
        else:
            all_indices = sample_indices
            all_weights = main_weights
        
        return WeightedRandomSampler(
            weights=all_weights,
            num_samples=len(all_weights),
            replacement=True
        )
    
    def train_step_on_batch(self, batch):
        """单步训练函数"""
        images, labels, _, _ = batch
        images = images.cuda() if torch.cuda.is_available() else images
        labels = labels.cuda() if torch.cuda.is_available() else labels
        
        self.optimizer.zero_grad()
        outputs = self.model(images)
        loss = self.loss_fn(outputs, labels)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate_val_return_per_image_elos(self) -> Dict[int, float]:
        """在验证集上评估并返回每张图片的评分"""
        self.model.eval()
        val_ratings = {}
        
        # 创建验证集数据加载器
        val_loader = DataLoader(
            self.val_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False
        )
        
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels, indices, ratings) in enumerate(val_loader):
                images = images.cuda() if torch.cuda.is_available() else images
                labels = labels.cuda() if torch.cuda.is_available() else labels
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                # 计算每个样本的评分（基于预测正确性和置信度）
                probabilities = torch.softmax(outputs, dim=1)
                max_probs = torch.max(probabilities, dim=1)[0]
                
                for i, (idx, label, pred, prob) in enumerate(zip(indices, labels, predicted, max_probs)):
                    # 处理标签类型
                    if isinstance(label, torch.Tensor):
                        label_val = label.item()
                    else:
                        label_val = label
                    
                    if isinstance(pred, torch.Tensor):
                        pred_val = pred.item()
                    else:
                        pred_val = pred
                    
                    is_correct = (pred_val == label_val)
                    confidence = prob.item()
                    
                    # 计算评分：正确性 + 置信度
                    if is_correct:
                        score = 1000 + confidence * 500  # 基础分 + 置信度奖励
                        correct_predictions += 1
                    else:
                        score = 500 - confidence * 500  # 基础分 - 置信度惩罚
                    
                    val_ratings[idx.item()] = score
                    total_predictions += 1
        
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        print(f"Validation accuracy: {accuracy:.4f}")
        
        self.model.train()
        return val_ratings
    
    def update_window_center(self, val_ratings: Dict[int, float]) -> float:
        """根据验证集评分更新窗口中心"""
        if not val_ratings:
            return self.current_window_center
        
        # 计算平均验证集评分
        mean_val_rating = np.mean(list(val_ratings.values()))
        
        # 将评分映射回累积百分比
        # 假设评分越高，对应的累积百分比越高
        rating_to_pct = np.interp(
            mean_val_rating,
            [self.ratings_df['Rating'].min(), self.ratings_df['Rating'].max()],
            [0, 100]
        )
        
        # 平滑更新窗口中心
        alpha = 0.3  # 平滑系数
        new_center = alpha * rating_to_pct + (1 - alpha) * self.current_window_center
        
        # 确保窗口中心在合理范围内
        new_center = max(5, min(95, new_center))
        
        return new_center
    
    def update_sigma(self, epoch: int) -> float:
        """更新采样温度参数"""
        # 线性调度
        progress = epoch / self.config['num_epochs']
        sigma = self.config['sigma0'] + progress * (self.config['sigma_final'] - self.config['sigma0'])
        return sigma
    
    def train_epoch(self, epoch: int):
        """训练一个epoch"""
        print(f"\nEpoch {epoch}/{self.config['num_epochs']}")
        print(f"Window center: {self.current_window_center:.2f}%, Sigma: {self.current_sigma:.2f}")
        
        # 获取当前窗口样本
        window_indices = self.get_window_samples(
            self.current_window_center, 
            self.config['window_half_pct']
        )
        
        if not window_indices:
            print("No samples in current window!")
            return
        
        print(f"Window contains {len(window_indices)} samples")
        
        # 计算窗口中心对应的rating
        window_center_rating = np.percentile(
            self.ratings_df.iloc[window_indices]['Rating'], 
            50
        )
        
        # 创建加权采样器
        sampler = self.create_weighted_sampler(
            window_indices,
            window_center_rating,
            self.current_sigma,
            self.replay_buffer
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['batch_size'],
            sampler=sampler,
            num_workers=4,
            pin_memory=True
        )
        
        # 训练
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            loss = self.train_step_on_batch(batch)
            total_loss += loss
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        
        # 更新replay buffer
        if len(self.replay_buffer) > 0:
            # 保留部分replay buffer
            keep_ratio = 0.8
            self.replay_buffer = self.replay_buffer[:int(len(self.replay_buffer) * keep_ratio)]
        
        # 添加当前窗口样本到replay buffer
        replay_size = int(len(window_indices) * self.config['replay_ratio'])
        if replay_size > 0:
            replay_samples = random.sample(window_indices, min(replay_size, len(window_indices)))
            self.replay_buffer.extend(replay_samples)
        
        return avg_loss
    
    def train(self):
        """主训练循环"""
        print("Starting ResNet curriculum learning training...")
        print(f"Architecture: {self.resnet_arch}")
        print(f"Initial window center: {self.current_window_center}%")
        print(f"Window half size: {self.config['window_half_pct']}%")
        print(f"Total epochs: {self.config['num_epochs']}")
        
        best_accuracy = 0
        patience = 10
        patience_counter = 0
        
        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch
            
            # 训练一个epoch
            train_loss = self.train_epoch(epoch)
            
            # 在验证集上评估
            val_ratings = self.evaluate_val_return_per_image_elos()
            
            # 更新窗口中心
            new_center = self.update_window_center(val_ratings)
            center_change = abs(new_center - self.current_window_center)
            self.current_window_center = new_center
            
            # 更新sigma
            self.current_sigma = self.update_sigma(epoch)
            
            # 计算验证集准确率
            val_accuracy = len([r for r in val_ratings.values() if r > 1000]) / len(val_ratings) if val_ratings else 0
            
            # 记录训练历史
            history_entry = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_accuracy': val_accuracy,
                'window_center': self.current_window_center,
                'sigma': self.current_sigma,
                'center_change': center_change,
                'num_window_samples': len(self.get_window_samples(self.current_window_center, self.config['window_half_pct']))
            }
            self.training_history.append(history_entry)
            
            # 保存检查点
            if epoch % 5 == 0 or val_accuracy > best_accuracy:
                self.save_checkpoint(epoch, val_accuracy)
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    patience_counter = 0
                else:
                    patience_counter += 1
            
            # 早停检查
            if self.current_window_center >= 100 and center_change < 0.1:
                print(f"Converged at epoch {epoch}")
                break
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
            
            # 输出进度
            print(f"Train Loss: {train_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            print(f"Window center: {self.current_window_center:.2f}% (change: {center_change:.2f})")
        
        # 保存最终结果
        self.save_training_history()
        print(f"Training completed! Best accuracy: {best_accuracy:.4f}")
    
    def save_checkpoint(self, epoch: int, accuracy: float):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': accuracy,
            'window_center': self.current_window_center,
            'sigma': self.current_sigma,
            'config': self.config,
            'resnet_arch': self.resnet_arch
        }
        
        checkpoint_path = self.model_save_dir / f'resnet_checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最佳模型
        if accuracy > getattr(self, 'best_accuracy', 0):
            self.best_accuracy = accuracy
            best_path = self.model_save_dir / 'resnet_best_model.pth'
            torch.save(checkpoint, best_path)
    
    def save_training_history(self):
        """保存训练历史"""
        history_df = pd.DataFrame(self.training_history)
        history_path = self.log_dir / 'resnet_training_history.csv'
        history_df.to_csv(history_path, index=False)
        print(f"Training history saved to {history_path}")
        
        # 绘制训练曲线
        self.plot_training_curves()
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.training_history:
            return
        
        history_df = pd.DataFrame(self.training_history)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 训练损失
        axes[0, 0].plot(history_df['epoch'], history_df['train_loss'])
        axes[0, 0].set_title(f'{self.resnet_arch} Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        
        # 验证准确率
        axes[0, 1].plot(history_df['epoch'], history_df['val_accuracy'])
        axes[0, 1].set_title(f'{self.resnet_arch} Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        
        # 窗口中心变化
        axes[1, 0].plot(history_df['epoch'], history_df['window_center'])
        axes[1, 0].set_title('Window Center')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Center (%)')
        
        # Sigma变化
        axes[1, 1].plot(history_df['epoch'], history_df['sigma'])
        axes[1, 1].set_title('Sampling Temperature (Sigma)')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Sigma')
        
        plt.tight_layout()
        plot_path = self.log_dir / f'{self.resnet_arch.lower()}_training_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training curves saved to {plot_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='ResNet Dynamic Window + Soft Self-Paced Curriculum Learning')
    
    # 数据路径
    parser.add_argument('--data_root', type=str, 
                       default='/home/student/CurBench/data/tiny-imagenet-200/train',
                       help='Training data root directory')
    parser.add_argument('--val_root', type=str,
                       default='/home/student/CurBench/data/tiny-imagenet-200/val', 
                       help='Validation data root directory')
    parser.add_argument('--ratings_csv', type=str,
                       default='/home/student/CurBench/tmp.csv',
                       help='Ratings CSV file path')
    
    # ResNet架构选择
    parser.add_argument('--resnet_arch', type=str, default='ResNet18',
                       choices=['ResNet18', 'ResNet34', 'ResNet50', 'ResNet101', 'ResNet152'],
                       help='ResNet architecture')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=80, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--image_size', type=int, default=64, help='Image size')
    
    # 课程学习参数
    parser.add_argument('--initial_window_center_pct', type=float, default=5.0,
                       help='Initial window center percentage')
    parser.add_argument('--window_half_pct', type=float, default=10.0,
                       help='Window half size percentage')
    parser.add_argument('--sigma0', type=float, default=30.0,
                       help='Initial sigma value')
    parser.add_argument('--sigma_final', type=float, default=1000.0,
                       help='Final sigma value')
    parser.add_argument('--replay_ratio', type=float, default=0.15,
                       help='Replay buffer ratio')
    
    # 输出路径
    parser.add_argument('--model_save_dir', type=str, default='./checkpoints',
                       help='Model save directory')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Log directory')
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = ResNetCurriculumLearningTrainer(
        data_root=args.data_root,
        val_root=args.val_root,
        ratings_csv=args.ratings_csv,
        model_save_dir=args.model_save_dir,
        log_dir=args.log_dir,
        resnet_arch=args.resnet_arch,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        initial_window_center_pct=args.initial_window_center_pct,
        window_half_pct=args.window_half_pct,
        sigma0=args.sigma0,
        sigma_final=args.sigma_final,
        replay_ratio=args.replay_ratio
    )
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()
