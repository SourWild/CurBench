#!/usr/bin/env python3
"""调试为什么mapping失败"""

import sys
sys.path.insert(0, '/home/student/CurBench')

import torch
import pandas as pd
import os
from curbench.datasets.vision.tinyimagenet import TinyImageNet

# 1. 加载CSV
print("=" * 60)
print("1. 加载CSV文件")
print("=" * 60)
rating_data = pd.read_csv('tmp.csv')
name_to_rating = dict(zip(rating_data['Name'], rating_data['Rating']))
print(f"CSV中总共有 {len(name_to_rating)} 个评分")
print(f"前5个文件名:")
for name in list(name_to_rating.keys())[:5]:
    print(f"  '{name}'")
print()

# 2. 加载数据集
print("=" * 60)
print("2. 加载TinyImageNet数据集")
print("=" * 60)
underlying = TinyImageNet('data/tiny-imagenet-200', train=True)
print(f"数据集类型: {type(underlying)}")
print(f"数据集大小: {len(underlying)}")
print()

# 3. 检查数据集结构
print("=" * 60)
print("3. 检查数据集结构")
print("=" * 60)
print(f"underlying有'dataset'属性: {hasattr(underlying, 'dataset')}")
print(f"underlying有'samples'属性: {hasattr(underlying, 'samples')}")
print(f"underlying有'images'属性: {hasattr(underlying, 'images')}")

if hasattr(underlying, 'dataset'):
    base = underlying.dataset
    print(f"\nunderlying.dataset类型: {type(base)}")
    print(f"underlying.dataset有'dataset'属性: {hasattr(base, 'dataset')}")
    print(f"underlying.dataset有'samples'属性: {hasattr(base, 'samples')}")
    print(f"underlying.dataset有'images'属性: {hasattr(base, 'images')}")
    
    if hasattr(base, 'dataset'):
        base_base = base.dataset
        print(f"\nunderlying.dataset.dataset类型: {type(base_base)}")
        print(f"underlying.dataset.dataset有'images'属性: {hasattr(base_base, 'images')}")
        print(f"underlying.dataset.dataset有'samples'属性: {hasattr(base_base, 'samples')}")

print()

# 4. 模拟ScreenerNet的数据准备流程
print("=" * 60)
print("4. 模拟ScreenerNet的data_prepare流程")
print("=" * 60)

# 模拟CLDataset包装
class CLDataset:
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)

cl_dataset = CLDataset(underlying)
print(f"CLDataset包装后: {type(cl_dataset)}")

# 按照screener_elo_hybrid.py的逻辑解包
real_dataset = cl_dataset.dataset if hasattr(cl_dataset, 'dataset') else cl_dataset
print(f"第1层解包后: {type(real_dataset)}")

if hasattr(real_dataset, 'dataset'):
    base_dataset = real_dataset.dataset
    indices_mapping = real_dataset.indices if hasattr(real_dataset, 'indices') else range(len(base_dataset))
    print(f"第2层解包后 (base_dataset): {type(base_dataset)}")
    print(f"索引映射长度: {len(indices_mapping)}")
else:
    base_dataset = real_dataset
    indices_mapping = range(len(base_dataset))
    print(f"无需第2层解包")
    print(f"索引映射长度: {len(list(indices_mapping))}")

print()

# 5. 尝试获取文件名
print("=" * 60)
print("5. 尝试获取前5个样本的文件名")
print("=" * 60)

mapped_count = 0
for i, base_idx in enumerate(list(indices_mapping)[:5]):
    if hasattr(base_dataset, 'samples'):
        img_path = base_dataset.samples[base_idx][0]
        print(f"样本 {i}: samples[{base_idx}] = {img_path}")
    elif hasattr(base_dataset, 'images'):
        img_path = base_dataset.images[base_idx]
        print(f"样本 {i}: images[{base_idx}] = {img_path}")
    else:
        print(f"样本 {i}: 无法获取路径！")
        continue
    
    fname = os.path.basename(img_path)
    in_csv = fname in name_to_rating
    print(f"  文件名: '{fname}'")
    print(f"  在CSV中: {in_csv}")
    if in_csv:
        mapped_count += 1
        print(f"  ✅ 匹配成功！Rating: {name_to_rating[fname]:.1f}")
    else:
        print(f"  ❌ CSV中找不到此文件名")
    print()

print(f"前5个样本中成功映射: {mapped_count}/5")

