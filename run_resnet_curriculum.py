#!/usr/bin/env python3
"""
ResNet课程学习运行脚本
用于测试和演示基于ResNet的动态窗口 + Soft Self-Paced Curriculum Learning
"""

import sys
import os
sys.path.append('/home/student/CurBench')

from resnet_curriculum_learning import ResNetCurriculumLearningTrainer
import torch

def main():
    """运行ResNet课程学习训练"""
    print("Starting ResNet Dynamic Window + Soft Self-Paced Curriculum Learning")
    print("=" * 70)
    
    # 检查数据路径
    data_root = '/home/student/CurBench/data/tiny-imagenet-200/train'
    val_root = '/home/student/CurBench/data/tiny-imagenet-200/val'
    ratings_csv = '/home/student/CurBench/tmp.csv'
    
    # 检查文件是否存在
    if not os.path.exists(data_root):
        print(f"Error: Training data not found at {data_root}")
        return
    
    if not os.path.exists(val_root):
        print(f"Error: Validation data not found at {val_root}")
        return
    
    if not os.path.exists(ratings_csv):
        print(f"Error: Ratings CSV not found at {ratings_csv}")
        return
    
    print(f"✓ Training data: {data_root}")
    print(f"✓ Validation data: {val_root}")
    print(f"✓ Ratings CSV: {ratings_csv}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    # 可选的ResNet架构
    resnet_archs = ['ResNet18', 'ResNet34', 'ResNet50']
    
    print(f"\nAvailable ResNet architectures: {resnet_archs}")
    print("Starting with ResNet18 for demonstration...")
    
    # 创建训练器
    try:
        trainer = ResNetCurriculumLearningTrainer(
            data_root=data_root,
            val_root=val_root,
            ratings_csv=ratings_csv,
            model_save_dir='./resnet_checkpoints',
            log_dir='./resnet_logs',
            resnet_arch='ResNet18',  # 使用ResNet18进行演示
            # 训练参数
            num_epochs=20,  # 减少epoch数用于测试
            batch_size=32,  # 减少batch size
            learning_rate=0.001,
            image_size=64,
            # 课程学习参数
            initial_window_center_pct=5.0,
            window_half_pct=10.0,
            sigma0=30.0,
            sigma_final=500.0,
            replay_ratio=0.15
        )
        
        print("✓ ResNet trainer initialized successfully")
        print(f"✓ Architecture: {trainer.resnet_arch}")
        print(f"✓ Model parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")
        
        # 开始训练
        print("\nStarting training...")
        trainer.train()
        
        print("\nTraining completed successfully!")
        print("Check the following directories for results:")
        print("- ./resnet_checkpoints/ - Model checkpoints")
        print("- ./resnet_logs/ - Training logs and curves")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
