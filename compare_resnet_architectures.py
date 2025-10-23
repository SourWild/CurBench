#!/usr/bin/env python3
"""
ResNet架构比较脚本
比较不同ResNet架构在课程学习中的性能
"""

import sys
import os
sys.path.append('/home/student/CurBench')

import pandas as pd
import matplotlib.pyplot as plt
from resnet_curriculum_learning import ResNetCurriculumLearningTrainer
import torch

def compare_architectures():
    """比较不同ResNet架构"""
    print("ResNet Architecture Comparison for Curriculum Learning")
    print("=" * 60)
    
    # 数据路径
    data_root = '/home/student/CurBench/data/tiny-imagenet-200/train'
    val_root = '/home/student/CurBench/data/tiny-imagenet-200/val'
    ratings_csv = '/home/student/CurBench/tmp.csv'
    
    # 要比较的架构
    architectures = ['ResNet18', 'ResNet34', 'ResNet50']
    
    # 存储结果
    results = {}
    
    for arch in architectures:
        print(f"\n{'='*20} Testing {arch} {'='*20}")
        
        try:
            # 创建训练器
            trainer = ResNetCurriculumLearningTrainer(
                data_root=data_root,
                val_root=val_root,
                ratings_csv=ratings_csv,
                model_save_dir=f'./{arch.lower()}_checkpoints',
                log_dir=f'./{arch.lower()}_logs',
                resnet_arch=arch,
                # 快速测试参数
                num_epochs=5,  # 只训练5个epoch用于比较
                batch_size=32,
                learning_rate=0.001,
                image_size=64,
                initial_window_center_pct=5.0,
                window_half_pct=10.0,
                sigma0=30.0,
                sigma_final=200.0,
                replay_ratio=0.15
            )
            
            # 记录模型信息
            model_params = sum(p.numel() for p in trainer.model.parameters())
            print(f"Model parameters: {model_params:,}")
            
            # 快速训练测试
            print("Running quick training test...")
            trainer.train()
            
            # 记录结果
            if trainer.training_history:
                final_accuracy = trainer.training_history[-1]['val_accuracy']
                final_loss = trainer.training_history[-1]['train_loss']
                results[arch] = {
                    'parameters': model_params,
                    'final_accuracy': final_accuracy,
                    'final_loss': final_loss,
                    'history': trainer.training_history
                }
                print(f"✓ {arch} completed - Final accuracy: {final_accuracy:.4f}")
            else:
                print(f"❌ {arch} failed to complete training")
                
        except Exception as e:
            print(f"❌ Error with {arch}: {e}")
            continue
    
    # 生成比较报告
    generate_comparison_report(results)
    
    return results

def generate_comparison_report(results):
    """生成比较报告"""
    print(f"\n{'='*60}")
    print("ARCHITECTURE COMPARISON REPORT")
    print(f"{'='*60}")
    
    if not results:
        print("No successful results to compare.")
        return
    
    # 创建比较表格
    comparison_data = []
    for arch, data in results.items():
        comparison_data.append({
            'Architecture': arch,
            'Parameters': f"{data['parameters']:,}",
            'Final Accuracy': f"{data['final_accuracy']:.4f}",
            'Final Loss': f"{data['final_loss']:.4f}"
        })
    
    df = pd.DataFrame(comparison_data)
    print("\nArchitecture Comparison:")
    print(df.to_string(index=False))
    
    # 绘制比较图表
    plot_architecture_comparison(results)
    
    # 保存结果
    results_df = pd.DataFrame(comparison_data)
    results_df.to_csv('/home/student/CurBench/resnet_architecture_comparison.csv', index=False)
    print(f"\nComparison results saved to: resnet_architecture_comparison.csv")

def plot_architecture_comparison(results):
    """绘制架构比较图表"""
    if not results:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    architectures = list(results.keys())
    
    # 1. 参数数量比较
    param_counts = [results[arch]['parameters'] for arch in architectures]
    axes[0, 0].bar(architectures, param_counts)
    axes[0, 0].set_title('Model Parameters')
    axes[0, 0].set_ylabel('Parameter Count')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. 最终准确率比较
    final_accuracies = [results[arch]['final_accuracy'] for arch in architectures]
    axes[0, 1].bar(architectures, final_accuracies)
    axes[0, 1].set_title('Final Validation Accuracy')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. 训练损失曲线
    for arch in architectures:
        history = results[arch]['history']
        epochs = [h['epoch'] for h in history]
        losses = [h['train_loss'] for h in history]
        axes[1, 0].plot(epochs, losses, label=arch, marker='o')
    
    axes[1, 0].set_title('Training Loss Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    
    # 4. 验证准确率曲线
    for arch in architectures:
        history = results[arch]['history']
        epochs = [h['epoch'] for h in history]
        accuracies = [h['val_accuracy'] for h in history]
        axes[1, 1].plot(epochs, accuracies, label=arch, marker='o')
    
    axes[1, 1].set_title('Validation Accuracy Curves')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('/home/student/CurBench/resnet_architecture_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Architecture comparison plots saved to: resnet_architecture_comparison.png")

def main():
    """主函数"""
    print("ResNet Architecture Comparison for Curriculum Learning")
    print("This script will compare different ResNet architectures")
    print("with a quick training test (5 epochs each)")
    print()
    
    # 检查CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name()}")
    else:
        print("⚠ CUDA not available, using CPU")
    
    # 运行比较
    results = compare_architectures()
    
    if results:
        print(f"\n✓ Comparison completed successfully!")
        print(f"Tested {len(results)} architectures")
    else:
        print(f"\n❌ No architectures completed successfully")

if __name__ == '__main__':
    main()
