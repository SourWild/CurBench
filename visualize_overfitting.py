#!/usr/bin/env python3
"""
过拟合可视化工具
用于比较不同版本的训练曲线和过拟合程度
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def extract_training_stats(log_file):
    """从日志文件中提取训练和验证准确度"""
    if not Path(log_file).exists():
        print(f"❌ File not found: {log_file}")
        return None, None, None
    
    epochs = []
    train_accs = []
    valid_accs = []
    
    with open(log_file, 'r') as f:
        current_epoch = None
        for line in f:
            # 提取epoch
            epoch_match = re.search(r'Epoch (\d+)/\d+', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
            
            # 提取训练准确度
            train_match = re.search(r'Train Acc[:\s=]+(\d+\.?\d*)%', line)
            if train_match and current_epoch:
                train_acc = float(train_match.group(1))
                
            # 提取验证准确度
            valid_match = re.search(r'Valid Acc[:\s=]+(\d+\.?\d*)%', line)
            if valid_match and current_epoch:
                valid_acc = float(valid_match.group(1))
                
                # 两个都有了，记录下来
                epochs.append(current_epoch)
                train_accs.append(train_acc)
                valid_accs.append(valid_acc)
    
    return epochs, train_accs, valid_accs

def plot_comparison(logs_dict, save_path='overfitting_comparison.png'):
    """绘制多个版本的对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('🛡️ Overfitting Analysis & Comparison', fontsize=16, fontweight='bold')
    
    colors = ['red', 'blue', 'green', 'purple', 'orange']
    
    # 子图1: 训练准确度对比
    ax1 = axes[0, 0]
    ax1.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 验证准确度对比
    ax2 = axes[0, 1]
    ax2.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.grid(True, alpha=0.3)
    
    # 子图3: Train-Valid Gap
    ax3 = axes[1, 0]
    ax3.set_title('Train-Valid Gap (Overfitting Indicator)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Gap (%)')
    ax3.axhline(y=35, color='orange', linestyle='--', label='Target Gap (<35%)', linewidth=2)
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 总结统计
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = "📊 Summary Statistics\n\n"
    
    for idx, (name, log_file) in enumerate(logs_dict.items()):
        print(f"\n📁 Processing {name}...")
        epochs, train_accs, valid_accs = extract_training_stats(log_file)
        
        if epochs is None or len(epochs) == 0:
            print(f"⚠️  No data found in {log_file}")
            continue
        
        color = colors[idx % len(colors)]
        
        # 绘制训练准确度
        ax1.plot(epochs, train_accs, label=name, color=color, linewidth=2, marker='o', 
                markersize=3, alpha=0.7)
        
        # 绘制验证准确度
        ax2.plot(epochs, valid_accs, label=name, color=color, linewidth=2, marker='s',
                markersize=3, alpha=0.7)
        
        # 计算并绘制gap
        gaps = [t - v for t, v in zip(train_accs, valid_accs)]
        ax3.plot(epochs, gaps, label=name, color=color, linewidth=2, alpha=0.7)
        
        # 添加统计信息
        max_train = max(train_accs)
        max_valid = max(valid_accs)
        final_train = train_accs[-1]
        final_valid = valid_accs[-1]
        final_gap = final_train - final_valid
        
        summary_text += f"{name}:\n"
        summary_text += f"  Max Train: {max_train:.2f}%\n"
        summary_text += f"  Max Valid: {max_valid:.2f}%\n"
        summary_text += f"  Final Train: {final_train:.2f}%\n"
        summary_text += f"  Final Valid: {final_valid:.2f}%\n"
        summary_text += f"  Final Gap: {final_gap:.2f}%\n"
        
        if final_gap < 35:
            summary_text += f"  Status: ✅ Good\n\n"
        elif final_gap < 45:
            summary_text += f"  Status: ⚠️ Moderate\n\n"
        else:
            summary_text += f"  Status: ❌ Overfitted\n\n"
    
    # 添加图例
    ax1.legend(loc='best')
    ax2.legend(loc='best')
    ax3.legend(loc='best')
    
    # 添加总结文本
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved to: {save_path}")
    
    return fig

def print_overfitting_report(logs_dict):
    """打印详细的过拟合报告"""
    print("\n" + "="*80)
    print("📊 OVERFITTING ANALYSIS REPORT")
    print("="*80 + "\n")
    
    results = []
    
    for name, log_file in logs_dict.items():
        epochs, train_accs, valid_accs = extract_training_stats(log_file)
        
        if epochs is None or len(epochs) == 0:
            continue
        
        final_train = train_accs[-1]
        final_valid = valid_accs[-1]
        final_gap = final_train - final_valid
        max_valid = max(valid_accs)
        
        results.append({
            'name': name,
            'final_train': final_train,
            'final_valid': final_valid,
            'final_gap': final_gap,
            'max_valid': max_valid,
            'num_epochs': len(epochs)
        })
    
    # 排序：按gap从小到大
    results.sort(key=lambda x: x['final_gap'])
    
    # 打印表格
    print(f"{'Version':<25} {'Train Acc':<12} {'Valid Acc':<12} {'Gap':<10} {'Max Valid':<12} {'Status':<15}")
    print("-" * 95)
    
    for r in results:
        status = "✅ Good" if r['final_gap'] < 35 else ("⚠️ Moderate" if r['final_gap'] < 45 else "❌ Overfitted")
        print(f"{r['name']:<25} {r['final_train']:>10.2f}% {r['final_valid']:>10.2f}% "
              f"{r['final_gap']:>8.2f}% {r['max_valid']:>10.2f}% {status:<15}")
    
    print("\n" + "="*80)
    print("📈 RECOMMENDATIONS")
    print("="*80 + "\n")
    
    best = results[0] if results else None
    worst = results[-1] if results else None
    
    if best and worst:
        print(f"🏆 Best Model: {best['name']}")
        print(f"   - Lowest Gap: {best['final_gap']:.2f}%")
        print(f"   - Best Balance between Train ({best['final_train']:.2f}%) and Valid ({best['final_valid']:.2f}%)")
        print()
        
        if worst['final_gap'] > 45:
            print(f"⚠️  {worst['name']} shows severe overfitting (Gap: {worst['final_gap']:.2f}%)")
            print(f"   Suggestions:")
            print(f"   1. Increase p0 (initial coverage)")
            print(f"   2. Decrease E_sched (faster to full data)")
            print(f"   3. Add/increase label smoothing")
            print(f"   4. Reduce block_size")
            print(f"   5. Enable early stopping")
    
    print()

if __name__ == "__main__":
    # 定义要分析的日志文件
    logs_to_analyze = {
        'Original (Overfitted)': 'log_gpu1_agi_elo.txt',
        'Enhanced': 'log_enhanced_agi_elo.txt',
        'Improved Conservative': 'log_improved_conservative.txt',
        'Improved Aggressive': 'log_improved_aggressive.txt',
    }
    
    # 只包含存在的文件
    existing_logs = {name: path for name, path in logs_to_analyze.items() 
                     if Path(path).exists()}
    
    if not existing_logs:
        print("❌ No log files found. Please run training first.")
        print("\nExpected files:")
        for name, path in logs_to_analyze.items():
            print(f"  - {path}")
    else:
        print(f"📁 Found {len(existing_logs)} log files to analyze")
        
        # 打印报告
        print_overfitting_report(existing_logs)
        
        # 生成可视化
        try:
            plot_comparison(existing_logs)
            print("\n📊 Visualization complete!")
            print("   View: overfitting_comparison.png")
        except Exception as e:
            print(f"\n⚠️  Could not generate plot: {e}")
            print("   Install matplotlib if needed: pip install matplotlib")

