"""
结果可视化模块
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from typing import Dict, List, Tuple, Optional
import os

# 设置英文字体
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_results(mlp_history: Dict[str, List[float]], 
                cnn_history: Dict[str, List[float]],
                save_path: str = None,
                show_plot: bool = True) -> None:
    """
    绘制MLP和CNN的训练结果对比图
    
    Args:
        mlp_history: MLP模型的训练历史
        cnn_history: CNN模型的训练历史
        save_path: 图片保存路径
        show_plot: 是否显示图片
    """
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('MLP vs CNN Model Performance Comparison', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(mlp_history['train_losses']) + 1)
    
    # 训练损失对比
    axes[0, 0].plot(epochs, mlp_history['train_losses'], 'b-', label='MLP', linewidth=2)
    axes[0, 0].plot(epochs, cnn_history['train_losses'], 'r-', label='CNN', linewidth=2)
    axes[0, 0].set_title('Training Loss Comparison')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 训练准确率对比
    axes[0, 1].plot(epochs, mlp_history['train_accuracies'], 'b-', label='MLP', linewidth=2)
    axes[0, 1].plot(epochs, cnn_history['train_accuracies'], 'r-', label='CNN', linewidth=2)
    axes[0, 1].set_title('Training Accuracy Comparison')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 验证损失对比（如果有）
    if mlp_history['val_losses'] and cnn_history['val_losses']:
        axes[1, 0].plot(epochs, mlp_history['val_losses'], 'b-', label='MLP', linewidth=2)
        axes[1, 0].plot(epochs, cnn_history['val_losses'], 'r-', label='CNN', linewidth=2)
        axes[1, 0].set_title('Validation Loss Comparison')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No Validation Data', ha='center', va='center', 
                       transform=axes[1, 0].transAxes, fontsize=14)
        axes[1, 0].set_title('Validation Loss Comparison')
    
    # 验证准确率对比（如果有）
    if mlp_history['val_accuracies'] and cnn_history['val_accuracies']:
        axes[1, 1].plot(epochs, mlp_history['val_accuracies'], 'b-', label='MLP', linewidth=2)
        axes[1, 1].plot(epochs, cnn_history['val_accuracies'], 'r-', label='CNN', linewidth=2)
        axes[1, 1].set_title('Validation Accuracy Comparison')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'No Validation Data', ha='center', va='center', 
                       transform=axes[1, 1].transAxes, fontsize=14)
        axes[1, 1].set_title('Validation Accuracy Comparison')
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Result plot saved to: {save_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_single_model(history: Dict[str, List[float]], 
                     model_name: str = "Model",
                     save_path: str = None,
                     show_plot: bool = True) -> None:
    """
    Plot training results for a single model
    
    Args:
        history: Training history
        model_name: Model name
        save_path: Image save path
        show_plot: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f'{model_name} Training Process', fontsize=14, fontweight='bold')
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # 损失曲线
    axes[0].plot(epochs, history['train_losses'], 'b-', label='Training Loss', linewidth=2)
    if history['val_losses']:
        axes[0].plot(epochs, history['val_losses'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_title('Loss Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[1].plot(epochs, history['train_accuracies'], 'b-', label='Training Accuracy', linewidth=2)
    if history['val_accuracies']:
        axes[1].plot(epochs, history['val_accuracies'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Accuracy Curve')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Result plot saved to: {save_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_model_comparison(mlp_info: dict, cnn_info: dict, 
                         save_path: str = None,
                         show_plot: bool = True) -> None:
    """
    Plot model structure comparison
    
    Args:
        mlp_info: MLP model information
        cnn_info: CNN model information
        save_path: Image save path
        show_plot: Whether to display the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # MLP信息
    mlp_data = {
        'Total Params': mlp_info['total_parameters'],
        'Trainable Params': mlp_info['trainable_parameters'],
        'Hidden Layers': len(mlp_info['hidden_dims']),
        'Dropout Rate': mlp_info['dropout_rate'] * 100,
        'Classes': mlp_info['num_classes']
    }
    
    # CNN信息
    cnn_data = {
        'Total Params': cnn_info['total_parameters'],
        'Trainable Params': cnn_info['trainable_parameters'],
        'Conv Layers': len(cnn_info['conv_channels']),
        'Dropout Rate': cnn_info['dropout_rate'] * 100,
        'Classes': cnn_info['num_classes']
    }
    
    # 绘制柱状图对比
    categories = list(mlp_data.keys())
    mlp_values = list(mlp_data.values())
    cnn_values = list(cnn_data.values())
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax1.bar(x - width/2, mlp_values, width, label='MLP', alpha=0.8)
    ax1.bar(x + width/2, cnn_values, width, label='CNN', alpha=0.8)
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Values')
    ax1.set_title('Model Parameters Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制参数量对比饼图
    total_params = mlp_info['total_parameters'] + cnn_info['total_parameters']
    sizes = [mlp_info['total_parameters'], cnn_info['total_parameters']]
    labels = [f'MLP\n({mlp_info["total_parameters"]:,})', 
              f'CNN\n({cnn_info["total_parameters"]:,})']
    colors = ['#66b3ff', '#ff9999']
    
    ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title(f'Parameter Distribution Comparison\nTotal Parameters: {total_params:,}')
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to: {save_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    else:
        plt.close()


def print_summary_table(mlp_history: Dict[str, List[float]], 
                       cnn_history: Dict[str, List[float]],
                       mlp_info: dict,
                       cnn_info: dict) -> None:
    """
    Print results summary table
    
    Args:
        mlp_history: MLP training history
        cnn_history: CNN training history
        mlp_info: MLP model information
        cnn_info: CNN model information
    """
    print("\n" + "="*80)
    print("Model Performance Comparison Summary")
    print("="*80)
    
    # 获取最终指标
    mlp_final_train_acc = mlp_history['train_accuracies'][-1] if mlp_history['train_accuracies'] else 0
    mlp_final_val_acc = mlp_history['val_accuracies'][-1] if mlp_history['val_accuracies'] else 0
    mlp_best_val_acc = max(mlp_history['val_accuracies']) if mlp_history['val_accuracies'] else 0
    
    cnn_final_train_acc = cnn_history['train_accuracies'][-1] if cnn_history['train_accuracies'] else 0
    cnn_final_val_acc = cnn_history['val_accuracies'][-1] if cnn_history['val_accuracies'] else 0
    cnn_best_val_acc = max(cnn_history['val_accuracies']) if cnn_history['val_accuracies'] else 0
    
    # 打印表格
    print(f"{'Metrics':<20} {'MLP':<15} {'CNN':<15} {'Difference':<15}")
    print("-" * 65)
    print(f"{'Total Parameters':<20} {mlp_info['total_parameters']:<15,} {cnn_info['total_parameters']:<15,} {cnn_info['total_parameters'] - mlp_info['total_parameters']:<15,}")
    print(f"{'Final Train Acc':<20} {mlp_final_train_acc:<15.2f}% {cnn_final_train_acc:<15.2f}% {cnn_final_train_acc - mlp_final_train_acc:<15.2f}%")
    print(f"{'Final Val Acc':<20} {mlp_final_val_acc:<15.2f}% {cnn_final_val_acc:<15.2f}% {cnn_final_val_acc - mlp_final_val_acc:<15.2f}%")
    print(f"{'Best Val Acc':<20} {mlp_best_val_acc:<15.2f}% {cnn_best_val_acc:<15.2f}% {cnn_best_val_acc - mlp_best_val_acc:<15.2f}%")
    
    print("\nModel Configuration:")
    print(f"MLP: hidden_dims={mlp_info['hidden_dims']}, activation={mlp_info['activation']}, dropout={mlp_info['dropout_rate']}")
    print(f"CNN: conv_channels={cnn_info['conv_channels']}, activation={cnn_info['activation']}, batch_norm={cnn_info['use_batch_norm']}")
    print("="*80)