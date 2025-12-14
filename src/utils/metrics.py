"""
模型评估指标模块
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


def count_parameters(model: nn.Module) -> int:
    """
    计算模型总参数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        int: 总参数数量
    """
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """
    计算模型可训练参数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        int: 可训练参数数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_model(model: nn.Module, 
                  test_loader: DataLoader, 
                  device: torch.device,
                  class_names: List[str] = None) -> Dict:
    """
    全面评估模型性能
    
    Args:
        model: 要评估的模型
        test_loader: 测试数据加载器
        device: 计算设备
        class_names: 类别名称列表
        
    Returns:
        Dict: 包含各种评估指标的字典
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    test_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    # 计算基本指标
    accuracy = 100. * correct / total
    avg_loss = test_loss / len(test_loader)
    
    # 计算详细分类报告
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(10)]  # Fashion-MNIST有10个类别
    
    classification_rep = classification_report(
        all_targets, 
        all_predictions, 
        target_names=class_names,
        output_dict=True
    )
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_predictions)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'classification_report': classification_rep,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'total_samples': total,
        'correct_predictions': correct
    }


def plot_confusion_matrix(cm: np.ndarray, 
                         class_names: List[str],
                         title: str = "Confusion Matrix",
                         save_path: str = None,
                         show_plot: bool = True) -> None:
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        title: 图表标题
        save_path: 保存路径
        show_plot: 是否显示图表
    """
    plt.figure(figsize=(10, 8))
    
    # 使用seaborn绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    
    # 显示图片
    if show_plot:
        plt.show()
    else:
        plt.close()


def compare_models(mlp_metrics: Dict, 
                   cnn_metrics: Dict,
                   class_names: List[str] = None) -> Dict:
    """
    比较两个模型的性能
    
    Args:
        mlp_metrics: MLP模型评估结果
        cnn_metrics: CNN模型评估结果
        class_names: 类别名称列表
        
    Returns:
        Dict: 比较结果
    """
    comparison = {
        'accuracy_diff': cnn_metrics['accuracy'] - mlp_metrics['accuracy'],
        'loss_diff': cnn_metrics['loss'] - mlp_metrics['loss'],
        'mlp_better_classes': [],
        'cnn_better_classes': [],
        'class_wise_comparison': {}
    }
    
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(10)]
    
    # 逐类别比较
    for i, class_name in enumerate(class_names):
        if class_name in mlp_metrics['classification_report'] and class_name in cnn_metrics['classification_report']:
            mlp_f1 = mlp_metrics['classification_report'][class_name]['f1-score']
            cnn_f1 = cnn_metrics['classification_report'][class_name]['f1-score']
            
            comparison['class_wise_comparison'][class_name] = {
                'mlp_f1': mlp_f1,
                'cnn_f1': cnn_f1,
                'diff': cnn_f1 - mlp_f1
            }
            
            if mlp_f1 > cnn_f1:
                comparison['mlp_better_classes'].append(class_name)
            elif cnn_f1 > mlp_f1:
                comparison['cnn_better_classes'].append(class_name)
    
    return comparison


def print_detailed_report(model_name: str, 
                         metrics: Dict, 
                         class_names: List[str] = None) -> None:
    """
    Print detailed evaluation report
    
    Args:
        model_name: Model name
        metrics: Evaluation metrics
        class_names: List of class names
    """
    print(f"\n{'='*60}")
    print(f"{model_name} Detailed Evaluation Report")
    print(f"{'='*60}")
    
    print(f"Overall Accuracy: {metrics['accuracy']:.2f}%")
    print(f"Average Loss: {metrics['loss']:.4f}")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"Correct Predictions: {metrics['correct_predictions']}")
    
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(10)]
    
    print(f"\nPer-Class Performance:")
    print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
    print("-" * 45)
    
    for class_name in class_names:
        if class_name in metrics['classification_report']:
            report = metrics['classification_report'][class_name]
            print(f"{class_name:<15} {report['precision']:<10.3f} {report['recall']:<10.3f} {report['f1-score']:<10.3f}")
    
    print(f"\nMacro Average: {metrics['classification_report']['macro avg']['f1-score']:.3f}")
    print(f"Weighted Average: {metrics['classification_report']['weighted avg']['f1-score']:.3f}")
    print(f"{'='*60}")


def calculate_model_complexity(model: nn.Module, 
                            input_shape: Tuple[int, ...]) -> Dict:
    """
    计算模型复杂度指标
    
    Args:
        model: PyTorch模型
        input_shape: 输入张量形状 (batch_size, channels, height, width)
        
    Returns:
        Dict: 包含复杂度指标的字典
    """
    # 计算参数量
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)
    
    # 计算模型大小（MB）
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    model_size = (param_size + buffer_size) / 1024 / 1024  # 转换为MB
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': model_size,
        'parameters_per_mb': total_params / model_size if model_size > 0 else 0
    }