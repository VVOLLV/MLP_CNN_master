"""
主程序文件
MLP vs CNN 在Fashion-MNIST上的对比实验
"""

import torch
import os
import sys
import argparse
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.getcwd())

from src.config import Config
from src.models import MLP, CNN
from src.data import get_fashion_mnist_loaders, FashionMNISTInfo
from src.utils import Trainer, plot_results, plot_model_comparison, print_summary_table
from src.utils.metrics import evaluate_model, print_detailed_report, calculate_model_complexity


def setup_experiment():
    """
    设置实验配置
    """
    print("="*60)
    print("MLP vs CNN Fashion-MNIST Comparison Experiment")
    print("="*60)
    
    # 创建配置
    config = Config()
    
    # MLP配置
    from src.config import ActivationType, InitType
    config.mlp.hidden_dims = [512, 256, 128]
    config.mlp.activation = ActivationType.RELU
    config.mlp.dropout_rate = 0.2
    config.mlp.use_dropout = True
    config.mlp.weight_init = InitType.XAVIER
    
    # CNN配置
    config.cnn.conv_channels = [32, 64]
    config.cnn.kernel_size = 3
    config.cnn.activation = ActivationType.RELU
    config.cnn.use_batch_norm = True
    config.cnn.use_dropout = True
    config.cnn.dropout_rate = 0.5
    config.cnn.weight_init = InitType.KAIMING
    
    # 训练配置
    config.training.batch_size = 128
    config.training.learning_rate = 0.001
    config.training.num_epochs = 20
    config.training.weight_decay = 1e-4
    config.training.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.training.save_model = True
    config.training.model_dir = "checkpoints"
    
    # 数据配置
    config.data.data_dir = "./data"
    config.data.download = True
    config.data.normalize = True
    
    print(f"Experiment Configuration:")
    print(f"- Device: {config.training.device}")
    print(f"- Epochs: {config.training.num_epochs}")
    print(f"- Batch Size: {config.training.batch_size}")
    print(f"- Learning Rate: {config.training.learning_rate}")
    print(f"- MLP Hidden Layers: {config.mlp.hidden_dims}")
    print(f"- CNN Conv Channels: {config.cnn.conv_channels}")
    print(f"- Data Save Path: {config.data.data_dir}")
    print(f"- Model Save Path: {config.training.model_dir}")
    
    return config


def create_models(config):
    """
    创建MLP和CNN模型
    """
    print("\nCreating models...")
    
    # 创建MLP模型
    mlp_model = MLP(config.mlp)
    mlp_info = mlp_model.get_model_info()
    
    # 创建CNN模型
    cnn_model = CNN(config.cnn)
    cnn_info = cnn_model.get_model_info()
    
    print(f"MLP model created:")
    print(f"- Parameters: {mlp_info['total_parameters']:,}")
    print(f"- Activation: {mlp_info['activation']}")
    print(f"- Dropout Rate: {mlp_info['dropout_rate']}")
    
    print(f"\nCNN model created:")
    print(f"- Parameters: {cnn_info['total_parameters']:,}")
    print(f"- Activation: {cnn_info['activation']}")
    print(f"- BatchNorm: {cnn_info['use_batch_norm']}")
    
    return mlp_model, cnn_model, mlp_info, cnn_info


def train_models(mlp_model, cnn_model, config):
    """
    训练MLP和CNN模型
    """
    print("\nLoading data...")
    
    # 获取数据加载器
    train_loader, test_loader = get_fashion_mnist_loaders(config.data)
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    print("\nStarting MLP training...")
    mlp_trainer = Trainer(mlp_model, config.training)
    mlp_history = mlp_trainer.train(train_loader)
    
    print("\nStarting CNN training...")
    cnn_trainer = Trainer(cnn_model, config.training)
    cnn_history = cnn_trainer.train(train_loader)
    
    # 在测试集上评估
    print("\nEvaluating models on test set...")
    print("\nMLP test results:")
    mlp_test_loss, mlp_test_acc = mlp_trainer.evaluate(test_loader)
    
    print("\nCNN test results:")
    cnn_test_loss, cnn_test_acc = cnn_trainer.evaluate(test_loader)
    
    return mlp_history, cnn_history, test_loader


def visualize_results(mlp_history, cnn_history, mlp_info, cnn_info, config):
    """
    可视化实验结果
    """
    print("\nGenerating result plots...")
    
    # 创建保存目录
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 绘制训练过程对比
    plot_results(
        mlp_history, cnn_history,
        save_path=f"{results_dir}/training_comparison_{timestamp}.png",
        show_plot=False  # 在服务器环境中设为False
    )
    
    # 绘制模型对比
    plot_model_comparison(
        mlp_info, cnn_info,
        save_path=f"{results_dir}/model_comparison_{timestamp}.png",
        show_plot=False
    )
    
    # 打印汇总表格
    print_summary_table(mlp_history, cnn_history, mlp_info, cnn_info)
    
    print(f"\nAll results saved to {results_dir} directory")


def detailed_evaluation(mlp_model, cnn_model, test_loader, config):
    """
    详细评估模型性能
    """
    print("\nPerforming detailed evaluation...")
    
    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
    class_names = FashionMNISTInfo.CLASSES
    
    # 评估MLP
    mlp_metrics = evaluate_model(mlp_model, test_loader, device, class_names)
    print_detailed_report("MLP模型", mlp_metrics, class_names)
    
    # 评估CNN
    cnn_metrics = evaluate_model(cnn_model, test_loader, device, class_names)
    print_detailed_report("CNN模型", cnn_metrics, class_names)
    
    # 计算模型复杂度
    mlp_complexity = calculate_model_complexity(mlp_model, (1, 1, 28, 28))
    cnn_complexity = calculate_model_complexity(cnn_model, (1, 1, 28, 28))
    
    print(f"\nModel complexity comparison:")
    print(f"MLP - Parameters: {mlp_complexity['total_parameters']:,}, Model Size: {mlp_complexity['model_size_mb']:.2f}MB")
    print(f"CNN - Parameters: {cnn_complexity['total_parameters']:,}, Model Size: {cnn_complexity['model_size_mb']:.2f}MB")
    
    return mlp_metrics, cnn_metrics


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='MLP vs CNN Fashion-MNIST Comparison Experiment')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='auto', help='Computing device (auto/cpu/cuda)')
    parser.add_argument('--no_plot', action='store_true', help='Do not display plots')
    
    args = parser.parse_args()
    
    try:
        # 设置实验
        config = setup_experiment()
        
        # 应用命令行参数
        if args.epochs:
            config.training.num_epochs = args.epochs
        if args.batch_size:
            config.training.batch_size = args.batch_size
        if args.lr:
            config.training.learning_rate = args.lr
        if args.device != 'auto':
            config.training.device = args.device
        
        # 创建模型
        mlp_model, cnn_model, mlp_info, cnn_info = create_models(config)
        
        # 训练模型
        mlp_history, cnn_history, test_loader = train_models(mlp_model, cnn_model, config)
        
        # 详细评估
        mlp_metrics, cnn_metrics = detailed_evaluation(mlp_model, cnn_model, test_loader, config)
        
        # 可视化结果
        if not args.no_plot:
            visualize_results(mlp_history, cnn_history, mlp_info, cnn_info, config)
        
        print("\nExperiment completed!")
        print("="*60)
        
    except Exception as e:
        print(f"Error occurred during experiment: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())