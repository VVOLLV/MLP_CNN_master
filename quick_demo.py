#!/usr/bin/env python3
"""
快速演示脚本 - 运行一个极简的MLP vs CNN对比实验
"""

import os
import sys
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.getcwd())

from src.config import Config, ActivationType
from src.models import MLP, CNN
from src.data import FashionMNISTInfo
from src.utils.metrics import count_parameters

def demo():
    """运行演示"""
    print("🚀 MLP vs CNN 快速演示")
    print("=" * 50)
    
    # 1. 创建配置
    config = Config()
    config.training.num_epochs = 1  # 只训练1轮
    config.training.batch_size = 64
    config.training.learning_rate = 0.01
    
    # 2. 创建模型
    print("\n📊 创建模型...")
    
    # MLP配置 - 简化版本
    config.mlp.hidden_dims = [128, 64]
    config.mlp.activation = ActivationType.RELU
    mlp = MLP(config.mlp)
    mlp_info = mlp.get_model_info()
    
    # CNN配置 - 简化版本
    config.cnn.conv_channels = [16, 32]
    config.cnn.activation = ActivationType.RELU
    cnn = CNN(config.cnn)
    cnn_info = cnn.get_model_info()
    
    print(f"✅ MLP: {mlp_info['total_parameters']:,} 参数")
    print(f"✅ CNN: {cnn_info['total_parameters']:,} 参数")
    
    # 3. 测试前向传播
    print("\n🧪 测试前向传播...")
    
    # 创建虚拟数据
    batch_size = 4
    mlp_input = torch.randn(batch_size, 784)  # 展平的图像
    cnn_input = torch.randn(batch_size, 1, 28, 28)  # 原始图像
    
    with torch.no_grad():
        mlp_output = mlp(mlp_input)
        cnn_output = cnn(cnn_input)
        
        print(f"✅ MLP输出形状: {mlp_output.shape}")
        print(f"✅ CNN输出形状: {cnn_output.shape}")
        
        # 验证输出形状
        assert mlp_output.shape == (batch_size, 10), f"MLP输出形状错误: {mlp_output.shape}"
        assert cnn_output.shape == (batch_size, 10), f"CNN输出形状错误: {cnn_output.shape}"
        print("✅ 输出形状验证通过")
    
    # 4. 显示对比信息
    print("\n📈 模型对比:")
    print(f"{'模型':<8} {'参数量':<12} {'隐藏层/卷积':<15} {'激活函数':<10}")
    print("-" * 50)
    print(f"{'MLP':<8} {mlp_info['total_parameters']:<12,} {str(mlp_info['hidden_dims']):<15} {mlp_info['activation']:<10}")
    print(f"{'CNN':<8} {cnn_info['total_parameters']:<12,} {str(cnn_info['conv_channels']):<15} {cnn_info['activation']:<10}")
    
    # 5. 数据集信息
    print(f"\n📊 Fashion-MNIST数据集信息:")
    print(f"   类别数: {FashionMNISTInfo.NUM_CLASSES}")
    print(f"   图像尺寸: {FashionMNISTInfo.IMAGE_SIZE}")
    print(f"   输入尺寸: {FashionMNISTInfo.INPUT_SIZE}")
    print(f"   类别示例: {', '.join(FashionMNISTInfo.CLASSES[:5])}...")
    
    print(f"\n🎯 参数量对比:")
    param_ratio = cnn_info['total_parameters'] / mlp_info['total_parameters']
    print(f"   CNN参数量是MLP的 {param_ratio:.2%}")
    print(f"   CNN参数量减少: {mlp_info['total_parameters'] - cnn_info['total_parameters']:,} ({(1-param_ratio):.1%})")
    
    print("\n✨ 演示完成！项目结构完整，功能正常。")
    print("\n💡 运行完整训练:")
    print("   python main.py --epochs 20")
    print("   python main.py --epochs 10 --batch_size 256 --lr 0.001")
    
    return True

if __name__ == "__main__":
    try:
        success = demo()
        exit(0 if success else 1)
    except Exception as e:
        print(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)