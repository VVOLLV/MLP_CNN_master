#!/usr/bin/env python3
"""
简化的项目测试脚本
"""

import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.getcwd())

def test_project():
    """测试项目基本功能"""
    print("🔍 开始测试项目...")
    
    try:
        # 测试配置模块
        print("📦 测试配置模块...")
        from src.config import Config, MLPConfig, CNNConfig, ActivationType
        config = Config()
        print("✅ 配置模块导入成功")
        
        # 测试模型模块
        print("🧠 测试模型模块...")
        from src.models import MLP, CNN
        
        # 创建MLP
        mlp_config = MLPConfig(hidden_dims=[256, 128])
        mlp = MLP(mlp_config)
        print(f"✅ MLP创建成功，参数量: {mlp.count_parameters():,}")
        
        # 创建CNN
        cnn_config = CNNConfig(conv_channels=[32, 64])
        cnn = CNN(cnn_config)
        print(f"✅ CNN创建成功，参数量: {cnn.count_parameters():,}")
        
        # 测试数据模块（配置信息）
        print("📊 测试数据模块...")
        from src.data import FashionMNISTInfo
        print(f"✅ Fashion-MNIST信息: {FashionMNISTInfo.NUM_CLASSES}个类别")
        
        # 测试工具模块
        print("🔧 测试工具模块...")
        from src.utils.metrics import count_parameters
        print(f"✅ 参数计数功能正常: MLP {count_parameters(mlp):,} 参数")
        
        print("\n🎉 所有测试通过！项目结构完整，功能正常。")
        print("\n📋 项目信息:")
        print(f"   - MLP参数量: {mlp.count_parameters():,}")
        print(f"   - CNN参数量: {cnn.count_parameters():,}")
        print(f"   - 隐藏层配置: {mlp_config.hidden_dims}")
        print(f"   - 卷积通道配置: {cnn_config.conv_channels}")
        print(f"   - 激活函数: {mlp_config.activation.value}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_project()
    print(f"\n{'='*60}")
    print(f"测试结果: {'✅ 成功' if success else '❌ 失败'}")
    print(f"{'='*60}")
    exit(0 if success else 1)