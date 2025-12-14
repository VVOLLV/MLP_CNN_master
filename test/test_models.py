"""
模型测试模块
测试MLP和CNN模型的基本功能
"""

import unittest
import torch
import torch.nn as nn
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.config import MLPConfig, CNNConfig, ActivationType, InitType
from src.models import MLP, CNN


class TestMLPModel(unittest.TestCase):
    """MLP模型测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.config = MLPConfig(
            hidden_dims=[512, 256, 128],
            activation=ActivationType.RELU,
            dropout_rate=0.2,
            use_dropout=True,
            weight_init=InitType.XAVIER
        )
        self.model = MLP(self.config)
        
        # 创建测试数据
        self.batch_size = 32
        self.input_size = 784  # 28*28
        self.test_input = torch.randn(self.batch_size, self.input_size)
        self.test_image_input = torch.randn(self.batch_size, 1, 28, 28)
    
    def test_model_creation(self):
        """测试模型创建"""
        self.assertIsInstance(self.model, MLP)
        self.assertIsNotNone(self.model.network)
    
    def test_forward_pass(self):
        """测试前向传播"""
        # 测试展平输入
        output = self.model(self.test_input)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 10)  # 10个类别
        
        # 测试图像输入
        output = self.model(self.test_image_input)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 10)
    
    def test_parameter_count(self):
        """测试参数计数"""
        total_params = self.model.count_parameters()
        self.assertGreater(total_params, 0)
        
        model_info = self.model.get_model_info()
        self.assertEqual(model_info['total_parameters'], total_params)
        self.assertEqual(model_info['model_type'], 'MLP')
    
    def test_different_configurations(self):
        """测试不同配置的模型"""
        # 测试不同激活函数
        configs = [
            MLPConfig(activation=ActivationType.RELU),
            MLPConfig(activation=ActivationType.TANH),
            MLPConfig(activation=ActivationType.LEAKY_RELU)
        ]
        
        for config in configs:
            model = MLP(config)
            output = model(self.test_input)
            self.assertEqual(output.shape, (self.batch_size, 10))
    
    def test_dropout_configurations(self):
        """测试Dropout配置"""
        # 测试有Dropout的模型
        config_with_dropout = MLPConfig(use_dropout=True, dropout_rate=0.5)
        model_with_dropout = MLP(config_with_dropout)
        
        # 测试无Dropout的模型
        config_without_dropout = MLPConfig(use_dropout=False)
        model_without_dropout = MLP(config_without_dropout)
        
        # 两种模型都应该能正常工作
        for model in [model_with_dropout, model_without_dropout]:
            output = model(self.test_input)
            self.assertEqual(output.shape, (self.batch_size, 10))


class TestCNNModel(unittest.TestCase):
    """CNN模型测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.config = CNNConfig(
            conv_channels=[32, 64],
            kernel_size=3,
            activation=ActivationType.RELU,
            use_batch_norm=True,
            use_dropout=True,
            dropout_rate=0.5,
            weight_init=InitType.KAIMING
        )
        self.model = CNN(self.config)
        
        # 创建测试数据
        self.batch_size = 32
        self.test_input = torch.randn(self.batch_size, 1, 28, 28)
    
    def test_model_creation(self):
        """测试模型创建"""
        self.assertIsInstance(self.model, CNN)
        self.assertGreater(len(self.model.conv_layers), 0)
        self.assertIsNotNone(self.model.fc_layers)
    
    def test_forward_pass(self):
        """测试前向传播"""
        output = self.model(self.test_input)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 10)  # 10个类别
    
    def test_parameter_count(self):
        """测试参数计数"""
        total_params = self.model.count_parameters()
        self.assertGreater(total_params, 0)
        
        model_info = self.model.get_model_info()
        self.assertEqual(model_info['total_parameters'], total_params)
        self.assertEqual(model_info['model_type'], 'CNN')
    
    def test_different_configurations(self):
        """测试不同配置的模型"""
        configs = [
            CNNConfig(conv_channels=[16, 32]),
            CNNConfig(conv_channels=[32, 64, 128]),
            CNNConfig(activation=ActivationType.TANH),
            CNNConfig(use_batch_norm=False),
            CNNConfig(use_dropout=False)
        ]
        
        for config in configs:
            model = CNN(config)
            output = model(self.test_input)
            self.assertEqual(output.shape, (self.batch_size, 10))


class TestModelComparison(unittest.TestCase):
    """模型对比测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.batch_size = 16
        self.test_input_mlp = torch.randn(self.batch_size, 784)
        self.test_input_cnn = torch.randn(self.batch_size, 1, 28, 28)
    
    def test_mlp_vs_cnn_output_shapes(self):
        """测试MLP和CNN输出形状一致性"""
        mlp_config = MLPConfig(hidden_dims=[256, 128])
        mlp_model = MLP(mlp_config)
        
        cnn_config = CNNConfig(conv_channels=[32, 64])
        cnn_model = CNN(cnn_config)
        
        mlp_output = mlp_model(self.test_input_mlp)
        cnn_output = cnn_model(self.test_input_cnn)
        
        # 两个模型输出形状应该相同
        self.assertEqual(mlp_output.shape, cnn_output.shape)
        self.assertEqual(mlp_output.shape, (self.batch_size, 10))
    
    def test_parameter_comparison(self):
        """测试参数量对比"""
        mlp_config = MLPConfig(hidden_dims=[512, 256, 128])
        mlp_model = MLP(mlp_config)
        
        cnn_config = CNNConfig(conv_channels=[32, 64])
        cnn_model = CNN(cnn_config)
        
        mlp_params = mlp_model.count_parameters()
        cnn_params = cnn_model.count_parameters()
        
        # 两个模型都应该有参数
        self.assertGreater(mlp_params, 0)
        self.assertGreater(cnn_params, 0)
        
        print(f"\n参数量对比:")
        print(f"MLP: {mlp_params:,}")
        print(f"CNN: {cnn_params:,}")


def run_basic_tests():
    """运行基本测试"""
    print("开始运行模型测试...")
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试用例
    test_suite.addTest(unittest.makeSuite(TestMLPModel))
    test_suite.addTest(unittest.makeSuite(TestCNNModel))
    test_suite.addTest(unittest.makeSuite(TestModelComparison))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    if result.wasSuccessful():
        print("\n✅ 所有测试通过!")
        return True
    else:
        print(f"\n❌ 测试失败: {len(result.failures)} 个失败, {len(result.errors)} 个错误")
        return False


if __name__ == "__main__":
    success = run_basic_tests()
    exit(0 if success else 1)