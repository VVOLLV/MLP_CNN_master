"""
数据处理模块测试
"""

import unittest
import torch
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.config import DataConfig
from src.data.dataset import get_fashion_mnist_loaders, get_data_info, FashionMNISTInfo


class TestDataLoader(unittest.TestCase):
    """数据加载器测试类"""
    
    def setUp(self):
        """测试前的设置"""
        self.config = DataConfig(
            data_dir="./test_data",
            download=False,  # 测试时不下载
            normalize=True
        )
    
    def test_fashion_mnist_info(self):
        """测试Fashion-MNIST信息"""
        info = get_data_info(self.config)
        
        self.assertEqual(info['num_classes'], 10)
        self.assertEqual(info['image_size'], (1, 28, 28))
        self.assertEqual(info['input_size'], 784)
        self.assertEqual(len(info['class_names']), 10)
        self.assertIn('T-shirt/top', info['class_names'])
    
    def test_fashion_mnist_info_class(self):
        """测试FashionMNISTInfo类"""
        self.assertEqual(FashionMNISTInfo.NUM_CLASSES, 10)
        self.assertEqual(len(FashionMNISTInfo.CLASSES), 10)
        self.assertEqual(FashionMNISTInfo.INPUT_SIZE, 784)
        self.assertEqual(FashionMNISTInfo.IMAGE_SIZE, (1, 28, 28))
        
        # 测试类别名称获取
        self.assertEqual(FashionMNISTInfo.get_class_name(0), 'T-shirt/top')
        self.assertEqual(FashionMNISTInfo.get_class_name(9), 'Ankle boot')
        self.assertEqual(FashionMNISTInfo.get_class_name(-1), 'Unknown(-1)')
        self.assertEqual(FashionMNISTInfo.get_class_name(10), 'Unknown(10)')


class TestConfigModule(unittest.TestCase):
    """配置模块测试类"""
    
    def test_mlp_config(self):
        """测试MLP配置"""
        from src.config import MLPConfig, ActivationType, InitType
        
        config = MLPConfig(
            hidden_dims=[512, 256],
            activation=ActivationType.RELU,
            dropout_rate=0.3,
            use_dropout=True,
            weight_init=InitType.XAVIER
        )
        
        self.assertEqual(config.hidden_dims, [512, 256])
        self.assertEqual(config.activation, ActivationType.RELU)
        self.assertEqual(config.dropout_rate, 0.3)
        self.assertTrue(config.use_dropout)
        self.assertEqual(config.weight_init, InitType.XAVIER)
    
    def test_cnn_config(self):
        """测试CNN配置"""
        from src.config import CNNConfig, ActivationType, InitType
        
        config = CNNConfig(
            conv_channels=[32, 64],
            kernel_size=3,
            activation=ActivationType.LEAKY_RELU,
            use_batch_norm=True,
            use_dropout=False,
            weight_init=InitType.KAIMING
        )
        
        self.assertEqual(config.conv_channels, [32, 64])
        self.assertEqual(config.kernel_size, 3)
        self.assertEqual(config.activation, ActivationType.LEAKY_RELU)
        self.assertTrue(config.use_batch_norm)
        self.assertFalse(config.use_dropout)
        self.assertEqual(config.weight_init, InitType.KAIMING)
    
    def test_training_config(self):
        """测试训练配置"""
        from src.config import TrainingConfig
        
        config = TrainingConfig(
            batch_size=64,
            learning_rate=0.01,
            num_epochs=10,
            device="cpu"
        )
        
        self.assertEqual(config.batch_size, 64)
        self.assertEqual(config.learning_rate, 0.01)
        self.assertEqual(config.num_epochs, 10)
        self.assertEqual(config.device, "cpu")
    
    def test_data_config(self):
        """测试数据配置"""
        from src.config import DataConfig
        
        config = DataConfig(
            data_dir="./custom_data",
            download=False,
            normalize=False,
            train_split=0.9
        )
        
        self.assertEqual(config.data_dir, "./custom_data")
        self.assertFalse(config.download)
        self.assertFalse(config.normalize)
        self.assertEqual(config.train_split, 0.9)


def run_data_tests():
    """运行数据处理测试"""
    print("开始运行数据处理测试...")
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试用例
    test_suite.addTest(unittest.makeSuite(TestDataLoader))
    test_suite.addTest(unittest.makeSuite(TestConfigModule))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    if result.wasSuccessful():
        print("\n✅ 所有数据处理测试通过!")
        return True
    else:
        print(f"\n❌ 测试失败: {len(result.failures)} 个失败, {len(result.errors)} 个错误")
        return False


if __name__ == "__main__":
    success = run_data_tests()
    exit(0 if success else 1)