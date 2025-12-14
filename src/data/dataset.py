"""
Fashion-MNIST数据集加载和处理模块
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from typing import Tuple
from ..config.config import DataConfig


def get_fashion_mnist_loaders(config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    """
    获取Fashion-MNIST数据集的训练和测试数据加载器
    
    Args:
        config: 数据配置对象
        
    Returns:
        Tuple[DataLoader, DataLoader]: 训练和测试数据加载器
    """
    # 定义数据变换
    transform_list = []
    
    if config.normalize:
        # 标准化到[0,1]范围，然后应用归一化
        transform_list.append(transforms.ToTensor())
        # Fashion-MNIST的均值和标准差
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    else:
        transform_list.append(transforms.ToTensor())
    
    transform = transforms.Compose(transform_list)
    
    # 下载训练集
    train_dataset = torchvision.datasets.FashionMNIST(
        root=config.data_dir,
        train=True,
        download=config.download,
        transform=transform
    )
    
    # 下载测试集
    test_dataset = torchvision.datasets.FashionMNIST(
        root=config.data_dir,
        train=False,
        download=config.download,
        transform=transform
    )
    
    # 如果需要从训练集中划分验证集
    if config.train_split < 1.0:
        train_size = int(len(train_dataset) * config.train_split)
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = random_split(
            train_dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=64,  # 默认batch size
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_data_info(config: DataConfig) -> dict:
    """
    获取数据集信息
    
    Args:
        config: 数据配置对象
        
    Returns:
        dict: 包含数据集信息的字典
    """
    transform = transforms.Compose([transforms.ToTensor()])
    
    dataset = torchvision.datasets.FashionMNIST(
        root=config.data_dir,
        train=True,
        download=config.download,
        transform=transform
    )
    
    return {
        'num_classes': 10,
        'class_names': [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ],
        'image_size': (1, 28, 28),  # (channels, height, width)
        'num_train_samples': len(dataset),
        'input_size': 28 * 28  # for MLP
    }


class FashionMNISTInfo:
    """Fashion-MNIST数据集信息类"""
    
    CLASSES = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]
    
    NUM_CLASSES = len(CLASSES)
    IMAGE_SIZE = (1, 28, 28)
    INPUT_SIZE = 28 * 28
    
    @staticmethod
    def get_class_name(index: int) -> str:
        """根据索引获取类别名称"""
        if 0 <= index < len(FashionMNISTInfo.CLASSES):
            return FashionMNISTInfo.CLASSES[index]
        return f"Unknown({index})"