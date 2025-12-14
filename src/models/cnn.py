"""
可配置的卷积神经网络(CNN)模型实现
"""

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from typing import List
from ..config.config import CNNConfig, ActivationType, InitType


class CNN(nn.Module):
    """
    可配置的卷积神经网络
    
    使用标准卷积结构：包含若干 Conv2d → 激活 → MaxPool 块，
    支持BatchNorm、Dropout和不同的权重初始化方式
    """
    
    def __init__(self, config: CNNConfig):
        super(CNN, self).__init__()
        self.config = config
        
        # 构建卷积层
        self.conv_layers = nn.ModuleList()
        
        # 计算每一层的输入输出通道数
        in_channels = config.input_channels
        
        for i, out_channels in enumerate(config.conv_channels):
            # 卷积块
            conv_block = []
            
            # 卷积层
            conv_block.append(nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=config.kernel_size,
                padding=config.kernel_size // 2  # 保持特征图大小
            ))
            
            # 批归一化（如果启用）
            if config.use_batch_norm:
                conv_block.append(nn.BatchNorm2d(out_channels))
            
            # 激活函数
            activation_fn = self._get_activation_function(config.activation)
            conv_block.append(activation_fn)
            
            # 最大池化
            conv_block.append(nn.MaxPool2d(kernel_size=config.pool_size))
            
            # 添加到模块列表
            self.conv_layers.append(nn.Sequential(*conv_block))
            
            # 更新输入通道数
            in_channels = out_channels
        
        # 计算卷积层输出后的特征图大小
        # Fashion-MNIST: 28x28
        # 经过每个MaxPool2d(kernel_size=2)后，尺寸减半
        final_feature_size = 28 // (config.pool_size ** len(config.conv_channels))
        final_channels = config.conv_channels[-1] if config.conv_channels else config.input_channels
        flattened_size = final_channels * final_feature_size * final_feature_size
        
        # 构建全连接层
        fc_layers = []
        
        # 如果使用Dropout，在卷积层和全连接层之间添加
        if config.use_dropout and config.dropout_rate > 0:
            fc_layers.append(nn.Dropout(config.dropout_rate))
        
        # 全连接层（可以扩展为多层，这里简化为一层）
        fc_layers.append(nn.Linear(flattened_size, config.num_classes))
        
        self.fc_layers = nn.Sequential(*fc_layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _get_activation_function(self, activation_type: ActivationType) -> nn.Module:
        """
        根据配置获取激活函数
        
        Args:
            activation_type: 激活函数类型
            
        Returns:
            nn.Module: 对应的激活函数模块
        """
        if activation_type == ActivationType.RELU:
            return nn.ReLU(inplace=True)
        elif activation_type == ActivationType.TANH:
            return nn.Tanh()
        elif activation_type == ActivationType.LEAKY_RELU:
            return nn.LeakyReLU(0.01, inplace=True)
        else:
            return nn.ReLU(inplace=True)  # 默认使用ReLU
    
    def _initialize_weights(self):
        """
        根据配置初始化网络权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if self.config.weight_init == InitType.XAVIER:
                    init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        init.constant_(m.bias, 0)
                elif self.config.weight_init == InitType.KAIMING:
                    init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        init.constant_(m.bias, 0)
                elif self.config.weight_init == InitType.DEFAULT:
                    # 使用PyTorch默认初始化
                    pass
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if self.config.weight_init == InitType.XAVIER:
                    init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        init.constant_(m.bias, 0)
                elif self.config.weight_init == InitType.KAIMING:
                    init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, channels, height, width)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        # 通过卷积层
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        
        # 展平特征图
        x = x.view(x.size(0), -1)
        
        # 通过全连接层
        x = self.fc_layers(x)
        
        return x
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            dict: 包含模型参数和配置信息的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_type': 'CNN',
            'conv_channels': self.config.conv_channels,
            'kernel_size': self.config.kernel_size,
            'activation': self.config.activation.value,
            'use_batch_norm': self.config.use_batch_norm,
            'dropout_rate': self.config.dropout_rate if self.config.use_dropout else 0,
            'weight_init': self.config.weight_init.value,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_channels': self.config.input_channels,
            'num_classes': self.config.num_classes,
            'pool_size': self.config.pool_size
        }
    
    def count_parameters(self) -> int:
        """
        计算模型总参数量
        
        Returns:
            int: 总参数数量
        """
        return sum(p.numel() for p in self.parameters())


def create_cnn_model(conv_channels: List[int] = [32, 64],
                    kernel_size: int = 3,
                    activation: str = 'relu',
                    use_batch_norm: bool = True,
                    use_dropout: bool = True,
                    dropout_rate: float = 0.5,
                    weight_init: str = 'kaiming') -> CNN:
    """
    便捷函数：创建CNN模型
    
    Args:
        conv_channels: 卷积层通道数列表
        kernel_size: 卷积核大小
        activation: 激活函数类型
        use_batch_norm: 是否使用批归一化
        use_dropout: 是否使用Dropout
        dropout_rate: Dropout比率
        weight_init: 权重初始化方式
        
    Returns:
        CNN: 配置好的CNN模型
    """
    config = CNNConfig(
        conv_channels=conv_channels,
        kernel_size=kernel_size,
        activation=ActivationType(activation),
        use_batch_norm=use_batch_norm,
        use_dropout=use_dropout,
        dropout_rate=dropout_rate,
        weight_init=InitType(weight_init)
    )
    
    return CNN(config)


class ImprovedCNN(nn.Module):
    """
    改进的CNN模型，包含更多层次和更复杂的结构
    """
    
    def __init__(self, config: CNNConfig):
        super(ImprovedCNN, self).__init__()
        self.config = config
        
        # 第一个卷积块
        self.conv1 = nn.Sequential(
            nn.Conv2d(config.input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if config.use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if config.use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # 第二个卷积块
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if config.use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if config.use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # 计算展平后的特征大小
        # 输入: 28x28 -> conv1: 14x14 -> conv2: 7x7
        flattened_size = 64 * 7 * 7
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Dropout(config.dropout_rate) if config.use_dropout else nn.Identity(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate) if config.use_dropout else nn.Identity(),
            nn.Linear(128, config.num_classes)
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if self.config.weight_init == InitType.KAIMING:
                    init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif self.config.weight_init == InitType.XAVIER:
                    init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if self.config.weight_init == InitType.KAIMING:
                    init.kaiming_normal_(m.weight)
                elif self.config.weight_init == InitType.XAVIER:
                    init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x