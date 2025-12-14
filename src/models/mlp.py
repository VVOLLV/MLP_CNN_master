"""
可配置的多层感知机(MLP)模型实现
"""

import torch
import torch.nn as nn
import torch.nn.init as init
from typing import List
from ..config.config import MLPConfig, ActivationType, InitType


class MLP(nn.Module):
    """
    可配置的多层感知机
    
    支持通过参数指定任意数量和宽度的隐藏层，
    可选激活函数、Dropout和权重初始化方式
    """
    
    def __init__(self, config: MLPConfig):
        super(MLP, self).__init__()
        self.config = config
        
        # 构建网络层
        layers = []
        
        # 输入层到第一个隐藏层
        input_size = config.input_size
        
        # 添加所有隐藏层
        for i, hidden_dim in enumerate(config.hidden_dims):
            # 线性层
            layers.append(nn.Linear(input_size, hidden_dim))
            
            # 激活函数
            activation_fn = self._get_activation_function(config.activation)
            layers.append(activation_fn)
            
            # Dropout层（如果启用）
            if config.use_dropout and config.dropout_rate > 0:
                layers.append(nn.Dropout(config.dropout_rate))
            
            input_size = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_size, config.num_classes))
        
        # 组合所有层
        self.network = nn.Sequential(*layers)
        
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
            if isinstance(m, nn.Linear):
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, input_size)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        # 如果输入是图像数据 (batch_size, 1, 28, 28)，需要展平
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        
        return self.network(x)
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            dict: 包含模型参数和配置信息的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_type': 'MLP',
            'hidden_dims': self.config.hidden_dims,
            'activation': self.config.activation.value,
            'dropout_rate': self.config.dropout_rate if self.config.use_dropout else 0,
            'weight_init': self.config.weight_init.value,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_size': self.config.input_size,
            'num_classes': self.config.num_classes
        }
    
    def count_parameters(self) -> int:
        """
        计算模型总参数量
        
        Returns:
            int: 总参数数量
        """
        return sum(p.numel() for p in self.parameters())


def create_mlp_model(hidden_dims: List[int] = [512, 256, 128],
                    activation: str = 'relu',
                    dropout_rate: float = 0.2,
                    use_dropout: bool = True,
                    weight_init: str = 'xavier') -> MLP:
    """
    便捷函数：创建MLP模型
    
    Args:
        hidden_dims: 隐藏层维度列表
        activation: 激活函数类型
        dropout_rate: Dropout比率
        use_dropout: 是否使用Dropout
        weight_init: 权重初始化方式
        
    Returns:
        MLP: 配置好的MLP模型
    """
    config = MLPConfig(
        hidden_dims=hidden_dims,
        activation=ActivationType(activation),
        dropout_rate=dropout_rate,
        use_dropout=use_dropout,
        weight_init=InitType(weight_init)
    )
    
    return MLP(config)