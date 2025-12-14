"""
配置管理模块
管理模型和训练的各种超参数
"""

from dataclasses import dataclass
from typing import List, Optional
from enum import Enum


class ActivationType(Enum):
    """激活函数类型"""
    RELU = "relu"
    TANH = "tanh"
    LEAKY_RELU = "leaky_relu"


class InitType(Enum):
    """权重初始化类型"""
    XAVIER = "xavier"
    KAIMING = "kaiming"
    DEFAULT = "default"


@dataclass
class MLPConfig:
    """MLP模型配置"""
    hidden_dims: List[int] = (512, 256, 128)
    activation: ActivationType = ActivationType.RELU
    dropout_rate: float = 0.2
    use_dropout: bool = True
    weight_init: InitType = InitType.XAVIER
    input_size: int = 784  # 28*28 for Fashion-MNIST
    num_classes: int = 10


@dataclass
class CNNConfig:
    """CNN模型配置"""
    conv_channels: List[int] = (32, 64)
    kernel_size: int = 3
    activation: ActivationType = ActivationType.RELU
    use_batch_norm: bool = True
    use_dropout: bool = True
    dropout_rate: float = 0.5
    weight_init: InitType = InitType.KAIMING
    input_channels: int = 1  # Grayscale images
    num_classes: int = 10
    pool_size: int = 2


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 128
    learning_rate: float = 0.001
    num_epochs: int = 20
    weight_decay: float = 1e-4
    device: str = "cuda"  # or "cpu"
    save_model: bool = True
    model_dir: str = "checkpoints"


@dataclass
class DataConfig:
    """数据配置"""
    data_dir: str = "./data"
    download: bool = True
    normalize: bool = True
    train_split: float = 0.8


@dataclass
class Config:
    """总配置类"""
    mlp: MLPConfig = None
    cnn: CNNConfig = None
    training: TrainingConfig = None
    data: DataConfig = None
    
    def __post_init__(self):
        if self.mlp is None:
            self.mlp = MLPConfig()
        if self.cnn is None:
            self.cnn = CNNConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.data is None:
            self.data = DataConfig()