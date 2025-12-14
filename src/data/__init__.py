"""
数据处理模块
"""

from .dataset import get_fashion_mnist_loaders, get_data_info, FashionMNISTInfo

__all__ = ['get_fashion_mnist_loaders', 'get_data_info', 'FashionMNISTInfo']