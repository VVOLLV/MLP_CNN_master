"""
模型训练器模块
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
import time
import os
from ..config.config import TrainingConfig


class Trainer:
    """
    模型训练器
    
    支持模型训练、验证和评估，提供详细的训练日志和指标跟踪
    """
    
    def __init__(self, model: nn.Module, config: TrainingConfig):
        """
        初始化训练器
        
        Args:
            model: 要训练的模型
            config: 训练配置
        """
        self.model = model
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        # 将模型移动到指定设备
        self.model.to(self.device)
        
        # 设置优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # 设置损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 训练历史记录
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        
        # 创建模型保存目录
        if config.save_model and not os.path.exists(config.model_dir):
            os.makedirs(config.model_dir)
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            
        Returns:
            Tuple[float, float]: 平均损失和准确率
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # 反向传播和优化
            loss.backward()
            self.optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            # 打印进度
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Accuracy: {100.*correct/total:.2f}%')
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        验证模型
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            Tuple[float, float]: 平均损失和准确率
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                running_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, List[float]]:
        """
        完整的训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            
        Returns:
            Dict[str, List[float]]: 训练历史记录
        """
        print(f"Starting training: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        print(f"Epochs: {self.config.num_epochs}")
        print(f"Learning Rate: {self.config.learning_rate}")
        print("-" * 50)
        
        best_val_acc = 0.0
        
        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # 验证
            if val_loader is not None:
                val_loss, val_acc = self.validate(val_loader)
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)
                
                # 保存最佳模型
                if val_acc > best_val_acc and self.config.save_model:
                    best_val_acc = val_acc
                    self.save_model(f"best_{self.model.__class__.__name__}.pth")
                    print(f"Saved best model with validation accuracy: {val_acc:.2f}%")
            else:
                val_loss, val_acc = 0.0, 0.0
            
            # 记录训练历史
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            # 打印epoch结果
            epoch_time = time.time() - start_time
            print(f'Epoch [{epoch+1}/{self.config.num_epochs}] '
                  f'Time: {epoch_time:.2f}s - '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        print("-" * 50)
        print("Training completed!")
        
        # 保存最终模型
        if self.config.save_model:
            self.save_model(f"final_{self.model.__class__.__name__}.pth")
        
        return {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        """
        在测试集上评估模型
        
        Args:
            test_loader: 测试数据加载器
            
        Returns:
            Tuple[float, float]: 测试损失和准确率
        """
        test_loss, test_acc = self.validate(test_loader)
        print(f"Test set results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2f}%")
        
        return test_loss, test_acc
    
    def save_model(self, filename: str):
        """
        保存模型
        
        Args:
            filename: 保存的文件名
        """
        filepath = os.path.join(self.config.model_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'config': self.config
        }, filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filename: str):
        """
        加载模型
        
        Args:
            filename: 要加载的文件名
        """
        filepath = os.path.join(self.config.model_dir, filename)
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.train_losses = checkpoint.get('train_losses', [])
            self.train_accuracies = checkpoint.get('train_accuracies', [])
            self.val_losses = checkpoint.get('val_losses', [])
            self.val_accuracies = checkpoint.get('val_accuracies', [])
            print(f"Model loaded from {filepath}")
        else:
            print(f"Model file {filepath} does not exist")
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """
        获取训练历史记录
        
        Returns:
            Dict[str, List[float]]: 训练历史记录
        """
        return {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }