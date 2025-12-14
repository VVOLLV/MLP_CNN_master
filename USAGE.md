# 项目使用指南

## 🎉 项目搭建完成！

所有导入错误已修复，项目现在可以正常运行。

## 🚀 快速开始

### 1. 激活环境
```bash
conda activate MLP
```

### 2. 运行完整实验
```bash
# 使用默认配置（20轮训练）
python main.py

# 自定义参数
python main.py --epochs 10 --batch_size 256 --lr 0.0005 --device cuda

# 不显示图表（服务器环境）
python main.py --no_plot
```

### 3. 快速测试（不依赖数据下载）
```bash
python test_without_data.py
```

### 4. 运行单元测试
```bash
# 快速测试
python test/run_tests.py --quick

# 完整测试（需要下载数据）
python test/run_tests.py
```

## 📊 可用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 20 | 训练轮数 |
| `--batch_size` | 128 | 批次大小 |
| `--lr` | 0.001 | 学习率 |
| `--device` | auto | 计算设备 (auto/cpu/cuda) |
| `--no_plot` | False | 不显示图表 |

## 🧠 模型配置

### MLP配置（可修改main.py中的setup_experiment函数）
- `hidden_dims`: 隐藏层维度，默认 `[512, 256, 128]`
- `activation`: 激活函数，默认 `ReLU`
- `dropout_rate`: Dropout比率，默认 `0.2`
- `weight_init`: 权重初始化，默认 `Xavier`

### CNN配置
- `conv_channels`: 卷积通道数，默认 `[32, 64]`
- `kernel_size`: 卷积核大小，默认 `3`
- `activation`: 激活函数，默认 `ReLU`
- `use_batch_norm`: 是否使用批归一化，默认 `True`
- `dropout_rate`: Dropout比率，默认 `0.5`

## 📈 输出结果

程序会自动生成：

1. **训练过程对比图** (`results/training_comparison_*.png`)
   - 训练损失对比
   - 训练准确率对比
   - 验证损失对比
   - 验证准确率对比

2. **模型结构对比图** (`results/model_comparison_*.png`)
   - 参数量对比柱状图
   - 参数分布饼图

3. **模型保存** (`checkpoints/`)
   - `best_模型名.pth` - 最佳验证性能模型
   - `final_模型名.pth` - 最终训练模型

4. **性能报告** (控制台输出)
   - 详细的指标对比表格
   - 每个类别的分类性能
   - 模型复杂度分析

## 🔧 故障排除

### 导入错误
如果遇到导入错误，确保：
1. 在项目根目录运行命令
2. 已激活MLP conda环境
3. 所有依赖已安装：`pip install -r requirements.txt`

### CUDA错误
如果遇到CUDA相关错误：
- 使用 `--device cpu` 强制使用CPU
- 或确保有可用的GPU：`python -c "import torch; print(torch.cuda.is_available())"`

### 内存不足
如果遇到内存不足：
- 减小batch_size：`--batch_size 64`
- 使用CPU训练：`--device cpu`

## 📋 实验报告示例

```
================================================================================
模型性能对比汇总
================================================================================
指标                   MLP             CNN             差异             
-----------------------------------------------------------------
模型参数量                567,434         50,378          -517,056       
最终训练准确率              92.50          % 94.80          % 2.30           
 %最佳验证准确率              88.90          % 91.20          % 2.30           
================================================================================
```

## 🎯 预期结果

在Fashion-MNIST数据集上，通常：
- **MLP**: 参数量较多，训练稍慢，但效果不错
- **CNN**: 参数量更少，收敛更快，通常准确率更高
- **对比**: CNN在图像分类任务上通常优于MLP

## 💡 扩展建议

1. **添加数据增强**: 在dataset.py中实现更多增强技术
2. **尝试不同架构**: 修改模型配置，尝试更深的网络
3. **超参数调优**: 使用网格搜索找到最佳参数组合
4. **学习率调度**: 在trainer.py中添加学习率衰减

---

**🎉 项目已完全就绪！开始你的MLP vs CNN对比实验吧！**