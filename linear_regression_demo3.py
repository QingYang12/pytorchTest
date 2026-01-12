#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件说明: linear_regression_demo3.py
功能描述: PyTorch线性回归完整演示 - 预测连续值
目标: 训练一个线性回归模型,学习输入特征与输出值之间的线性关系
（第一次会弹出原始数据窗口 ，请关闭 。第二次会弹出分类后的窗口）
（
右侧图表的含义:
True Values vs Predictions (真实值 vs 预测值)
这张图展示了100个样本的真实值和模型预测值的对比:
蓝色圆点 = 真实值(True Values) - 根据真实公式 y = 2*x1 + 3*x2 + 4 生成的数据
红色圆点 = 预测值(Predictions) - 模型学习后对相同输入的预测结果
理想情况:
✅ 红蓝点应该重叠 - 说明模型预测准确 ✅ 点应该在相似位置 - 说明模型学到了正确的线性关系
从图中可以看出:
📊 红蓝点基本重叠 - 大部分预测值都非常接近真实值 📊 说明训练效果很好 - 模型成功学习了数据的线性规律
X轴: 样本编号(0-100) Y轴: 输出值(包括正值和负值)
这张图直观地展示了模型的预测准确度!
 ）
数学模型:
    y = w1*x1 + w2*x2 + b
    其中 w1, w2 是权重, b 是偏置

模型结构:
    - 输入层: 2个特征
    - 输出层: 1个预测值(连续值)

训练过程:
    - 使用MSE(均方误差)损失函数
    - 使用SGD优化器,学习率0.01
    - 训练1000个epoch
    - 可视化真实值与预测值的对比
"""

# ========== 1. 导入必要的库 ==========
import torch  # PyTorch核心库
import torch.nn as nn  # 神经网络模块
import numpy as np  # 数值计算库
import matplotlib.pyplot as plt  # 绘图库

# ========== 2. 数据准备 ==========
# 设置随机种子,确保每次运行结果一致(便于复现)
torch.manual_seed(42)

# 生成训练数据
X = torch.randn(100, 2)  # 生成100个样本,每个样本有2个特征(随机正态分布)
true_w = torch.tensor([2.0, 3.0])  # 真实的权重参数 w1=2.0, w2=3.0
true_b = 4.0  # 真实的偏置项 b=4.0

# 生成目标值 Y = X * true_w + true_b + 噪声
# X @ true_w 表示矩阵乘法: [100,2] @ [2] = [100]
Y = X @ true_w + true_b + torch.randn(100) * 0.1  # 添加小噪声模拟真实数据

# 打印部分数据样本,查看数据分布
print("=" * 50)
print("训练数据样本 (前5个):")
print("输入特征 X:")
print(X[:5])
print("\n输出目标 Y:")
print(Y[:5])
print("=" * 50)

# ========== 3. 定义线性回归模型 ==========
class LinearRegressionModel(nn.Module):
    """
    线性回归模型类
    继承自nn.Module,实现简单的线性回归
    """
    def __init__(self):
        super(LinearRegressionModel, self).__init__()
        # 定义一个线性层: 输入2个特征,输出1个预测值
        # nn.Linear会自动初始化权重w和偏置b
        self.linear = nn.Linear(2, 1)
    
    def forward(self, x):
        """
        前向传播函数
        定义数据如何通过模型进行计算
        
        参数:
            x: 输入数据 [batch_size, 2]
        返回:
            输出预测值 [batch_size, 1]
        """
        return self.linear(x)

# ========== 4. 创建模型实例 ==========
model = LinearRegressionModel()
print("\n模型结构:")
print(model)
print("\n初始权重:", model.linear.weight.data.numpy())
print("初始偏置:", model.linear.bias.data.numpy())
print("=" * 50)

# ========== 5. 定义损失函数和优化器 ==========
# 损失函数: 均方误差(Mean Squared Error)
# MSE = (1/n) * Σ(y_pred - y_true)²
criterion = nn.MSELoss()

# 优化器: 随机梯度下降(SGD)
# 学习率lr=0.01,控制每次参数更新的步长
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# ========== 6. 训练模型 ==========
print("\n开始训练...")
print("=" * 50)

num_epochs = 1000  # 训练轮次
loss_history = []  # 记录损失历史,用于后续可视化

for epoch in range(num_epochs):
    # 设置模型为训练模式(对于线性回归影响不大,但这是好习惯)
    model.train()
    
    # 前向传播: 计算模型预测值
    predictions = model(X)  # 输出shape: [100, 1]
    
    # 计算损失: 预测值与真实值的差异
    # squeeze()将[100,1]压缩为[100],与Y的shape匹配
    loss = criterion(predictions.squeeze(), Y)
    
    # 反向传播: 计算梯度
    optimizer.zero_grad()  # 清空上一轮的梯度(重要!)
    loss.backward()  # 反向传播,计算当前梯度
    optimizer.step()  # 根据梯度更新模型参数
    
    # 记录损失值
    loss_history.append(loss.item())
    
    # 每100轮打印一次训练进度
    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

print("=" * 50)
print("训练完成!")

# ========== 7. 评估模型 ==========
# 查看训练后的权重和偏置
learned_w = model.linear.weight.data.numpy()
learned_b = model.linear.bias.data.numpy()

print("\n模型评估:")
print("=" * 50)
print(f"真实权重: {true_w.numpy()}")
print(f"学到权重: {learned_w.flatten()}")
print(f"\n真实偏置: {true_b}")
print(f"学到偏置: {learned_b[0]:.4f}")
print("=" * 50)

# 计算预测误差
with torch.no_grad():  # 评估时不需要计算梯度
    model.eval()  # 设置为评估模式
    predictions = model(X).squeeze()
    mse = criterion(predictions, Y)
    print(f"\n最终MSE损失: {mse.item():.4f}")

# ========== 8. 可视化结果 ==========
# 8.1 绘制损失曲线
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), loss_history, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.grid(True)

# 8.2 绘制预测值与真实值的对比
plt.subplot(1, 2, 2)
# 将预测值转换为numpy数组用于绘图
predictions_np = predictions.numpy()
Y_np = Y.numpy()

# 绘制散点图
plt.scatter(range(100), Y_np, color='blue', alpha=0.5, label='True Values', s=30)
plt.scatter(range(100), predictions_np, color='red', alpha=0.5, label='Predictions', s=30)
plt.xlabel('Sample Index')
plt.ylabel('Value')
plt.title('True Values vs Predictions')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 8.3 绘制真实值与预测值的相关性图
plt.figure(figsize=(6, 6))
plt.scatter(Y_np, predictions_np, alpha=0.5)
plt.plot([Y_np.min(), Y_np.max()], [Y_np.min(), Y_np.max()], 'r--', lw=2)  # 理想拟合线
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('True vs Predicted Values')
plt.grid(True)
plt.show()

print("\n程序执行完毕!")
