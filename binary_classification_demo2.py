#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件说明: binary_classification_demo2.py
功能描述: 二分类问题演示 - 使用神经网络对圆形区域内外的点进行分类
目标: 训练一个简单的神经网络模型,判断二维平面上的点是在圆内(标签1)还是圆外(标签0)
（第一次会弹出原始数据窗口 ，请关闭 。第二次会弹出分类后的窗口）
模型结构:
    - 输入层: 2个特征(x和y坐标)
    - 第一隐藏层: 16个神经元 (ReLU激活)
    - 第二隐藏层: 8个神经元 (ReLU激活)
    - 输出层: 1个神经元 (Sigmoid激活,输出0-1之间的概率值)

训练过程:
    - 使用BCE(二元交叉熵)损失函数
    - 使用Adam优化器,学习率0.05
    - 训练100个epoch
    - 可视化数据分布和决策边界
"""

# 导入必要的库
import torch  # PyTorch核心库
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器模块
import matplotlib.pyplot as plt  # 绘图库

# ========== 1. 数据生成 ==========
# 生成一些随机数据用于二分类任务
n_samples = 100  # 样本数量
data = torch.randn(n_samples, 2)  # 生成100个二维数据点(特征1和特征2)
# 根据点到原点的距离判断标签:距离<1(在圆内)为1,否则为0
labels = (data[:, 0]**2 + data[:, 1]**2 < 1).float().unsqueeze(1)

# ========== 2. 数据可视化 ==========
# 可视化生成的数据分布,不同颜色代表不同类别
plt.scatter(data[:, 0], data[:, 1], c=labels.squeeze(), cmap='coolwarm')
plt.title("Generated Data")  # 图表标题
plt.xlabel("Feature 1")  # x轴标签
plt.ylabel("Feature 2")  # y轴标签
plt.show()  # 显示图表

# ========== 3. 定义神经网络模型 ==========
# 定义一个简单的前馈神经网络用于二分类
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        # 定义神经网络的各层结构(增加模型容量)
        self.fc1 = nn.Linear(2, 16)  # 第一层:输入层(2个特征)到隐藏层(16个神经元)
        self.fc2 = nn.Linear(16, 8)  # 第二层:第一隐藏层(16个神经元)到第二隐藏层(8个神经元)
        self.fc3 = nn.Linear(8, 1)   # 第三层:隐藏层(8个神经元)到输出层(1个神经元)
        self.sigmoid = nn.Sigmoid()  # Sigmoid激活函数,将输出压缩到0-1之间

    def forward(self, x):
        """前向传播函数,定义数据如何在网络中流动"""
        x = torch.relu(self.fc1(x))  # 第一隐藏层使用ReLU激活函数
        x = torch.relu(self.fc2(x))  # 第二隐藏层使用ReLU激活函数
        x = self.sigmoid(self.fc3(x))  # 输出层使用Sigmoid激活函数(二分类)
        return x

# ========== 4. 创建模型实例 ==========
# 实例化神经网络模型
model = SimpleNN()

# ========== 5. 定义损失函数和优化器 ==========
# 定义损失函数:二元交叉熵(Binary Cross Entropy),适用于二分类问题
criterion = nn.BCELoss()
# 定义优化器:Adam优化器(自适应学习率),学习率为0.05
optimizer = optim.Adam(model.parameters(), lr=0.05)

# ========== 6. 模型训练 ==========
# 训练神经网络模型
epochs = 100  # 训练轮次
for epoch in range(epochs):
    # 前向传播:计算模型输出
    outputs = model(data)  # 将数据输入模型得到预测结果
    loss = criterion(outputs, labels)  # 计算预测值与真实标签之间的损失

    # 反向传播:更新模型参数
    optimizer.zero_grad()  # 清空上一轮的梯度
    loss.backward()  # 反向传播,计算当前梯度
    optimizer.step()  # 根据梯度更新模型参数

    # 每10轮打印一次损失值,监控训练过程
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# ========== 7. 可视化决策边界 ==========
def plot_decision_boundary(model, data):
    """
    绘制模型的决策边界
    决策边界:模型将不同类别分开的分界线
    """
    # 确定绘图范围(在数据范围基础上扩展1个单位)
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
    
    # 创建网格点,用于绘制决策边界的背景
    xx, yy = torch.meshgrid(torch.arange(x_min, x_max, 0.1), 
                            torch.arange(y_min, y_max, 0.1), 
                            indexing='ij')
    
    # 将网格点转换为模型输入格式
    grid = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1)], dim=1)
    
    # 使用模型对网格点进行预测
    predictions = model(grid).detach().numpy().reshape(xx.shape)
    
    # 绘制决策边界的背景色(不同颜色代表不同的预测结果)
    plt.contourf(xx, yy, predictions, levels=[0, 0.5, 1], cmap='coolwarm', alpha=0.7)
    
    # 在决策边界上叠加原始数据点
    plt.scatter(data[:, 0], data[:, 1], c=labels.squeeze(), 
                cmap='coolwarm', edgecolors='k')
    plt.title("Decision Boundary")  # 图表标题
    plt.show()  # 显示图表

# 调用函数绘制决策边界
plot_decision_boundary(model, data)