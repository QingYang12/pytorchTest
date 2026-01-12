## PyTorch 图像分类 Demo - CIFAR-10 数据集
## 使用卷积神经网络(CNN)进行图像分类

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import ssl

# 解决SSL证书验证问题
ssl._create_default_https_context = ssl._create_unverified_context

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ==================== 1. 数据准备与预处理 ====================
print("\n========== 数据加载 ==========")

# 定义数据转换
transform = transforms.Compose([
    transforms.ToTensor(),  # 将PIL图像转换为Tensor
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 归一化
])

# 加载CIFAR-10训练集
print("正在加载CIFAR-10训练集...")
trainset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
trainloader = torch.utils.data.DataLoader(
    trainset,
    batch_size=4,
    shuffle=True,
    num_workers=0  # Mac上设置为0避免问题
)

# 加载CIFAR-10测试集
print("正在加载CIFAR-10测试集...")
testset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)
testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

# 定义类别名称
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
print(f"数据集包含 {len(classes)} 个类别: {classes}")
print(f"训练集大小: {len(trainset)}, 测试集大小: {len(testset)}")


# ==================== 2. 构建卷积神经网络模型 ====================
print("\n========== 构建模型 ==========")

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 卷积层1: 输入3通道(RGB), 输出6通道, 5x5卷积核
        self.conv1 = nn.Conv2d(3, 6, 5)
        # 池化层: 2x2窗口, 步长2
        self.pool = nn.MaxPool2d(2, 2)
        # 卷积层2: 输入6通道, 输出16通道, 5x5卷积核
        self.conv2 = nn.Conv2d(6, 16, 5)
        # 全连接层1: 输入16*5*5, 输出120
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        # 全连接层2: 输入120, 输出84
        self.fc2 = nn.Linear(120, 84)
        # 全连接层3: 输入84, 输出10(对应10个类别)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # 第一层卷积 + ReLU + 池化
        x = self.pool(F.relu(self.conv1(x)))
        # 第二层卷积 + ReLU + 池化
        x = self.pool(F.relu(self.conv2(x)))
        # 展平特征图
        x = x.view(-1, 16 * 5 * 5)
        # 全连接层 + ReLU
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # 输出层
        x = self.fc3(x)
        return x


# 实例化网络并移动到设备
net = Net().to(device)
print("模型结构:")
print(net)


# ==================== 3. 定义损失函数和优化器 ====================
print("\n========== 配置训练参数 ==========")

# 交叉熵损失函数
criterion = nn.CrossEntropyLoss()
# 随机梯度下降优化器
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
print("损失函数: CrossEntropyLoss")
print("优化器: SGD (lr=0.001, momentum=0.9)")


# ==================== 4. 训练模型 ====================
print("\n========== 开始训练 ==========")

num_epochs = 5  # 为了演示，只训练5个epoch

for epoch in range(num_epochs):
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        # 获取输入数据
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播
        outputs = net(inputs)
        # 计算损失
        loss = criterion(outputs, labels)
        # 反向传播
        loss.backward()
        # 更新权重
        optimizer.step()

        # 打印统计信息
        running_loss += loss.item()
        if i % 2000 == 1999:  # 每2000个mini-batch打印一次
            print(f'[Epoch {epoch + 1}, Batch {i + 1:5d}] loss: {running_loss / 2000:.3f}')
            running_loss = 0.0

print('训练完成！')


# ==================== 5. 模型评估 ====================
print("\n========== 模型评估 ==========")

# 测试集整体准确率
correct = 0
total = 0
with torch.no_grad():  # 不计算梯度
    for data in testloader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = net(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'测试集整体准确率: {100 * correct / total:.2f}%')

# 各类别准确率分析
print("\n各类别准确率:")
class_correct = list(0. for i in range(10))
class_total = list(0. for i in range(10))

with torch.no_grad():
    for data in testloader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = net(images)
        _, predicted = torch.max(outputs, 1)
        c = (predicted == labels).squeeze()
        for i in range(len(labels)):
            label = labels[i]
            class_correct[label] += c[i].item()
            class_total[label] += 1

for i in range(10):
    if class_total[i] > 0:
        print(f'{classes[i]:8s} : {100 * class_correct[i] / class_total[i]:.2f}%')


# ==================== 6. 模型保存 ====================
print("\n========== 保存模型 ==========")
PATH = './cifar_net.pth'
torch.save(net.state_dict(), PATH)
print(f'模型已保存到: {PATH}')


# ==================== 7. 模型预测示例 ====================
print("\n========== 预测示例 ==========")

# 获取一批测试图像
dataiter = iter(testloader)
images, labels = next(dataiter)
images, labels = images.to(device), labels.to(device)

# 显示真实标签
print('真实标签: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))

# 使用模型进行预测
outputs = net(images)
_, predicted = torch.max(outputs, 1)
print('预测标签: ', ' '.join(f'{classes[predicted[j]]:5s}' for j in range(4)))
