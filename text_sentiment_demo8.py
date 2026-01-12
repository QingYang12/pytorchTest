## PyTorch 文本情感分析 Demo
## 使用 LSTM 模型对电影评论进行情感分类（正面/负面）

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
import re

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# ==================== 1. 准备示例数据集 ====================
print("\n========== 数据准备 ==========")

# 示例电影评论数据（正面和负面）
reviews = [
    # 正面评论 (标签: 1)
    "This movie was fantastic! I really enjoyed it.",
    "Amazing film with great acting and story.",
    "Loved every minute of it. Highly recommended!",
    "One of the best movies I have ever seen.",
    "Excellent plot and wonderful performances.",
    "Brilliant cinematography and compelling narrative.",
    "A masterpiece! Absolutely wonderful experience.",
    "Great movie, very entertaining and engaging.",
    "Superb acting and amazing visual effects.",
    "Fantastic story, loved the characters.",
    "Incredible film, worth watching multiple times.",
    "Outstanding performances by all actors.",
    "Beautiful and touching story. Loved it!",
    "Wonderful movie with great direction.",
    "Excellent entertainment, highly enjoyable.",
    
    # 负面评论 (标签: 0)
    "The film was terrible and boring.",
    "Worst movie ever. Complete waste of time.",
    "Awful acting and poor storyline.",
    "Very disappointing and tedious.",
    "Boring plot with bad acting.",
    "Terrible film, would not recommend.",
    "Horrible movie, saved by nothing.",
    "Poor script and unconvincing performances.",
    "Dreadful and uninteresting throughout.",
    "Bad direction and weak story.",
    "Disappointing movie with terrible pacing.",
    "Awful cinematography and boring plot.",
    "Waste of time, very poor quality.",
    "Bad acting and predictable story.",
    "Terrible experience, not worth watching.",
]

labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 正面
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 负面

print(f"数据集大小: {len(reviews)} 条评论")
print(f"正面评论: {sum(labels)} 条, 负面评论: {len(labels) - sum(labels)} 条")


# ==================== 2. 文本预处理 ====================
print("\n========== 文本预处理 ==========")

class Vocabulary:
    """词汇表类"""
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.word_count = Counter()
        
    def build_vocab(self, texts, max_size=5000):
        """构建词汇表"""
        for text in texts:
            words = self.tokenize(text)
            self.word_count.update(words)
        
        # 选择最常见的词汇
        most_common = self.word_count.most_common(max_size - 2)
        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        
        print(f"词汇表大小: {len(self.word2idx)}")
        
    def tokenize(self, text):
        """简单的分词函数"""
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text.split()
    
    def encode(self, text):
        """将文本转换为索引序列"""
        words = self.tokenize(text)
        return [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in words]


# 构建词汇表
vocab = Vocabulary()
vocab.build_vocab(reviews, max_size=1000)


# ==================== 3. 创建数据集类 ====================

class SentimentDataset(Dataset):
    """情感分析数据集"""
    def __init__(self, reviews, labels, vocab, max_len=50):
        self.reviews = reviews
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.reviews)
    
    def __getitem__(self, idx):
        # 编码文本
        encoded = self.vocab.encode(self.reviews[idx])
        
        # 填充或截断
        if len(encoded) < self.max_len:
            encoded = encoded + [0] * (self.max_len - len(encoded))
        else:
            encoded = encoded[:self.max_len]
        
        return {
            'text': torch.LongTensor(encoded),
            'label': torch.FloatTensor([self.labels[idx]]),
            'length': min(len(self.vocab.encode(self.reviews[idx])), self.max_len)
        }


# 创建数据集和数据加载器
dataset = SentimentDataset(reviews, labels, vocab, max_len=30)

# 分割训练集和测试集 (80/20)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

print(f"训练集大小: {len(train_dataset)}, 测试集大小: {len(test_dataset)}")


# ==================== 4. 构建 LSTM 模型 ====================
print("\n========== 构建模型 ==========")

class SentimentLSTM(nn.Module):
    """情感分析 LSTM 模型"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout=0.5):
        super(SentimentLSTM, self).__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 双向LSTM层
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        # 全连接层
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text):
        # text shape: [batch_size, seq_len]
        
        # 词嵌入
        embedded = self.dropout(self.embedding(text))
        # embedded shape: [batch_size, seq_len, embedding_dim]
        
        # LSTM
        output, (hidden, cell) = self.lstm(embedded)
        # hidden shape: [n_layers * 2, batch_size, hidden_dim]
        
        # 连接最后一层的前向和后向隐藏状态
        hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        # hidden shape: [batch_size, hidden_dim * 2]
        
        # 全连接层
        return self.fc(hidden)


# 模型参数
VOCAB_SIZE = len(vocab.word2idx)
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
OUTPUT_DIM = 1
N_LAYERS = 2
DROPOUT = 0.5

# 初始化模型
model = SentimentLSTM(
    VOCAB_SIZE,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    OUTPUT_DIM,
    N_LAYERS,
    DROPOUT
).to(device)

print("模型结构:")
print(model)
print(f"\n模型参数总量: {sum(p.numel() for p in model.parameters()):,}")


# ==================== 5. 训练配置 ====================
print("\n========== 训练配置 ==========")

# 损失函数和优化器
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("损失函数: BCEWithLogitsLoss")
print("优化器: Adam (lr=0.001)")


# ==================== 6. 训练函数 ====================

def calculate_accuracy(predictions, labels):
    """计算准确率"""
    rounded_preds = torch.round(torch.sigmoid(predictions))
    correct = (rounded_preds == labels).float()
    return correct.sum() / len(correct)


def train_epoch(model, dataloader, optimizer, criterion):
    """训练一个 epoch"""
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    
    for batch in dataloader:
        text = batch['text'].to(device)
        labels = batch['label'].to(device)
        
        # 前向传播
        predictions = model(text)
        loss = criterion(predictions, labels)
        acc = calculate_accuracy(predictions, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)


def evaluate(model, dataloader, criterion):
    """评估模型"""
    model.eval()
    epoch_loss = 0
    epoch_acc = 0
    
    with torch.no_grad():
        for batch in dataloader:
            text = batch['text'].to(device)
            labels = batch['label'].to(device)
            
            predictions = model(text)
            loss = criterion(predictions, labels)
            acc = calculate_accuracy(predictions, labels)
            
            epoch_loss += loss.item()
            epoch_acc += acc.item()
    
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)


# ==================== 7. 开始训练 ====================
print("\n========== 开始训练 ==========")

N_EPOCHS = 20

best_valid_acc = 0

for epoch in range(N_EPOCHS):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
    valid_loss, valid_acc = evaluate(model, test_loader, criterion)
    
    if valid_acc > best_valid_acc:
        best_valid_acc = valid_acc
        torch.save(model.state_dict(), 'sentiment_model.pth')
    
    print(f'Epoch {epoch+1:02d}/{N_EPOCHS}:')
    print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
    print(f'\tValid Loss: {valid_loss:.3f} | Valid Acc: {valid_acc*100:.2f}%')

print(f'\n训练完成! 最佳验证准确率: {best_valid_acc*100:.2f}%')


# ==================== 8. 预测函数 ====================
print("\n========== 预测示例 ==========")

def predict_sentiment(model, text, vocab, device):
    """预测文本情感"""
    model.eval()
    
    # 编码文本
    encoded = vocab.encode(text)
    if len(encoded) < 30:
        encoded = encoded + [0] * (30 - len(encoded))
    else:
        encoded = encoded[:30]
    
    # 转换为张量
    tensor = torch.LongTensor(encoded).unsqueeze(0).to(device)
    
    # 预测
    with torch.no_grad():
        prediction = torch.sigmoid(model(tensor))
    
    return prediction.item()


# 测试预测
test_reviews = [
    "This movie was fantastic! I really enjoyed it.",
    "The film was terrible and boring.",
    "Amazing performance by the actors.",
    "Worst movie ever. Complete waste of time.",
    "Absolutely wonderful and touching story.",
]

print("\n预测结果 (分数接近1表示正面，接近0表示负面):")
print("-" * 60)
for review in test_reviews:
    score = predict_sentiment(model, review, vocab, device)
    sentiment = "正面 😊" if score > 0.5 else "负面 😞"
    print(f"评论: {review}")
    print(f"分数: {score:.4f} | 情感: {sentiment}\n")
