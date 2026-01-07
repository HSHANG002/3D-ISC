import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset, DataLoader
import torchvision.models as models
import torch.nn.functional as F
import torchvision.transforms as transforms
import logging
from global_defines import *

class CustomDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 获取单个样本数据和标签
        image = self.data[idx]
        label = self.labels[idx]
        # 将 NumPy 数组转换为 PyTorch 张量
        if (channel_num == 1):
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)  # 添加通道维度 (1, 128, 128)
        else:
            image = torch.tensor(image, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        if self.transform:
            image = self.transform(image)
        return image, label


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # 第一层卷积 + 最大池化
        self.conv1 = nn.Conv2d(channel_num, 32, kernel_size=3, padding=1)  # 输入通道改为1（单通道灰度图）
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 第二层卷积 + 最大池化
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 全连接层
        self.fc1 = nn.Linear(64 * 32 * 32, 128)  # 128x128 输入经过两次池化变为 32x32
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))  # 第一层卷积 + ReLU
        x = self.pool1(x)  # 第一层池化
        x = F.relu(self.conv2(x))  # 第二层卷积 + ReLU
        x = self.pool2(x)  # 第二层池化

        x = x.view(x.size(0), -1)  # 展平为 1D 张量
        x = F.relu(self.fc1(x))  # 第一层全连接 + ReLU
        x = self.fc2(x)  # 输出层
        return x


def train(model, train_loader, criterion, optimizer, device):
    model.train()  # 设置为训练模式
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        # print("------------------",images.shape)
        images = preprocess_images(images)

        logit = model(images)
        # outputs = torch.argmax(logit, dim=1)
        loss = criterion(logit, labels.squeeze(1).to(torch.long))

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    # lr_scheduler.step()
    return running_loss / len(train_loader)


def test(model, test_loader, criterion, device):
    model.eval()  # 设置为评估模式
    correct = 0
    total = 0
    running_loss = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            images = preprocess_images(images)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels.squeeze(1).to(torch.long))
            running_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels.squeeze(1)).sum().item()

    accuracy = 100 * correct / total
    return running_loss / len(test_loader), accuracy


def preprocess_images(images):
    return F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)


if __name__ == '__main__':
    # prefix = 'wicnt_' if (channel_num == 2) else ''
    if channel_num == 2:
        prefix = 'wicnt_'
        if fit_curve == 'double':
            prefix += 'doublefit_'
        else: # fit_curve == 'single'
            prefix += 'singlefit_'
    else:  # channel_num == 1
        prefix = ''
        if fit_curve == 'double':
            prefix += 'doublefit_'
        else: # fit_curve == 'single'
            prefix += 'singlefit_'

    if use_polarity == True:
        save_suffix = '_two_p'
    elif use_polarity == False:
        save_suffix = '_one_p'  # default is single fit

    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename=f'{prefix}{model_name}train logging-1{save_suffix}.log',
                        filemode='a')

    # model = models.googlenet(pretrained=True)
    model = get_pretrained_model(model_name, channel_num, num_classes, pretrained = True)
    # model.conv1 = nn.Conv2d(channel_num, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # model.fc = nn.Linear(1024, 10)
    model.transform_input = False

    # 创建训练集和测试集
    import numpy as np
    
    x_train = np.load(f'train_{prefix}inputs-{TIME_WINDOW}{save_suffix}.npy')
    y_train = np.load(f'train_{prefix}outputs-{TIME_WINDOW}{save_suffix}.npy')
    x_test = np.load(f'test_{prefix}inputs-{TIME_WINDOW}{save_suffix}.npy')
    y_test = np.load(f'test_{prefix}outputs-{TIME_WINDOW}{save_suffix}.npy')

    quantized_x_train = (np.floor(x_train * 255) / 255).astype(np.float32)
    quantized_x_test = (np.floor(x_test * 255) / 255).astype(np.float32)
    quantized_x_train = np.where(quantized_x_train == 0, quantized_x_train + 0.2, quantized_x_train)
    quantized_x_test = np.where(quantized_x_test == 0, quantized_x_test + 0.2, quantized_x_test)
    print(x_train.shape)
    print(x_test.shape)
    # raise ValueError

    train_dataset = CustomDataset(quantized_x_train, y_train)
    test_dataset = CustomDataset(quantized_x_test, y_test)

    # transform = transforms.Compose([
    #     transforms.RandomRotation(degrees=90),
    # ])
    # augment_dataset = CustomDataset(x_train, y_train, transform=transform)
    # combined_dataset = ConcatDataset([train_dataset, augment_dataset])

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    logging.info(x_train.shape)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化模型（适配单通道）
    # model = SimpleCNN(num_classes=11).to(device)

    model = model.to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)

    num_epochs = 10
    best_accuracy = 0
    for epoch in range(num_epochs):
        train_loss = train(model, train_loader, criterion, optimizer, device)
        test_loss, test_accuracy = test(model, test_loader, criterion, device)
        if test_accuracy > best_accuracy:
            torch.save(model, f'{prefix}{model_name}_net{save_suffix}.pth')
            best_accuracy = test_accuracy
        logging.info(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, "
              f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")