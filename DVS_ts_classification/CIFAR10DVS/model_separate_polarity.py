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
from vgg_modified import *
import numpy as np
import glob
import os
from collections import Counter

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

def test_majority_vote(model, test_loader, criterion, device, batch_size=22):
    model.eval()  # 设置为评估模式
    correct = 0
    total = 0
    running_loss = 0.0
    with torch.no_grad():
        # 用于收集预测标签和真实标签
        all_preds = []
        all_labels = []
        
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            images = preprocess_images(images)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels.squeeze(1).to(torch.long))
            running_loss += loss.item()

            # 获取每个图像的预测标签
            _, predicted = torch.max(outputs, 1)
            
            # 由于每22张图片做一次投票，我们将预测结果按22个为一组分组
            all_preds.extend(predicted.cpu().numpy())  # 收集预测标签
            all_labels.extend(labels.squeeze(1).cpu().numpy())  # 收集真实标签

        # 每22个图像做一次多数投票
        num_samples = len(all_labels)
        correct = 0
        for i in range(0, num_samples, batch_size):
            batch_preds = all_preds[i:i+batch_size]
            batch_labels = all_labels[i:i+batch_size]
            
            # 计算该批次的众数
            most_common_pred = Counter(batch_preds).most_common(1)[0][0]
            
            # 如果预测的众数与真实标签一致，则认为预测正确
            if most_common_pred == batch_labels[0]:  # 假设每批次中的标签是相同的
                correct += 1
        
        accuracy = 100 * correct / (num_samples // batch_size)
    
    return running_loss / len(test_loader), accuracy

def preprocess_images(images):
    return F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)

# 简洁版加载函数
def load_batch_data(data_dir):
    batch_files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    inputs_list = [np.load(f)['inputs'] for f in batch_files]
    outputs_list = [np.load(f)['outputs'] for f in batch_files]
    
    return np.concatenate(inputs_list, axis=0), np.concatenate(outputs_list, axis=0)
    
if __name__ == '__main__':
    channel_num = 2
    prefix = 'seperate_polarity_doublefit_'

    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename=f'{prefix}{model_name}_train logging-1.log',
                        filemode='a')
    
    # model = models.googlenet(pretrained=True)
    model = get_pretrained_model(model_name, channel_num, num_classes, pretrained = True)
    # model = vgg16_bn()
    # model.load_state_dict(torch.load('/home/hyshang/DVS_ts_classification/CIFAR10DVS/Code/vgg16_bn-6c64b313.pth'))
    # # model.conv1 = nn.Conv2d(channel_num, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # model.fc = nn.Linear(1024, 10)
    model.transform_input = False


# ##############下面的代码训练+推理#####################################################
#     x_train, y_train = load_batch_data(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/seperate_polarity_doublefit_train_data')
#     x_test, y_test = load_batch_data(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/seperate_polarity_doublefit_test_data')


#     # quantized_x_train = (np.floor(x_train * 255) / 255).astype(np.float32)
#     # quantized_x_test = (np.floor(x_test * 255) / 255).astype(np.float32)
#     # quantized_x_train = np.where(quantized_x_train == 0, quantized_x_train + 0.2, quantized_x_train)
#     # quantized_x_test = np.where(quantized_x_test == 0, quantized_x_test + 0.2, quantized_x_test)
#     print(x_train.shape)
#     print(x_test.shape)
#     # raise ValueError

#     train_dataset = CustomDataset(x_train, y_train)
#     test_dataset = CustomDataset(x_test, y_test)

#     # transform = transforms.Compose([
#     #     transforms.RandomRotation(degrees=90),
#     # ])
#     # augment_dataset = CustomDataset(x_train, y_train, transform=transform)
#     # combined_dataset = ConcatDataset([train_dataset, augment_dataset])

#     train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

#     logging.info(x_train.shape)
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     # 初始化模型（适配单通道）
#     # model = SimpleCNN(num_classes=11).to(device)

#     model = model.to(device)

#     # 定义损失函数和优化器
#     criterion = nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
#     # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)

#     num_epochs = 10
#     best_accuracy = 0
#     for epoch in range(num_epochs):
#         train_loss = train(model, train_loader, criterion, optimizer, device)
#         test_loss, test_accuracy = test_majority_vote(model, test_loader, criterion, device)
#         if test_accuracy > best_accuracy:
#             torch.save(model, f'{prefix}{model_name}_net.pth')
#             best_accuracy = test_accuracy
#         logging.info(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, "
#               f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
        





###############下面的代码只推理不训练#####################################################
    x_test, y_test = load_batch_data(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/seperate_polarity_doublefit_test_data')


    print(x_test.shape)
    # raise ValueError

    # train_dataset = CustomDataset(x_train, y_train)
    test_dataset = CustomDataset(x_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    logging.info(x_test.shape)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型的权重
    model = get_pretrained_model(model_name, channel_num, num_classes, pretrained = True)
    model = torch.load(f'{prefix}{model_name}_net.pth', weights_only=False)
    model.eval()
    model = model.to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    test_loss, test_accuracy = test(model, test_loader, criterion, device)
    logging.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")