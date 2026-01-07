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
import os, glob
import numpy as np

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


# def test(model, test_loader, criterion, device): # 这个test版本读取的是之前把所有处理后的图都连成一个的npy文件
#     model.eval()  # 设置为评估模式
#     correct = 0
#     total = 0
#     running_loss = 0.0
#     with torch.no_grad():
#         for images, labels in test_loader:
#             images, labels = images.to(device), labels.to(device)
#             images = preprocess_images(images)

#             # 前向传播
#             outputs = model(images)
#             loss = criterion(outputs, labels.squeeze(1).to(torch.long))
#             running_loss += loss.item()

#             # 计算准确率
#             _, predicted = torch.max(outputs, 1)
#             total += labels.size(0)
#             correct += (predicted == labels.squeeze(1)).sum().item()

#     accuracy = 100 * correct / total
#     return running_loss / len(test_loader), accuracy


def test(model, test_dir, device, criterion, batch_size=128):
    """
    用与 majority_vote 相同的方式读取 test_dir，
    但不做多数投票，直接按“图片”为单位统计准确率。
    每个 xxx.npy 里的所有帧都用同一个 label。
    """
    model.eval()
    files = sorted(glob.glob(os.path.join(test_dir, "**", "*.npy"), recursive=True))
    bases = [p for p in files if not p.endswith("_label.npy")]

    running_loss = 0.0
    total = 0        # 图片数
    correct = 0

    with torch.no_grad():
        for img_path in bases:
            label_path = img_path[:-4] + "_label.npy"
            if not os.path.exists(label_path):
                logging.warning(f"缺少标签：{label_path}，跳过")
                continue

            label = _read_label_from_pair(label_path)

            arr = np.load(img_path, allow_pickle=True)
            # 兼容 dict 情况
            if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
                arr = arr.item()
            if isinstance(arr, dict):
                arr = arr.get("images", arr.get("data", arr.get("x", None)))
                if arr is None:
                    raise ValueError(f"{img_path} 未找到images字段")

            t = torch.tensor(arr, dtype=torch.float32)
            t = _ensure_nchw(t, channel_num).to(device)

            # 这一步和你原来的一样：分 batch 推理
            for i in range(0, t.size(0), batch_size):
                batch = preprocess_images(t[i:i+batch_size])

                logits = model(batch)
                # 这一批里的标签都相同
                labels_b = torch.full((logits.size(0),), label, dtype=torch.long, device=device)

                loss_b = criterion(logits, labels_b)
                running_loss += loss_b.item() * logits.size(0)

                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels_b).sum().item()
                total += logits.size(0)

    avg_loss = running_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc

###########################################多数投票#########################################
def _ensure_nchw(t: torch.Tensor, channel_num: int) -> torch.Tensor:
    # 兼容 (H,W) / (C,H,W) / (K,H,W) / (K,C,H,W) / (K,H,W,C)
    if t.ndim == 2:                       # (H,W) -> (1,1,H,W)
        if channel_num != 1: raise ValueError("单图(H,W)仅支持单通道")
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[0] == channel_num:     # (C,H,W) -> (1,C,H,W)
            t = t.unsqueeze(0)
        else:                              # (K,H,W) -> (K,1,H,W)
            if channel_num != 1: raise ValueError("输入为(K,H,W)但需要多通道")
            t = t.unsqueeze(1)
    elif t.ndim == 4:
        if t.shape[1] == channel_num:     # (K,C,H,W)
            pass
        elif t.shape[-1] == channel_num:  # (K,H,W,C) -> (K,C,H,W)
            t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"无法确定通道维度: {tuple(t.shape)} 需要{channel_num}")
    else:
        raise ValueError(f"不支持的维度: {t.ndim}")
    return t

def _read_label_from_pair(label_path: str) -> int:
    lab = np.load(label_path, allow_pickle=True)
    # 兼容 numpy 标量 / (1,) / 任意可展平
    if isinstance(lab, np.ndarray) and lab.shape == ():
        lab = lab.item()
    lab = np.array(lab).reshape(-1)
    return int(lab[0])

def test_majority_vote(model, test_dir, device, criterion, batch_size=128):
    """
    test_dir 里每个 xxx.npy 搭配 xxx_label.npy。
    对每个 xxx.npy 内的所有图片做多数投票，得到一条预测；以“组”为单位统计准确率。
    """
    model.eval()
    files = sorted(glob.glob(os.path.join(test_dir, "**", "*.npy"), recursive=True))
    bases = [p for p in files if not p.endswith("_label.npy")]

    running_loss, n_images = 0.0, 0
    group_correct, group_total = 0, 0
    
    with torch.no_grad():
        for img_path in bases:
            label_path = img_path[:-4] + "_label.npy"
            if not os.path.exists(label_path):
                logging.warning(f"缺少标签：{label_path}，跳过")
                continue
            label = _read_label_from_pair(label_path)

            arr = np.load(img_path, allow_pickle=True)
            # 若有人把 dict 存进来了也兼容一下
            if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
                arr = arr.item()
            if isinstance(arr, dict):
                arr = arr.get("images", arr.get("data", arr.get("x", None)))
                if arr is None: raise ValueError(f"{img_path} 未找到images字段")

            t = torch.tensor(arr, dtype=torch.float32)
            t = _ensure_nchw(t, channel_num).to(device)

            preds = []
            for i in range(0, t.size(0), batch_size):
                batch = preprocess_images(t[i:i+batch_size])
                logits = model(batch)
                # 图片级 loss（仅作参考）
                labels_b = torch.full((logits.size(0),), label, dtype=torch.long, device=device)
                loss_b = criterion(logits, labels_b)
                running_loss += loss_b.item() * logits.size(0)
                n_images += logits.size(0)

                preds.append(torch.argmax(logits, dim=1).detach().cpu().numpy())
            preds = np.concatenate(preds, axis=0)

            vals, cnts = np.unique(preds, return_counts=True)
            voted = int(vals[np.argmax(cnts)])  # 众数

            group_correct += int(voted == label)
            group_total += 1

    avg_loss = running_loss / max(1, n_images)
    acc = 100.0 * group_correct / max(1, group_total)
    return avg_loss, acc
#############################################################################################


def preprocess_images(images):
    return F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)


if __name__ == '__main__':

    prefix = 'doublefit_majorvolting_'
    logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                        level=logging.DEBUG,
                        filename=f'{prefix}{model_name}_train logging-1.log',
                        filemode='a')
    
    # ########################################训练+推理###############################################

    # # model = models.googlenet(pretrained=True)
    # model = get_pretrained_model(model_name, channel_num, num_classes, pretrained = True)
    # # model.conv1 = nn.Conv2d(channel_num, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # # model.fc = nn.Linear(1024, 10)
    # model.transform_input = False

    # # 创建训练集和测试集
    # import numpy as np
    
    # x_train = np.load(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/train_dataset/doublefit_train_inputs-50.npy')
    # y_train = np.load(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/train_dataset/doublefit_train_outputs-50.npy')
    # # x_test = np.load(f'{prefix}test_inputs-{TIME_WINDOW}.npy')
    # # y_test = np.load(f'{prefix}test_outputs-{TIME_WINDOW}.npy')

    # # quantized_x_train = (np.floor(x_train * 255) / 255).astype(np.float32)
    # # quantized_x_test = (np.floor(x_test * 255) / 255).astype(np.float32)
    # # quantized_x_train = np.where(quantized_x_train == 0, quantized_x_train + 0.2, quantized_x_train)
    # # quantized_x_test = np.where(quantized_x_test == 0, quantized_x_test + 0.2, quantized_x_test)
    # print(x_train.shape)
    # # print(x_test.shape)
    # # raise ValueError

    # train_dataset = CustomDataset(x_train, y_train)
    # # test_dataset = CustomDataset(x_test, y_test)

    # # transform = transforms.Compose([
    # #     transforms.RandomRotation(degrees=90),
    # # ])
    # # augment_dataset = CustomDataset(x_train, y_train, transform=transform)
    # # combined_dataset = ConcatDataset([train_dataset, augment_dataset])

    # train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    # # test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # logging.info(x_train.shape)
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # # 初始化模型（适配单通道）
    # # model = SimpleCNN(num_classes=11).to(device)

    # model = model.to(device)

    # # 定义损失函数和优化器
    # criterion = nn.CrossEntropyLoss()
    # optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    # # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)

    # test_dir = '/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/test_dataset/'   # 你的处理后测试数据所在目录
    # num_epochs = 10
    # best_accuracy = 0
    # for epoch in range(num_epochs):
    #     train_loss = train(model, train_loader, criterion, optimizer, device)
    #     # test_loss, test_accuracy = test(model, test_loader, criterion, device)
    #     test_loss, test_accuracy = test_majority_vote(model, test_dir, device, criterion, batch_size=128)

    #     if test_accuracy > best_accuracy:
    #         torch.save(model, f'{prefix}{model_name}_net.pth')
    #         best_accuracy = test_accuracy
    #     logging.info(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, "
    #           f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")



    ############################## 下面只是训练 没有推理 ######################################

    model = get_pretrained_model(model_name, channel_num, num_classes, pretrained=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # 直接加载已经训练好的权重（注意路径跟名字要对上）
    model = torch.load(f'{prefix}{model_name}_net.pth', weights_only=False)
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    test_dir = '/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/test_dataset'

    # ====== 只推理，不训练 ======

    # test_loss, test_accuracy = test_majority_vote(
    #     model, test_dir, device, criterion, batch_size=128
    # )

    test_loss, test_accuracy = test(
        model, test_dir, device, criterion, batch_size=128
    )

    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
    logging.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")