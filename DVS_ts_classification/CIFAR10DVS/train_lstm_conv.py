"""
Train CIFAR10-DVS dataset using LSTM-Conv model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging
import os
import glob
from tqdm import tqdm
from lstm_conv_model import LSTMConvNet
from global_defines import *


class SequenceDataset(Dataset):
    """
    Temporal sequence dataset: use multiple time window frames as sequence input
    Ensure all frames in each sequence belong to the same class
    
    Optimized version:
    1. Pre-convert to tensor for faster loading
    2. Support disk caching to avoid repeated processing
    """
    def __init__(self, data, labels, seq_length=10, transform=None, cache_file=None):
        """
        Args:
            data: numpy array [num_samples, height, width] or [num_samples, channels, height, width]
                  Can be None if loading from cache
            labels: numpy array [num_samples] or [num_samples, 1]
                    Can be None if loading from cache
            seq_length: number of time steps per sample
            transform: data augmentation
            cache_file: cache file path (will try to load/save cache if specified)
        """
        self.seq_length = seq_length
        self.transform = transform
        
        # Try to load from cache
        if cache_file and os.path.exists(cache_file):
            print(f"Loading data from cache: {cache_file}")
            # PyTorch 2.6+ requires weights_only=False to load non-weight data
            cache_data = torch.load(cache_file, weights_only=False)
            self.data = cache_data['data']
            self.labels = cache_data['labels']
            self.valid_sequences = cache_data['valid_sequences']
            print(f"✅ Cache loaded successfully!")
            print(f"   Total frames: {len(self.data)}")
            print(f"   Valid sequences: {len(self.valid_sequences)}")
            return
        
        # No cache, perform preprocessing
        if data is None or labels is None:
            raise ValueError("Data and labels cannot be None when cache file doesn't exist!")
        
        print("Preprocessing data (first run will be slower)...")
        
        # Pre-convert to tensor (key optimization! avoid conversion in each __getitem__)
        if len(data.shape) == 3:  # [N, H, W]
            self.data = torch.tensor(data, dtype=torch.float32).unsqueeze(1)  # [N, 1, H, W]
        else:  # [N, C, H, W]
            self.data = torch.tensor(data, dtype=torch.float32)
        
        # Process labels: ensure 1D and convert to tensor
        if labels.ndim == 2:
            labels = labels.squeeze(1)  # [N, 1] -> [N]
        self.labels = torch.tensor(labels, dtype=torch.long)
        
        # Build valid sequence indices
        self.valid_sequences = self._build_valid_sequences()
        
        print(f"Total frames: {len(data)}")
        print(f"Valid sequences: {len(self.valid_sequences)}")
        
        # Save to cache
        if cache_file:
            print(f"Saving cache to: {cache_file}")
            os.makedirs(os.path.dirname(cache_file) if os.path.dirname(cache_file) else '.', exist_ok=True)
            torch.save({
                'data': self.data,
                'labels': self.labels,
                'valid_sequences': self.valid_sequences,
                'seq_length': seq_length
            }, cache_file)
            print(f"✅ Cache saved successfully! Will load directly next time")
        
    def _build_valid_sequences(self):
        """
        Build valid sequence starting indices
        Ensure all frames in each sequence have the same label
        """
        valid_sequences = []
        i = 0
        
        # labels is already tensor, convert back to numpy for comparison
        labels_np = self.labels.numpy()
        
        while i <= len(labels_np) - self.seq_length:
            # Get label range for current sequence
            sequence_labels = labels_np[i:i + self.seq_length]
            
            # Check if all frames in sequence have the same label
            first_label = sequence_labels[0]
            if np.all(sequence_labels == first_label):
                # All frames have same label, add this sequence
                valid_sequences.append(i)
                i += 1  # sliding window step size = 1
            else:
                # Found label change, find position of first different label
                change_idx = np.where(sequence_labels != first_label)[0][0]
                # Jump to label change position, start from new label
                i = i + change_idx
        
        return valid_sequences
        
    def __len__(self):
        return len(self.valid_sequences)
    
    def __getitem__(self, idx):
        """
        Optimized version: data is already tensor, directly slice and return for extreme speed
        """
        # Get valid sequence starting index
        start_idx = self.valid_sequences[idx]
        
        # Get consecutive seq_length frames (already tensor!)
        sequence = self.data[start_idx:start_idx + self.seq_length]  # [seq_len, C, H, W]
        
        # Use label from last frame of sequence
        label = self.labels[start_idx + self.seq_length - 1]
        
        # Apply transform to each frame if available
        if self.transform:
            transformed_sequence = []
            for t in range(self.seq_length):
                frame = self.transform(sequence[t])
                transformed_sequence.append(frame)
            sequence = torch.stack(transformed_sequence, dim=0)
        
        return sequence, label


def train_lstm_conv(model, train_loader, criterion, optimizer, device, clip_grad=1.0):
    """Train one epoch (with progress bar visualization)"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Create progress bar
    pbar = tqdm(train_loader, desc='Training', 
                ncols=120, 
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}')
    
    for sequences, labels in pbar:
        # sequences: [batch, time_steps, channels, height, width]
        sequences, labels = sequences.to(device), labels.to(device)
        # Forward pass
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (important for LSTM to prevent gradient explosion)
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar info
        current_loss = running_loss / (pbar.n + 1)
        current_acc = 100 * correct / total
        pbar.set_postfix({
            'Loss': f'{current_loss:.4f}',
            'Acc': f'{current_acc:.2f}%'
        })
    
    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def test_lstm_conv(model, test_loader, criterion, device):
    """Test model (with progress bar visualization)"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Create progress bar
    pbar = tqdm(test_loader, desc='Testing', 
                ncols=120,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}')
    
    with torch.no_grad():
        for sequences, labels in pbar:
            sequences, labels = sequences.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar info
            current_loss = running_loss / (pbar.n + 1)
            current_acc = 100 * correct / total
            pbar.set_postfix({
                'Loss': f'{current_loss:.4f}',
                'Acc': f'{current_acc:.2f}%'
            })
    
    avg_loss = running_loss / len(test_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def load_data_from_directory(data_dir):
    """
    Load all .npz files from a directory
    
    Args:
        data_dir: directory containing .npz files
        
    Returns:
        data: numpy array of all images
        labels: numpy array of all labels
    """
    print(f"Loading data from directory: {data_dir}")
    
    # Get all .npz files
    npz_files = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    print(f"Found {len(npz_files)} .npz files")
    
    if len(npz_files) == 0:
        raise ValueError(f"No .npz files found in {data_dir}")
    
    all_data = []
    all_labels = []
    
    # Load each .npz file with progress bar
    for npz_file in tqdm(npz_files, desc='Loading batches'):
        batch_data = np.load(npz_file)
        
        # Extract data and label from npz
        # Keys are 'inputs' and 'outputs' based on the actual file structure
        data = batch_data['inputs']  # Shape: [110, C, H, W]
        labels = batch_data['outputs']  # Shape: [110, 1]
        
        all_data.append(data)
        all_labels.append(labels)
    
    # Concatenate all batches
    all_data = np.concatenate(all_data, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"Loaded data shape: {all_data.shape}")
    print(f"Loaded labels shape: {all_labels.shape}")
    
    return all_data, all_labels


def save_checkpoint(epoch, model, optimizer, scheduler, bestAccuracy, prefix, checkpointDir='checkpoints'):
    """
    保存训练检查点
    
    Args:
        epoch: 当前epoch
        model: 模型
        optimizer: 优化器
        scheduler: 学习率调度器
        bestAccuracy: 当前最佳准确率
        prefix: 文件名前缀
        checkpointDir: 检查点保存目录
    """
    os.makedirs(checkpointDir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_accuracy': bestAccuracy
    }
    
    # 保存最新的检查点
    checkpointPath = os.path.join(checkpointDir, f'{prefix}lstm_conv_checkpoint_latest.pth')
    torch.save(checkpoint, checkpointPath)
    
    # 可选：每10个epoch额外保存一个副本，防止最新检查点损坏
    if (epoch + 1) % 10 == 0:
        backupPath = os.path.join(checkpointDir, f'{prefix}lstm_conv_checkpoint_epoch{epoch+1}.pth')
        torch.save(checkpoint, backupPath)
        print(f"  💾 备份检查点已保存: epoch {epoch+1}")


def load_checkpoint(model, optimizer, scheduler, prefix, checkpointDir='checkpoints'):
    """
    加载最新的训练检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        scheduler: 学习率调度器
        prefix: 文件名前缀
        checkpointDir: 检查点保存目录
    
    Returns:
        startEpoch: 继续训练的起始epoch（如果没有检查点则返回0）
        bestAccuracy: 之前的最佳准确率（如果没有检查点则返回0）
    """
    checkpointPath = os.path.join(checkpointDir, f'{prefix}lstm_conv_checkpoint_latest.pth')
    
    if os.path.exists(checkpointPath):
        print(f"\n🔄 发现检查点文件: {checkpointPath}")
        print("正在加载训练状态...")
        
        # PyTorch 2.6+ 需要 weights_only=False 来加载包含优化器状态的检查点
        checkpoint = torch.load(checkpointPath, weights_only=False)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        startEpoch = checkpoint['epoch'] + 1
        bestAccuracy = checkpoint['best_accuracy']
        
        print(f"✅ 成功加载检查点!")
        print(f"   上次训练到: Epoch {checkpoint['epoch'] + 1}")
        print(f"   最佳准确率: {bestAccuracy:.2f}%")
        print(f"   将从 Epoch {startEpoch + 1} 继续训练\n")
        
        logging.info(f"Loaded checkpoint from epoch {checkpoint['epoch'] + 1}")
        logging.info(f"Best accuracy so far: {bestAccuracy:.2f}%")
        
        return startEpoch, bestAccuracy
    else:
        print(f"\n📝 未找到检查点文件，将从头开始训练")
        print(f"   检查点将保存在: {checkpointDir}/\n")
        return 0, 0


def load_testdataset_from_dir(data_dir, prefix=''):
    x_list, y_list = [], []

    # 用 prefix 匹配数据文件
    files = sorted(glob.glob(os.path.join(data_dir, f"{prefix}*.npy")))
    data_files = [p for p in files if not p.endswith("_label.npy")]

    for data_path in data_files:
        label_path = data_path[:-4] + "_label.npy"
        if not os.path.exists(label_path):
            print(f"缺少标签：{label_path}，跳过")
            continue

        x = np.load(data_path, allow_pickle=True)  # (22, 128, 128)
        y = np.load(label_path)                    # (22, 1)

        # print('x.shape = ', x.shape)
        # print('y.shape = ', y.shape)

        x_list.append(x)
        y_list.append(y)

    # 按帧维度拼接：得到 (N_files*22, 128, 128)
    x_array = np.concatenate(x_list, axis=0)

    # 标签拼接后变成 (N_files*22, 1)，再压成 (N_files*22,)
    y_array = np.concatenate(y_list, axis=0).reshape(-1).astype(np.int64)

    return x_array, y_array


if __name__ == '__main__':

    prefix = 'doublefit_'


    log_filename = f'{prefix}lstm_conv_train_logging.log'
    logging.basicConfig(
        format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
        level=logging.DEBUG,
        filename=log_filename,
        filemode='a'
    )
    
    print(f"Log file: {log_filename}")
    logging.info("=" * 50)
    logging.info("Start training LSTM-Conv model")
    logging.info("=" * 50)
    
    # Load data
    print("Loading data...")
    
    # Generate cache file names (include key parameters to ensure regeneration when parameters change)
    seq_length = 22  # Reduce seq_length to improve training stability
    batch_size = 16  # LSTM needs more memory, reduce batch size
    cache_dir = "/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/lstm_cache"
    train_cache_file = f"{cache_dir}/{prefix}train_seq22_tw50.pt"
    test_cache_file = f"{cache_dir}/{prefix}test_seq22_tw50.pt"
    
    # Check if both cache files exist
    cache_exists = os.path.exists(train_cache_file) and os.path.exists(test_cache_file)
    
    if cache_exists:
        print(f"✓ Cache files found, skipping numpy data loading")
        print(f"  Train cache: {train_cache_file}")
        print(f"  Test cache: {test_cache_file}")
        logging.info("Cache files found, skipping numpy data loading")
        # Skip loading original numpy files, will load directly from cache
        x_train, y_train, x_test, y_test = None, None, None, None
        # quantized_x_train, quantized_x_test = None, None
    else:
        print("Cache not found, loading data from directories...")
        
        # 双通道需要解开下面的注释
        # # Define data directories based on prefix
        # if 'doublefit' in prefix:
        #     train_dir = '/gpfs1/home/hongshang4/CIFAR10DVS/Code/seperate_polarity_doublefit_train_data'
        #     test_dir = '/gpfs1/home/hongshang4/CIFAR10DVS/Code/seperate_polarity_doublefit_test_data'
        # else:
        #     # If using other prefixes, you can add corresponding directory paths here
        #     raise ValueError(f"Unknown prefix: {prefix}. Please add corresponding data directories.")

        
        # 下面是单通道的
        x_train = np.load(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/train_dataset/doublefit_train_inputs-50.npy')
        y_train = np.load(f'/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/train_dataset/doublefit_train_outputs-50.npy')
        test_dir = "/gpfs1/scratch/hongshang4/CIFAR10DVS/Code/save_processed_dataset/test_dataset"
        x_test, y_test = load_testdataset_from_dir(test_dir, prefix=prefix)
        # x_test = np.load(f'doublefit_test_inputs-50.npy')
        # y_test = np.load(f'doublefit_test_outputs-50.npy')

        # 下面是双通道的
        # Load data from directories
        # x_train, y_train = load_data_from_directory(train_dir)
        # x_test, y_test = load_data_from_directory(test_dir)
        
        print(f"Train data shape: {x_train.shape}")
        print(f"Test data shape: {x_test.shape}")
        logging.info(f"Train data shape: {x_train.shape}")
        logging.info(f"Test data shape: {x_test.shape}")
        
        # # Data preprocessing (optional)
        # quantized_x_train = (np.floor(x_train * 255) / 255).astype(np.float32)
        # quantized_x_test = (np.floor(x_test * 255) / 255).astype(np.float32)
        # quantized_x_train = np.where(quantized_x_train == 0, quantized_x_train + 0.2, quantized_x_train)
        # quantized_x_test = np.where(quantized_x_test == 0, quantized_x_test + 0.2, quantized_x_test)
    
    # Create sequence dataset
    print(f"Creating sequence dataset (seq_length={seq_length})...")
    if cache_exists:
        print(f"Using existing cache files")
    else:
        print(f"Will create cache files in: {cache_dir}/")
    train_dataset = SequenceDataset(
        x_train, y_train, 
        seq_length=seq_length,
        cache_file=train_cache_file
    )
    test_dataset = SequenceDataset(
        x_test, y_test, 
        seq_length=seq_length,
        cache_file=test_cache_file
    )
    
    # Optimize DataLoader configuration for faster loading
    print("Creating optimized DataLoader...")
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=8,              # Increase number of workers
        pin_memory=True,            # Use pinned memory for faster GPU transfer
        persistent_workers=True,    # Keep workers alive to avoid repeated creation
        prefetch_factor=4           # Each worker prefetches 4 batches
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=4,              # Fewer workers for testing
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    
    print(f"Training sequences: {len(train_dataset)}")
    print(f"Testing sequences: {len(test_dataset)}")
    logging.info(f"Sequence length: {seq_length}")
    logging.info(f"Training sequences: {len(train_dataset)}")
    logging.info(f"Testing sequences: {len(test_dataset)}")
    
    # Initialize model - Multi-GPU support
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_gpus = torch.cuda.device_count()
    print(f"Using device: {device}")
    print(f"Available GPUs: {num_gpus}")
    logging.info(f"Using device: {device}")
    logging.info(f"Available GPUs: {num_gpus}")
    
    # ConvLSTM model (more complex, preserves spatial structure)
    model = LSTMConvNet(
        num_classes=num_classes,
        input_channels=channel_num,
        lstm_hidden_channels=64,  # ConvLSTM hidden channels
        num_lstm_layers=2,        # Number of ConvLSTM layers
        dropout=0.3  # Reduce dropout from 0.5 to 0.3
    )
    
    # Multi-GPU parallel training
    if num_gpus > 1:
        print(f"Using {num_gpus} GPUs for parallel training")
        logging.info(f"Using {num_gpus} GPUs for parallel training")
        model = nn.DataParallel(model)
        # Adjust batch size to fully utilize multi-GPU
        batch_size = batch_size * num_gpus
        print(f"Adjusted batch_size to: {batch_size}")
        logging.info(f"Adjusted batch_size to: {batch_size}")
        # Recreate DataLoader (maintain optimized configuration)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
    
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    logging.info(f"Model: {model.__class__.__name__}")
    logging.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Use AdamW optimizer (better than Adam with weight decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Use CosineAnnealingWarmRestarts learning rate scheduler (better LR strategy)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # 加载检查点（如果存在）
    start_epoch, best_accuracy = load_checkpoint(model, optimizer, scheduler, prefix)
    
    # Training
    num_epochs = 30  # Increase training epochs
    patience = 15  # Increase patience
    patience_counter = 0
    clip_grad = 1.0  # Gradient clipping threshold
    
    print("\nStart training...")
    print("=" * 60)
    
    for epoch in range(start_epoch, num_epochs):
        # Train
        train_loss, train_acc = train_lstm_conv(
            model, train_loader, criterion, optimizer, device, clip_grad=clip_grad
        )
        
        # Test
        test_loss, test_acc = test_lstm_conv(model, test_loader, criterion, device)
        
        # Update learning rate (Cosine Annealing updates every epoch)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save best model
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save(model.state_dict(), f'{prefix}lstm_conv_best.pth')
            torch.save(model, f'{prefix}lstm_conv_best_full.pth')
            patience_counter = 0
            print(f"✓ Saved best model (accuracy: {test_acc:.2f}%)")
        else:
            patience_counter += 1
        
        # Print information
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | "
              f"Best: {best_accuracy:.2f}% | LR: {current_lr:.6f}")
        
        logging.info(
            f"Epoch {epoch+1}/{num_epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% - "
            f"Best: {best_accuracy:.2f}% - LR: {current_lr:.6f}"
        )
        
        # 保存检查点
        save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy, prefix)
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered! No improvement for {patience} epochs")
            logging.info(f"Early stopping triggered! No improvement for {patience} epochs")
            break
    
    print("\n" + "=" * 60)
    print(f"Training complete! Best test accuracy: {best_accuracy:.2f}%")
    print("=" * 60)
    logging.info(f"Training complete! Best test accuracy: {best_accuracy:.2f}%")

