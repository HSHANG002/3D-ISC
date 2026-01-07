"""
LSTM-Conv模型：用于处理DVS事件数据的时序特征
结合了卷积神经网络的空间特征提取能力和LSTM的时序建模能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    """
    卷积LSTM单元
    将传统LSTM的全连接操作替换为卷积操作，可以更好地处理空间结构
    """
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        
        # 输入门、遗忘门、细胞门、输出门的卷积层
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,  # i, f, g, o 四个门
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )
        
    def forward(self, x, h_prev, c_prev):
        """
        x: 当前时刻输入 [batch, input_channels, height, width]
        h_prev: 前一时刻隐状态 [batch, hidden_channels, height, width]
        c_prev: 前一时刻细胞状态 [batch, hidden_channels, height, width]
        """
        # 拼接输入和前一时刻的隐状态
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv(combined)
        
        # 分割成四个门
        i, f, g, o = torch.split(gates, self.hidden_channels, dim=1)
        
        # 计算门控信号
        input_gate = torch.sigmoid(i)
        forget_gate = torch.sigmoid(f)
        cell_gate = torch.tanh(g)
        output_gate = torch.sigmoid(o)
        
        # 更新细胞状态和隐状态
        c_cur = forget_gate * c_prev + input_gate * cell_gate
        h_cur = output_gate * torch.tanh(c_cur)
        
        return h_cur, c_cur


class LSTMConvNet(nn.Module):
    def __init__(self, num_classes=10, input_channels=1, lstm_hidden_channels=64, 
                 num_lstm_layers=2, dropout=0.5):
        super(LSTMConvNet, self).__init__()
        
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.lstm_hidden_channels = lstm_hidden_channels
        self.num_lstm_layers = num_lstm_layers
        
        # 空间特征提取器 (CNN部分) - 改进版
        self.spatial_encoder = nn.Sequential(
            # 第一层：128x128 -> 64x64
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),  # 额外的卷积层
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64
            
            # 第二层：64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),  # 额外的卷积层
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32
            
            # 第三层：32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),  # 额外的卷积层
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16
        )
        
        # ConvLSTM层
        self.convlstm_cells = nn.ModuleList()
        for i in range(num_lstm_layers):
            input_ch = 128 if i == 0 else lstm_hidden_channels
            self.convlstm_cells.append(
                ConvLSTMCell(input_ch, lstm_hidden_channels, kernel_size=3)
            )
        
        # 添加LayerNorm以提高稳定性
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm([lstm_hidden_channels, 16, 16]) 
            for _ in range(num_lstm_layers)
        ])
        
        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类器 - 改进版
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_channels, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),  # 添加BatchNorm
            nn.Dropout(dropout / 2),  # 较小的dropout
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes)
        )
        
        # 权重初始化
        self._initialize_weights()
        
    def _initialize_weights(self):
        """改进的权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, x):
        """
        前向传播
        x: [batch, time_steps, channels, height, width]
        """
        batch_size, time_steps, channels, height, width = x.size()
        
        # 提取每个时间步的空间特征
        spatial_features = []
        for t in range(time_steps):
            frame = x[:, t, :, :, :]  # [batch, channels, height, width]
            features = self.spatial_encoder(frame)  # [batch, 128, 16, 16]
            spatial_features.append(features)
        
        # 通过ConvLSTM处理时序信息
        # 初始化隐状态和细胞状态
        feature_h, feature_w = spatial_features[0].size(2), spatial_features[0].size(3)
        states = []
        for _ in range(self.num_lstm_layers):
            h = torch.zeros(batch_size, self.lstm_hidden_channels, feature_h, feature_w).to(x.device)
            c = torch.zeros(batch_size, self.lstm_hidden_channels, feature_h, feature_w).to(x.device)
            states.append((h, c))
        
        # 逐时间步处理
        for t in range(time_steps):
            x_t = spatial_features[t]
            for layer_idx, cell in enumerate(self.convlstm_cells):
                h, c = states[layer_idx]
                h, c = cell(x_t, h, c)
                # 应用LayerNorm提高稳定性
                h = self.layer_norms[layer_idx](h)
                states[layer_idx] = (h, c)
                x_t = h  # 下一层的输入
        
        # 使用最后一个时间步的隐状态进行分类
        final_hidden = states[-1][0]  # [batch, lstm_hidden_channels, 16, 16]
        
        # 全局平均池化
        pooled = self.global_avg_pool(final_hidden)  # [batch, lstm_hidden_channels, 1, 1]
        pooled = pooled.view(batch_size, -1)  # [batch, lstm_hidden_channels]
        
        # 分类
        output = self.classifier(pooled)  # [batch, num_classes]
        
        return output


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试ConvLSTM模型
    print("测试ConvLSTM模型...")
    model1 = LSTMConvNet(num_classes=10, input_channels=1).to(device)
    x = torch.randn(4, 10, 1, 128, 128).to(device)  # [batch=4, time_steps=10, channels=1, H=128, W=128]
    output1 = model1(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output1.shape}")
    print(f"参数量: {sum(p.numel() for p in model1.parameters()) / 1e6:.2f}M\n")
    
    # 测试简化版LSTM-Conv模型
    print("测试SimpleLSTMConv模型...")
    model2 = SimpleLSTMConvNet(num_classes=10, input_channels=1).to(device)
    output2 = model2(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output2.shape}")
    print(f"参数量: {sum(p.numel() for p in model2.parameters()) / 1e6:.2f}M")


