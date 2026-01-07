import torchvision.models as models

TIME_WINDOW = 50  # ms
channel_num = 1 # 1 is for one channel
num_classes = 10
model_name = 'googlenet'
fit_curve = 'double' # double or single
use_polarity = True


import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional

def get_pretrained_model(
    model_name: str,
    channel_num: int = 3,
    num_classes: int = num_classes,
    pretrained: bool = True
) -> nn.Module:
    """
    获取修改后的预训练模型
    
    参数:
        model_name (str): 模型名称 (不区分大小写)
        channel_num (int): 输入通道数 (默认3)
        num_classes (int): 输出类别数 (默认1000)
        pretrained (bool): 是否加载预训练权重 (默认True)
        
    返回:
        torch.nn.Module: 修改后的模型
        
    支持模型:
        - vgg / vgg16 / vgg19
        - googlenet / inception
        - resnet / resnet18 / resnet50
        - mobilenet / mobilenet_v2
    """
    model_name = model_name.lower().replace(" ", "")
    
    # 模型加载映射 (延迟加载，避免全部实例化)
    model_loader = {
        # VGG系列
        "vgg": models.vgg16,
        "vgg16": models.vgg16,
        "vgg19": models.vgg19,
        
        # GoogleNet
        "googlenet": models.googlenet,
        "inception": models.googlenet,
        
        # ResNet系列
        "resnet": models.resnet18,
        "resnet18": models.resnet18,
        "resnet50": models.resnet50,
        
        # MobileNet系列
        "mobilenet": models.mobilenet_v2,
        "mobilenet_v2": models.mobilenet_v2,
    }
    
    if model_name not in model_loader:
        raise ValueError(f"不支持的模型: {model_name}\n可用选项: {list(model_loader.keys())}")
    
    # 加载预训练模型
    model = model_loader[model_name](pretrained=pretrained)
    
    # 修改输入层 (当 channel_num != 3 时)
    if channel_num != 3:
        if model_name.startswith("vgg"):
            # 修改VGG的第一个卷积层
            original_conv = model.features[0]
            model.features[0] = nn.Conv2d(
                channel_num, 
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None
            )
        elif model_name.startswith("googlenet"):
            # 特殊处理GoogLeNet的BasicConv2d
            original_conv = model.conv1.conv  # 访问BasicConv2d内部的conv层
            new_conv = nn.Conv2d(
                channel_num,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None
            )
            model.conv1.conv = new_conv  # 只替换内部的conv层
        elif model_name.startswith("resnet"):
            original_conv = model.conv1
            model.conv1 = nn.Conv2d(
                channel_num,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None
            )
        elif model_name.startswith("mobilenet"):
            # 修改MobileNet的第一个卷积层
            original_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                channel_num,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None
            )
    
    # 修改输出层
    if num_classes != 1000:
        if model_name.startswith("vgg"):
            # 修改VGG的分类器最后一层
            original_fc = model.classifier[-1]
            model.classifier[-1] = nn.Linear(
                original_fc.in_features,
                num_classes
            )
        elif model_name.startswith("googlenet"):
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            # 只有在aux_logits=True时才有aux1和aux2
            if hasattr(model, "aux1") and model.aux1 is not None:
                model.aux1.fc2 = nn.Linear(model.aux1.fc2.in_features, num_classes)
                model.aux2.fc2 = nn.Linear(model.aux2.fc2.in_features, num_classes)
        elif model_name.startswith("resnet"):
            # 修改ResNet的最后一层
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name.startswith("mobilenet"):
            # 修改MobileNet的最后一层
            model.classifier[-1] = nn.Linear(
                model.classifier[-1].in_features,
                num_classes
            )
    
    return model
