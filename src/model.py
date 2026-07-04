"""
EMA-CNN 模型定义 — 水母图像分类
包含: BaseCNN, CNNSimpleAtt, EMCNN, EMResNet
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# =========================
# 基础组件
# =========================
class ConvBlock(nn.Module):
    """CNN 基础块: Conv -> BN -> ReLU -> MaxPool"""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.block(x)


# =========================
# 普通通道注意力 (无温度)
# =========================
class SimpleAttention(nn.Module):
    """标准 SE-like 通道注意力，sigmoid 门控"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channel, channel // reduction)
        self.fc2 = nn.Linear(channel // reduction, channel)

    def forward(self, x):
        b, c, h, w = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


# =========================
# 情绪注意力 (带可学习温度)
# =========================
class EmotionAttention(nn.Module):
    """EMA 核心模块: 通道注意力 + 可学习温度 + 残差连接"""
    def __init__(self, channel, reduction=16, init_T=1.0):
        super().__init__()
        self.fc1 = nn.Linear(channel, channel // reduction)
        self.fc2 = nn.Linear(channel // reduction, channel)
        self.log_T = nn.Parameter(torch.log(torch.tensor(init_T)))  # T初始<1，注意力从弱起步

    def forward(self, x):
        b, c, h, w = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))  # 通道权重 [0,1]

        T = torch.exp(self.log_T)
        # 指数温度: T→0 均匀(安全), T→∞ 聚焦(锐利)
        att = y ** T
        att = att.view(b, c, 1, 1)
        return x + x * att  # 残差连接


# =========================
# 基准模型: 纯 CNN
# =========================
class BaseCNN(nn.Module):
    """3 层 CNN，无注意力 (Baseline)"""
    def __init__(self, num_classes=6):
        super().__init__()
        self.layer1 = ConvBlock(3, 32)
        self.layer2 = ConvBlock(32, 64)
        self.layer3 = ConvBlock(64, 128)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# =========================
# 对比模型: CNN + 普通注意力
# =========================
class CNNSimpleAtt(nn.Module):
    """3 层 CNN + 标准通道注意力"""
    def __init__(self, num_classes=6):
        super().__init__()
        self.layer1 = ConvBlock(3, 32)
        self.layer2 = ConvBlock(32, 64)
        self.layer3 = ConvBlock(64, 128)
        self.att1 = SimpleAttention(32)
        self.att2 = SimpleAttention(64)
        self.att3 = SimpleAttention(128)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.att1(self.layer1(x))
        x = self.att2(self.layer2(x))
        x = self.att3(self.layer3(x))
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# =========================
# 轻量 EMA-CNN (快速实验)
# =========================
class EMCNN(nn.Module):
    """3 层 CNN + 情绪注意力 (轻量版，32x32 输入)"""
    def __init__(self, num_classes=6):
        super().__init__()
        self.layer1 = ConvBlock(3, 32)
        self.layer2 = ConvBlock(32, 64)
        self.layer3 = ConvBlock(64, 128)
        self.att1 = EmotionAttention(32)
        self.att2 = EmotionAttention(64)
        self.att3 = EmotionAttention(128)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.att1(self.layer1(x))
        x = self.att2(self.layer2(x))
        x = self.att3(self.layer3(x))
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# =========================
# ResNet 对照组 — 无注意力
# =========================
class ResNetBaseline(nn.Module):
    """纯 ResNet-18，无注意力（与 EMResNet 同骨干公平对比）"""
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        base = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def freeze_backbone(self, freeze_layer1=True, freeze_layer2=True):
        for name, param in self.named_parameters():
            if freeze_layer1 and 'layer1' in name:
                param.requires_grad = False
            elif freeze_layer2 and 'layer2' in name:
                param.requires_grad = False


# =========================
# ResNet 对照组 — 普通注意力
# =========================
class ResNetSimpleAtt(nn.Module):
    """ResNet-18 + 普通通道注意力（无温度参数，公平对比 EMA）"""
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        base = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.att3 = SimpleAttention(256)
        self.att4 = SimpleAttention(512)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.att3(self.layer3(x))
        x = self.att4(self.layer4(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def freeze_backbone(self, freeze_layer1=True, freeze_layer2=True):
        for name, param in self.named_parameters():
            if freeze_layer1 and 'layer1' in name:
                param.requires_grad = False
            elif freeze_layer2 and 'layer2' in name:
                param.requires_grad = False


# =========================
# EMA-ResNet (主模型)
# =========================
class EMResNet(nn.Module):
    """ResNet-18 + 情绪注意力，加在 layer3/layer4 之后"""
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        base = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.att3 = EmotionAttention(256, init_T=0.5)
        self.att4 = EmotionAttention(512, init_T=0.5)

        self.avgpool = base.avgpool
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.att3(self.layer3(x))
        x = self.att4(self.layer4(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def freeze_backbone(self, freeze_layer1=True, freeze_layer2=True):
        """冻结指定的 backbone 层"""
        for name, param in self.named_parameters():
            if freeze_layer1 and 'layer1' in name:
                param.requires_grad = False
            elif freeze_layer2 and 'layer2' in name:
                param.requires_grad = False


# =========================
# 快速测试
# =========================
if __name__ == '__main__':
    print("=" * 50)
    print("测试所有模型")

    for name, model_cls, input_size in [
        ("BaseCNN", BaseCNN, 32),
        ("CNNSimpleAtt", CNNSimpleAtt, 32),
        ("EMCNN", EMCNN, 32),
        ("ResNetBaseline", ResNetBaseline, 224),
        ("ResNetSimpleAtt", ResNetSimpleAtt, 224),
        ("EMResNet", EMResNet, 224),
    ]:
        model = model_cls(num_classes=6)
        x = torch.randn(1, 3, input_size, input_size)
        out = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name:20s}  input={input_size:3d}x{input_size:3d}  "
              f"output={out.shape}  params={params:,}")

    print("All models passed")
