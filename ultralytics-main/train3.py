import torch
import torch.nn as nn
from ultralytics import YOLO

# ---------- CBAM 定义（与之前相同）----------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        out = self.sigmoid(self.bn(out))
        return x * out

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = self.channel(x)
        x = self.spatial(x)
        return x

def insert_cbam_into_yolo11n(model, insert_after_index=10, in_channels=1024):
    """在 YOLO11n 的 C2PSA（索引10）后插入 CBAM"""
    layers = list(model.model.model.children())
    cbam = CBAM(in_channels)
    layers.insert(insert_after_index + 1, cbam)
    model.model.model = nn.Sequential(*layers)
    print(f"已在索引 {insert_after_index} 之后插入 CBAM，输入输出通道 {in_channels}")
    return model

def main():
    # 加载预训练模型
    model = YOLO('yolo11n.pt')
    # 插入 CBAM
    model = insert_cbam_into_yolo11n(model, insert_after_index=10, in_channels=1024)

    # 全程 batch=8 训练 200 轮，其他参数按论文
    model.train(
        data='F:/ultralytics-main/datasets_detect_gamma2/data.yaml',  # 请确保路径正确
        epochs=200,                # 总轮数
        imgsz=640,                # 图像尺寸
        batch=16,                  # 批量大小（全程8）
        device='cuda',
        workers=8,
        project='runs/train',
        name='yolo11n_cbam_batch8_200e2',
        exist_ok=True,
        pretrained=True,          # 已加载预训练权重
        optimizer='auto',
        verbose=True,
        lr0=0.01,                 # 初始学习率（论文值）
        weight_decay=0.0005,      # 权重衰减（论文值）
        mosaic=1.0,               # 马赛克数据增强
        # 可选：关闭自动 mosaic 衰减（默认 close_mosaic=10，最后10轮关闭，可保留）
        # close_mosaic=0,         # 如需全程开启可设0，但一般最后关掉有助于精调
    )
    print("训练完成！最佳模型保存在:", model.trainer.best)

if __name__ == '__main__':
    main()