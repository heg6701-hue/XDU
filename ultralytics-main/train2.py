from ultralytics import YOLO
import os

# 解决多线程库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

if __name__ == '__main__':
    # 【核心修改】加载检测模型权重，而不是 .yaml 配置文件
    # 加载 .pt 权重会包含预训练特征，收敛更快，效果更好
    model = YOLO('yolo11n.pt')

    model.train(
        # 数据与路径
        data='F:/ultralytics-main/multitask_dataset_split/data.yaml',  # 必须指向 yaml 文件
        epochs=200,
        batch=16,
        imgsz=640,
        optimizer='SGD',
        lr0=0.01,  # 初始学习率
        momentum=0.937,
        weight_decay=5e-4,
        lrf=0.01,  # 最终学习率 = lr0 * lrf = 1e-4
        warmup_epochs=3,  # 预热轮数
        warmup_bias_lr=0.001,  # 预热起始学习率（YOLOv8 默认从 0 开始，该参数设为 0.001 可使起始值接近 1e-3）
        mosaic=0.25,  # 全程使用 Mosaic
        mixup=0.1,
        cos_lr=True,  # 使用余弦退火
        patience=50,  # 早停耐心值
        save=True,
        verbose=True,

        project='runs/detect',
        name='baseline',
    )