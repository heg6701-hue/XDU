import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.data.build import build_yolo_dataset
from chamber_dataset import ChamberYOLODataset


def main():
    # ---------- 1. Monkey Patch 数据集 ----------
    original_build = build_yolo_dataset

    def custom_build_yolo_dataset(cfg, img_path, batch, data, mode='train', rect=False, stride=32):
        dataset = ChamberYOLODataset(
            data=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=mode == 'train',
            hyp=cfg,
            rect=rect,
            cache=cfg.cache,
            single_cls=cfg.single_cls,
            stride=int(stride),
            pad=0.0 if mode == 'train' else 0.5,
            prefix=f'{mode}: '
        )
        return dataset

    import ultralytics.data.build
    ultralytics.data.build.build_yolo_dataset = custom_build_yolo_dataset

    # ---------- 2. 第一阶段：修改第一层卷积 + 冻结除第一层外所有参数 ----------
    print("========== 阶段1：只训练第一层卷积的新增通道 ==========")
    model = YOLO('yolo11n.pt')
    first_conv = model.model.model[0]
    print(f"原始输入通道数: {first_conv.conv.in_channels}")

    num_chamber_classes = 4
    new_in_channels = 3 + num_chamber_classes

    new_conv = nn.Conv2d(
        in_channels=new_in_channels,
        out_channels=first_conv.conv.out_channels,
        kernel_size=first_conv.conv.kernel_size,
        stride=first_conv.conv.stride,
        padding=first_conv.conv.padding,
        bias=first_conv.conv.bias is not None
    )

    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = first_conv.conv.weight
        nn.init.xavier_normal_(new_conv.weight[:, 3:, :, :])
        if first_conv.conv.bias is not None:
            new_conv.bias = first_conv.conv.bias

    first_conv.conv = new_conv
    print(f"修改后输入通道数: {first_conv.conv.in_channels}")

    # 冻结除第一层卷积外的所有参数
    for name, param in model.model.named_parameters():
        param.requires_grad = False
    for param in first_conv.conv.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"阶段1可训练参数量: {trainable_params}")

    # 开始第一阶段训练
    model.train(
        data='F:/ultralytics-main/multitask_dataset_split/data.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        workers=8,
        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        mosaic=0.25,
        mixup=0.1,
        device='cuda',
        project='runs/chamber_train',
        name='stage1_frozen12',
        exist_ok=True,
    )

    # ---------- 3. 第二阶段：重新加载最佳模型，解冻全部参数，继续训练到 400 轮 ----------
    print("\n========== 阶段2：解冻全部参数，全局微调 ==========")

    # 重要：重新创建模型实例，加载第一阶段训练好的权重，避免内部状态残留
    stage1_best = 'runs/chamber_train/stage1_frozen/weights/best.pt'
    model2 = YOLO(stage1_best)

    # 解冻所有参数
    for param in model2.model.parameters():
        param.requires_grad = True

    trainable_params2 = sum(p.numel() for p in model2.model.parameters() if p.requires_grad)
    print(f"阶段2可训练参数量: {trainable_params2}")

    # 继续训练（epochs=400 表示总轮数，模型会从第51轮开始训练）
    model2.train(
        data='F:/ultralytics-main/multitask_dataset_split/data.yaml',
        epochs=200,
        imgsz=640,
        batch=16,  # 若显存不足改为12
        workers=4,
        optimizer='SGD',
        lr0=0.001,  # 关键：降低学习率
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=5,  # 增加预热
        mosaic=0.0,  # 关闭Mosaic
        mixup=0.0,  # 关闭MixUp
        device='cuda',
        project='runs/chamber_train',
        name='stage2_full12',
        exist_ok=True,
        resume=False,
    )


if __name__ == '__main__':
    main()