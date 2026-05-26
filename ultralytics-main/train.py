from ultralytics import YOLO
import multiprocessing

if __name__ == '__main__':
    # Windows 多进程兼容
    multiprocessing.freeze_support()

    model = YOLO('yolo11n-cls.pt')  # 或其他预训练模型

    model.train(
        data='F:/ultralytics-main/1.18chamber_split',
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,  # 禁用多进程，避免 RuntimeError
        name='chamber_generalized',
        # 数据增强
        hsv_h=0.03,
        hsv_s=0.8,
        hsv_v=0.6,
        degrees=15,
        translate=0.2,
        scale=0.8,
        shear=5.0,
        fliplr=0.5,
        erasing=0.5,
        # 正则化
        weight_decay=0.001,
        label_smoothing=0.1,
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        optimizer='AdamW',
    )