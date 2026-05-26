# save_this_as: make_yaml.py
"""
创建正确的YAML配置文件
"""

import os
from pathlib import Path


def main():
    dataset_dir = r"F:\ultralytics-main\yolo_dataset"

    # 检查目录
    train_dir = Path(dataset_dir) / "images" / "train"
    if not train_dir.exists():
        print(f"❌ 训练目录不存在: {train_dir}")
        return

    # 统计文件数量
    train_files = list(train_dir.glob("*.*"))
    train_count = len(train_files)

    print(f"训练集图片: {train_count} 张")

    # 简单YAML内容
    yaml_content = f"""# YOLO数据集配置
path: {dataset_dir}
train: images/train
val: images/val

# 类别
nc: 9
names:
  0: bent
  1: burn_through
  2: carbon
  3: corrosion
  4: crack
  5: foreign_matter
  6: missing_coating
  7: missing_material
  8: unknown_class
"""

    yaml_path = Path(dataset_dir) / "dataset.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"✅ 创建YAML文件: {yaml_path}")

    # 显示使用命令
    print("\n📝 训练命令:")
    print(f"yolo train data={yaml_path} model=yolo11n.pt epochs=200 imgsz=640 batch=4 device=0")


if __name__ == "__main__":
    main()