import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

def analyze_labels(labels_dir):
    """扫描labels目录，返回每张图像的缺陷统计信息。"""
    info = {}
    for label_file in Path(labels_dir).glob('*.txt'):
        filename = label_file.stem
        boxes = []
        classes = set()
        class_counts = defaultdict(int)
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls = int(parts[0])
                boxes.append(cls)
                classes.add(cls)
                class_counts[cls] += 1
        info[filename] = {
            'boxes': len(boxes),
            'classes': classes,
            'class_counts': dict(class_counts)
        }
    return info

def select_subset(info, target_instances_per_class, max_boxes_per_image=2, exclude=set()):
    """
    从info中选择子集，满足每类缺陷最少实例数，优先选择框数少的图像。
    exclude: 已选中的图像集合（避免重复）
    返回: (selected_set, class_instance_count)
    """
    selected = set()
    class_count = defaultdict(int)

    # 按框数从小到大排序
    sorted_images = sorted(info.items(), key=lambda x: x[1]['boxes'])

    # 第一轮：框数≤max_boxes_per_image
    for fname, data in sorted_images:
        if fname in exclude or fname in selected:
            continue
        if data['boxes'] > max_boxes_per_image:
            continue
        useful = False
        for cls in data['classes']:
            if class_count[cls] < target_instances_per_class.get(cls, 0):
                useful = True
                break
        if useful:
            selected.add(fname)
            for cls, cnt in data['class_counts'].items():
                class_count[cls] += cnt

    # 第二轮：放宽框数限制
    for fname, data in sorted_images:
        if fname in exclude or fname in selected:
            continue
        useful = False
        for cls in data['classes']:
            if class_count[cls] < target_instances_per_class.get(cls, 0):
                useful = True
                break
        if useful:
            selected.add(fname)
            for cls, cnt in data['class_counts'].items():
                class_count[cls] += cnt

    return selected, class_count

def copy_files(selected_images, src_split_dir, dst_split_dir):
    """将选中的图像和对应标签复制到目标目录。"""
    src_img = Path(src_split_dir) / 'images'
    src_lbl = Path(src_split_dir) / 'labels'
    dst_img = Path(dst_split_dir) / 'images'
    dst_lbl = Path(dst_split_dir) / 'labels'
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    for fname in selected_images:
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            img_path = src_img / (fname + ext)
            if img_path.exists():
                shutil.copy(img_path, dst_img / img_path.name)
                break
        lbl_path = src_lbl / (fname + '.txt')
        if lbl_path.exists():
            shutil.copy(lbl_path, dst_lbl / lbl_path.name)

    chamber_txt = Path(src_split_dir) / 'chamber_labels.txt'
    if chamber_txt.exists():
        shutil.copy(chamber_txt, dst_split_dir / 'chamber_labels.txt')

def main():
    # 原始未划分数据目录（包含所有图像、标签和chamber_labels.txt）
    src_data = 'F:/graduate/multitask_dataset_merged'   # 请修改为你的实际路径
    # 输出根目录
    dst_root = 'multitask_dataset_split'

    # 1. 分析所有图像标注
    labels_dir = Path(src_data) / 'labels'
    info = analyze_labels(labels_dir)
    print(f"总图像数: {len(info)}")

    # 2. 统计全数据集各类总实例数
    total_instances = defaultdict(int)
    for data in info.values():
        for cls, cnt in data['class_counts'].items():
            total_instances[cls] += cnt
    print("\n全数据集各类实例数:")
    for cls, cnt in total_instances.items():
        print(f"  类别 {cls}: {cnt}")

    # 3. 设定验证集和测试集的目标实例数（各占总数的10%~15%）
    val_target = {}
    test_target = {}
    for cls, total in total_instances.items():
        val_tgt = max(5, int(total * 0.06))   # 验证集约12%
        test_tgt = max(5, int(total * 0.06))  # 测试集约12%
        val_target[cls] = val_tgt
        test_target[cls] = test_tgt

    print("\n验证集目标实例数:")
    for cls, tgt in val_target.items():
        print(f"  类别 {cls}: {tgt}")
    print("\n测试集目标实例数:")
    for cls, tgt in test_target.items():
        print(f"  类别 {cls}: {tgt}")

    # 4. 选择验证集（优先简单图像）
    val_selected, val_instances = select_subset(info, val_target, max_boxes_per_image=2, exclude=set())
    print(f"\n选中验证集图像数: {len(val_selected)}")
    print("验证集各类实际实例数:")
    for cls, cnt in val_instances.items():
        print(f"  类别 {cls}: {cnt}")

    # 5. 从剩余图像中选择测试集（同样优先简单图像）
    test_selected, test_instances = select_subset(info, test_target, max_boxes_per_image=2, exclude=val_selected)
    print(f"\n选中测试集图像数: {len(test_selected)}")
    print("测试集各类实际实例数:")
    for cls, cnt in test_instances.items():
        print(f"  类别 {cls}: {cnt}")

    # 6. 剩余图像作为训练集
    all_images = set(info.keys())
    train_selected = all_images - val_selected - test_selected
    print(f"\n训练集图像数: {len(train_selected)}")

    # 7. 复制文件到新目录结构
    dst_train = Path(dst_root) / 'train'
    dst_val = Path(dst_root) / 'val'
    dst_test = Path(dst_root) / 'test'

    copy_files(train_selected, src_data, dst_train)
    copy_files(val_selected, src_data, dst_val)
    copy_files(test_selected, src_data, dst_test)

    # 8. 生成 data.yaml
    yaml_content = f"""
path: {Path(dst_root).as_posix()}
train: train
val: val
test: test

names:
  0: carbon
  1: corrosion
  2: missing
"""
    with open(Path(dst_root) / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print("\n✅ 训练/验证/测试集划分完成！")
    print(f"数据集位置: {dst_root}")

if __name__ == '__main__':
    main()