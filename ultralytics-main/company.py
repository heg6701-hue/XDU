import os
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ==================== 配置区 ====================
# 模型路径（请根据实际修改）
CHAMBER_MODEL_PATH = 'F:/ultralytics-main/runs/classify/chamber_classifier7/weights/best.pt'
DEFECT_MODEL_PATH = 'F:/ultralytics-main/runs/chamber_train/stage2_full12/weights/best.pt'

# 缺陷类别（三类别）
DEFECT_NAMES = {0: 'carbon', 1: 'corrosion', 2: 'missing'}

# 腔室类别（四类别，顺序需与分类模型输出一致）
CHAMBER_NAMES = {0: 'blade', 1: 'combustion_chamber', 2: 'stator_vane', 3: 'turbine'}

# 腔室规则：allowed 缺陷列表 + boost 权重系数
CHAMBER_RULES = {
    'blade': {
        'allowed': ['corrosion', 'missing'],
        'boost': {'missing': 1.2, 'corrosion': 1.0}
    },
    'combustion_chamber': {
        'allowed': ['carbon', 'missing'],
        'boost': {'missing': 1.5, 'carbon': 1.3,}
    },
    'stator_vane': {
        'allowed': ['corrosion', 'missing'],
        'boost': {'missing': 1.0, 'corrosion': 0.8}
    },
    'turbine': {
        'allowed': ['corrosion', 'missing'],
        'boost': {'missing': 1.0, 'corrosion': 1.2}
    }
}

CONF_THRESH = 0.3          # 基础置信度阈值
OUTPUT_DIR = 'visual_compare'  # 输出文件夹

# ==================== 辅助函数 ====================
def load_chamber_gt(txt_path):
    """从 chamber_labels.txt 读取真实腔室标签，返回 {文件名: 腔室ID}"""
    chamber_dict = {}
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    fname = parts[0]
                    cid = int(parts[1])
                    chamber_dict[fname] = cid
    return chamber_dict

def find_label_path(image_path):
    """根据图像路径查找对应的 YOLO 标注文件"""
    img_path = Path(image_path)
    parts = list(img_path.parts)
    try:
        idx = parts.index('images')
        parts[idx] = 'labels'
        label_path = Path(*parts).with_suffix('.txt')
        if label_path.exists():
            return label_path
    except ValueError:
        pass
    fallback = img_path.with_suffix('.txt')
    return fallback if fallback.exists() else None

def load_ground_truth(image_path):
    """读取真实缺陷标签，返回缺陷类别集合和边界框列表（归一化坐标）"""
    label_path = find_label_path(image_path)
    if label_path is None:
        return set(), []

    gt_defects = set()
    gt_boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                if cls_id in DEFECT_NAMES:
                    defect_name = DEFECT_NAMES[cls_id]
                    gt_defects.add(defect_name)
                    x_center, y_center, width, height = map(float, parts[1:5])
                    gt_boxes.append((defect_name, x_center, y_center, width, height))
    return gt_defects, gt_boxes

def predict_single_image(img, defect_model, chamber_model):
    """
    对单张图像进行推理，返回：
        chamber_name, chamber_conf, final_defects, raw_detections
    raw_detections: list of (defect_name, conf, box)
    """
    # 腔室分类
    chamber_results = chamber_model(img, verbose=False)
    probs = chamber_results[0].probs
    chamber_id = probs.top1
    chamber_name = CHAMBER_NAMES.get(chamber_id, 'unknown')
    chamber_conf = probs.top1conf.item()

    # 缺陷检测
    defect_results = defect_model(img, verbose=False)
    boxes = defect_results[0].boxes
    raw_detections = []
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            defect_name = DEFECT_NAMES.get(cls_id, 'unknown')
            conf = float(box.conf[0])
            raw_detections.append((defect_name, conf, box))

    # 规则过滤
    rule = CHAMBER_RULES.get(chamber_name, {'allowed': [], 'boost': {}})
    allowed_set = set(rule['allowed'])
    boost_map = rule['boost']

    final_defects = set()
    for defect_name, conf, _ in raw_detections:
        if defect_name in allowed_set:
            boosted_conf = conf * boost_map.get(defect_name, 1.0)
            if boosted_conf >= CONF_THRESH:
                final_defects.add(defect_name)

    return chamber_name, chamber_conf, final_defects, raw_detections

def process_folder(folder_path, chamber_gt_dict):
    exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_paths = []
    for ext in exts:
        image_paths.extend(Path(folder_path).glob(f'*{ext}'))
        image_paths.extend(Path(folder_path).glob(f'*{ext.upper()}'))

    print(f"找到 {len(image_paths)} 张图片")
    if not image_paths:
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_images = 0
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for img_path in image_paths:
        print(f"\n========== 处理图片: {img_path.name} ==========")
        img = cv2.imread(str(img_path))
        if img is None:
            print("无法读取图片，跳过。")
            continue
        h, w = img.shape[:2]

        # 真实腔室标签
        gt_chamber_id = chamber_gt_dict.get(img_path.name, -1)
        gt_chamber_name = CHAMBER_NAMES.get(gt_chamber_id, 'unknown')

        # 模型预测
        chamber_name, chamber_conf, final_defects, raw_detections = predict_single_image(
            img, defect_model, chamber_model
        )

        gt_defects, gt_boxes = load_ground_truth(img_path)

        # ---------- 创建并排画布 ----------
        canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)

        # 左侧：真实标注
        left_img = img.copy()
        for defect_name, x_center, y_center, width, height in gt_boxes:
            x1 = int((x_center - width/2) * w)
            y1 = int((y_center - height/2) * h)
            x2 = int((x_center + width/2) * w)
            y2 = int((y_center + height/2) * h)
            cv2.rectangle(left_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(left_img, f"GT:{defect_name}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        cv2.putText(left_img, f"GT Chamber: {gt_chamber_name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        canvas[:, :w] = left_img

        # 右侧：预测结果
        right_img = img.copy()
        for defect_name, conf, box in raw_detections:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if defect_name in final_defects:
                color = (0, 255, 0)
                status = "Kept"
            else:
                color = (0, 0, 255)
                status = "Filtered"
            cv2.rectangle(right_img, (x1, y1), (x2, y2), color, 2)
            label = f"P:{defect_name} {conf:.2f}({status})"
            cv2.putText(right_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(right_img, f"Pred Chamber: {chamber_name} ({chamber_conf:.2f})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        canvas[:, w:] = right_img

        # 中间分隔线
        cv2.line(canvas, (w, 0), (w, h), (255, 255, 255), 2)

        # 保存对比图
        out_path = os.path.join(OUTPUT_DIR, f"{img_path.stem}_compare.jpg")
        cv2.imwrite(out_path, canvas)
        print(f"对比图已保存至: {out_path}")

        # ---------- 控制台统计 ----------
        print(f"真实腔室: {gt_chamber_name}")
        print(f"预测腔室: {chamber_name} (置信度: {chamber_conf:.2f})")
        print(f"预测缺陷: {', '.join(sorted(final_defects)) if final_defects else '无'}")

        if gt_defects is not None:
            print(f"真实缺陷: {', '.join(sorted(gt_defects)) if gt_defects else '无'}")
            tp = final_defects & gt_defects
            fp = final_defects - gt_defects
            fn = gt_defects - final_defects
            print(f"正确预测 (TP): {', '.join(sorted(tp)) if tp else '无'}")
            print(f"误检 (FP)   : {', '.join(sorted(fp)) if fp else '无'}")
            print(f"漏检 (FN)   : {', '.join(sorted(fn)) if fn else '无'}")

            total_gt += len(gt_defects)
            total_tp += len(tp)
            total_fp += len(fp)
            total_fn += len(fn)
        else:
            print("未找到标注文件，跳过统计。")

        total_images += 1
        print("-" * 50)

    # ---------- 全局统计 ----------
    print("\n========== 全局统计结果 ==========")
    print(f"处理图片总数: {total_images}")
    if total_gt > 0:
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"真实缺陷总数（类别去重）: {total_gt}")
        print(f"正确预测 (TP): {total_tp}")
        print(f"误检 (FP): {total_fp}")
        print(f"漏检 (FN): {total_fn}")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall)   : {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
    else:
        print("无标注数据，无法计算统计指标。")

# ==================== 主程序 ====================
if __name__ == '__main__':
    print("正在加载腔室分类模型...")
    chamber_model = YOLO(CHAMBER_MODEL_PATH)
    print("正在加载缺陷检测模型...")
    defect_model = YOLO(DEFECT_MODEL_PATH)
    print("模型加载完成\n")

    folder = input("请输入图片文件夹路径（例如：F:/ultralytics-main/multitask_dataset_split/test/images）: ").strip()

    # 自动查找 chamber_labels.txt（位于 images 的上一级目录）
    chamber_txt = Path(folder).parent / 'chamber_labels.txt'
    if chamber_txt.exists():
        chamber_gt_dict = load_chamber_gt(chamber_txt)
        print(f"已加载真实腔室标签: {chamber_txt}")
    else:
        chamber_gt_dict = {}
        print("未找到 chamber_labels.txt，真实腔室将显示为 'unknown'")

    process_folder(folder, chamber_gt_dict)
    print("程序执行完毕")