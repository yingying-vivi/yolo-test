import os
import cv2

def convert_mask_to_yolo(mask_path, txt_path, img_width, img_height):
    mask = cv2.imread(mask_path, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    with open(txt_path, 'w') as f:
        for cnt in contours:
            if len(cnt) < 3:
                continue  # 忽略太小的区域
            line = "0"  # 农田类的 class_id = 0
            for point in cnt.squeeze():
                x, y = point
                x_norm = x / img_width
                y_norm = y / img_height
                line += f" {x_norm:.6f} {y_norm:.6f}"
            f.write(line.strip() + "\n")

def batch_convert_masks(mask_dir, image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for mask_file in os.listdir(mask_dir):
        if not mask_file.endswith(".png"):
            continue

        # ✅ 推导图像名和标签名
        image_file = mask_file.replace("_label_", "_image_").replace(".png", ".jpg")
        image_path = os.path.join(image_dir, image_file)

        if not os.path.exists(image_path):
            print(f"[跳过] 缺少图像文件：{image_file}")
            continue

        img = cv2.imread(image_path)
        if img is None:
            print(f"[跳过] 无法读取图像：{image_path}")
            continue

        h, w = img.shape[:2]
        txt_file = mask_file.replace(".png", ".txt")
        txt_path = os.path.join(output_dir, txt_file)

        convert_mask_to_yolo(os.path.join(mask_dir, mask_file), txt_path, w, h)
        print(f"✔ 转换标签: {mask_file} → {txt_file}")

# ==== 设置路径 ====

# 测试集
batch_convert_masks(
    mask_dir="/home/root123/data/Fine-Grained Farmland Dataset/test/label",
    image_dir="datasets/fgfd_yolo/images/test",
    output_dir="/home/root123/Code/Code/ultralytics-main/datasets/fgfd_yolo/labels/test"
)

