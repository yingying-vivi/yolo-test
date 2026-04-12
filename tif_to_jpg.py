# tif_to_jpg.py
from PIL import Image
import os

def convert_tif_to_jpg(src_folder, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    for filename in os.listdir(src_folder):
        if filename.endswith(".tif") or filename.endswith(".tiff"):
            img_path = os.path.join(src_folder, filename)
            img = Image.open(img_path).convert("RGB")
            jpg_name = filename.replace(".tif", ".jpg").replace(".tiff", ".jpg")
            img.save(os.path.join(dst_folder, jpg_name), "JPEG")
            print(f"Converted: {filename} -> {jpg_name}")

# 设置路径
convert_tif_to_jpg("/home/root123/data/Fine-Grained Farmland Dataset/test/img", "datasets/fgfd_yolo/images/test")
# test
