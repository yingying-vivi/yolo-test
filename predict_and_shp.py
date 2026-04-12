import os
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from shapely.geometry import Polygon
import geopandas as gpd
from PIL import Image

# ========= 配置路径 =========
model_path = "runs/segment/train/weights/best.pt"
image_dir = "/home/root123/Code/Code/ultralytics-main/datasets/fgfd_yolo/images/val"
output_mask_dir = "val_pred_masks"
shp_output_path = "/home/root123/Code/Code/ultralytics-main/datasets/fgfd_yolo/val_results_shp"

# ========= 创建输出文件夹 =========
os.makedirs(output_mask_dir, exist_ok=True)
os.makedirs(shp_output_path, exist_ok=True)

# ========= 1. 加载模型 =========
model = YOLO(model_path)

# ========= 2. 批量预测并保存掩膜 =========
print("🔍 正在批量预测并保存 PNG 掩膜...")
image_files = [f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]

for img_file in tqdm(image_files):
    img_path = os.path.join(image_dir, img_file)
    results = model.predict(source=img_path, save=False, save_txt=False, save_conf=False, retina_masks=True, verbose=False)

    # 提取 mask，保存为 PNG 掩膜（单通道）
    for r in results:
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy()
        for i, mask in enumerate(masks):
            mask_img = (mask * 255).astype(np.uint8)
            base = os.path.splitext(img_file)[0]
            out_path = os.path.join(output_mask_dir, f"{base}_mask{i}.png")
            cv2.imwrite(out_path, mask_img)

# ========= 3. 掩膜矢量化为 Shapefile =========
print("🧭 正在将掩膜转为矢量边界（.shp）...")
shapes = []
image_refs = []

for fname in os.listdir(output_mask_dir):
    if not fname.endswith(".png"):
        continue
    mask_path = os.path.join(output_mask_dir, fname)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    # 二值化
    _, bin_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # 轮廓提取
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if len(contour) < 3:
            continue  # 忽略小目标
        polygon = Polygon(contour.squeeze())
        if not polygon.is_valid:
            continue
        shapes.append(polygon)
        image_refs.append(fname)

# 构建 GeoDataFrame
gdf = gpd.GeoDataFrame({"image": image_refs, "geometry": shapes}, crs="EPSG:4326")  # 假设 WGS84，如果有投影请修改
shp_path = os.path.join(shp_output_path, "predicted_farmland.shp")
gdf.to_file(shp_path)

print(f"✅ 成功保存 {len(gdf)} 个地块到：{shp_path}")
