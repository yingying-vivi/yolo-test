# 精细化农田分割项目

基于 Ultralytics YOLO 的精细化农田地块图像分割项目。

## 项目概述

本项目使用 YOLO11 实例分割模型对农田地块进行精确分割，可将遥感图像中的农田区域自动识别并提取边界矢量数据。

## 目录结构

```
.
├── mask_png_to_yolo_txt.py    # Mask PNG 转 YOLO 标签格式
├── predict_and_shp.py         # 预测并导出 Shapefile 矢量数据
├── tif_to_jpg.py              # TIF 图像转 JPG 格式
├── yolo11n.pt                 # YOLO11nano 预训练模型
├── yolo11s.pt                 # YOLO11small 预训练模型
├── yolo26n.pt                 # YOLO26nano 预训练模型
├── yolo26s.pt                 # YOLO26small 预训练模型
├── runs/                      # 训练运行结果
├── datasets/                  # 数据集目录
└── val_pred_masks/           # 验证集预测掩码

```

## 数据集格式

项目使用 YOLO 分割格式，数据集结构如下：

```
datasets/fgfd_yolo/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

标签文件为 `.txt` 格式，每行包含类别 ID 和归一化的多边形顶点坐标。

## 工具脚本

### 1. TIF 转 JPG
```python
python tif_to_jpg.py
```

### 2. Mask 转 YOLO 标签
```python
python mask_png_to_yolo_txt.py
```

### 3. 预测并导出 Shapefile
```python
python predict_and_shp.py
```

## 训练模型

```python
from ultralytics import YOLO

model = YOLO("yolo11s-seg/yolo11s-seg.pt")
model.train(
    data="datasets/fgfd_yolo.yaml",
    epochs=100,
    imgsz=640,
    device=0
)
```

## 模型推理

```python
from ultralytics import YOLO

model = YOLO("runs/segment/train/weights/best.pt")
results = model.predict(source="path/to/image.jpg", save=True)
```

## 依赖

- ultralytics
- opencv-python
- geopandas
- shapely
- pillow
- tqdm
- numpy

安装依赖：
```bash
pip install ultralytics opencv-python geopandas shapely pillow tqdm numpy
```
