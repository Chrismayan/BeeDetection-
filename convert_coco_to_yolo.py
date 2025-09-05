import os
import json
from PIL import Image
import shutil

# 1. 定义路径
base_dir = "datasets/archive"  # 你的原始数据路径
output_dir = "datasets/bees_yolo"  # 转换后输出路径

sets = ['train', 'valid', 'test']  # 对应原始数据的子文件夹名

# 2. 创建YOLO格式所需的文件夹
for set_name in sets:
    os.makedirs(os.path.join(output_dir, 'images', set_name), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', set_name), exist_ok=True)


# 3. 转换函数
def convert_coco_to_yolo(json_path, img_source_path, img_dest_dir, label_dest_dir):
    # 加载COCO注解文件
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 创建映射： image_id -> image_info, category_id -> category_name
    images = {img['id']: img for img in data['images']}
    categories = {cat['id']: cat for cat in data['categories']}

    # 注解按image_id分组
    annotations = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations:
            annotations[img_id] = []
        annotations[img_id].append(ann)

    # 处理每一张图片
    for img_id, img_info in images.items():
        file_name = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']

        # 图片的完整路径
        src_img_path = os.path.join(img_source_path, file_name)
        # 目标图片路径 (复制到新位置)
        dst_img_path = os.path.join(img_dest_dir, file_name)
        # 对应的标签文件路径 (.txt)
        label_file_path = os.path.join(label_dest_dir, os.path.splitext(file_name)[0] + '.txt')

        # 复制图片
        shutil.copy2(src_img_path, dst_img_path)

        # 为这张图片创建YOLO标签
        with open(label_file_path, 'w') as label_file:
            if img_id in annotations:
                for ann in annotations[img_id]:
                    # COCO格式的bbox是 [x_top_left, y_top_left, width, height]
                    x, y, w, h = ann['bbox']
                    # 转换为YOLO格式: [center_x, center_y, width, height] 并且归一化
                    center_x = (x + w / 2) / img_width
                    center_y = (y + h / 2) / img_height
                    norm_w = w / img_width
                    norm_h = h / img_height

                    # 类别ID，COCO里只有'bee'一类，所以应该是0
                    category_id = 0  # YOLO类别索引从0开始

                    # 写入标签文件: "class_id center_x center_y width height"
                    label_file.write(f"{category_id} {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}\n")


# 4. 为 train, valid, test 分别进行转换
for set_name in sets:
    print(f"Converting {set_name} set...")
    json_path = os.path.join(base_dir, set_name, '_annotations.coco.json')
    img_source_path = os.path.join(base_dir, set_name)

    img_dest_dir = os.path.join(output_dir, 'images', set_name)
    label_dest_dir = os.path.join(output_dir, 'labels', set_name)

    convert_coco_to_yolo(json_path, img_source_path, img_dest_dir, label_dest_dir)

print("Conversion complete! YOLO format dataset is ready in 'datasets/bees_yolo'")