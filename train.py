# train.py
from ultralytics import YOLO
import torch

def train_model():
    # 检查 GPU
    print(f"🚀 使用设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")

    # 加载预训练模型
    # model = YOLO('yolov8m.pt')  # 中等模型，适合 GPU
    model = YOLO('runs/detect/bee_yolov8m_gpu4/weights/last.pt')
    # 开始训练
    # 开始续训
    results = model.train(
        # 注意：这里不要再传 data, imgsz, batch 等基础参数
        # 它们会从上次训练的配置中自动读取
        resume=True,  # 👈 必须设置为 True
        epochs=50,  # 继续训练到总共 50 轮
        optimizer='AdamW',
        lr0=0.001,
        augment=True,
        close_mosaic=10,
        amp=False  # 保持之前设置
    )

    print("✅ 训练完成！")
    return model

if __name__ == '__main__':
    train_model()