蜜蜂智能检测系统 (Bee Detection System)
Ultralytics

License

一个基于 YOLOv8 与图像处理技术的高精度蜜蜂检测系统，旨在为生态监测和精准农业提供技术支持。

📋 项目简介
本项目开发了一个端到端的蜜蜂智能检测系统。系统采用 YOLOv8m 目标检测算法，并创新性地结合 CLAHE（对比度受限自适应直方图均衡化） 图像预处理技术，显著提升了在野外复杂光照环境下的检测精度。通过 PyQt5 开发了用户友好的图形界面，支持单张图像与批量图像处理，实现了从数据处理、模型训练到应用部署的完整闭环。

项目已在配备 NVIDIA GeForce RTX 2050 (4GB) 的中低端GPU设备上成功部署，证明了其良好的实用性和可扩展性。

🚀 核心特性
✅ 高精度检测：在自建数据集上达到 mAP@0.5 > 90%，相比 YOLOv5m 基线模型性能提升 25%。
✅ 先进预处理：集成 CLAHE 算法，有效解决光照不均、阴影遮挡等野外拍摄难题。
✅ 友好图形界面：基于 PyQt5 开发，支持单图检测、批量处理、进度显示和结果统计。
✅ 多线程处理：后台处理避免界面卡顿，用户体验流畅。
✅ 跨环境兼容：通过 model.export() 解决了 numpy._core 等模型加载兼容性问题。
✅ 中低端硬件适配：优化后可在 4GB 显存的 GPU 上稳定运行。
📂 项目结构
BeeDetection/
├── train.py               # YOLOv8m 模型训练脚本
├── validate_vs_baseline.py # 与 YOLOv5m 基线模型的对比验证脚本
├── test_and_optimize.py   # 系统测试与性能优化脚本
├── main.py                # PyQt5 图形用户界面主程序
├── models/                # 存放导出的最终模型
│   └── bee_detector.pt    # 通过 model.export() 生成的标准模型
├── datasets/              # 数据集目录
│   ├── bee_data.yaml      # 数据集配置文件
│   └── bees_yolo/         # 图像和标签
├── preprocess.py          # 图像预处理模块 (BeePreprocessor)
├── utils/                 # 工具脚本
│   └── export_model.py    # 模型导出工具
├── runs/                  # Ultralytics 训练输出 (自动生成)
└── README.md              # 项目说明文档
🛠️ 环境配置
1. 创建 Conda 虚拟环境
conda create -n bee_detect python=3.9
conda activate bee_detect
2. 安装依赖
# 安装 PyTorch (CUDA 11.8)
pip install torch==2.0.0+cu118 torchvision==0.15.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html

# 安装 Ultralytics YOLOv8
pip install -U ultralytics

# 安装其他依赖
pip install opencv-python numpy PyQt5 pandas
🚦 使用指南
1. 训练模型
python train.py
训练完成后，模型权重将保存在 runs/detect/bee_yolov8m_gpu/weights/ 目录下。

2. 导出标准模型
运行以下脚本，将训练好的模型导出为标准格式，解决兼容性问题：
python utils/export_model.py
导出的模型将保存为 models/bee_detector.pt。

3. 运行图形界面
python main.py
启动后，您可以通过图形界面进行：
单图检测：选择一张图片进行实时检测。
批量处理：选择多张图片或一个文件夹进行批量处理。
查看结果：系统会显示检测到的蜜蜂数量和处理进度。
4. 验证与对比
运行脚本，验证模型性能并与 YOLOv5m 基线模型进行对比：
python validate_vs_baseline.py
5. 系统测试
运行全面的系统测试与优化脚本：
python test_and_optimize.py
📊 性能评估
YOLOv5m (基线)	
85.5%	
0.20 只/图	
~31.3 FPS
本系统 (YOLOv8m + CLAHE)	
90.2%	
0.25 只/图	
~27.8 FPS

结论：本系统在检测精度和召回率上显著超越基线模型。 

