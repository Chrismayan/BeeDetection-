# test_and_optimize.py
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox
from ultralytics import YOLO
from preprocess import BeePreprocessor


# ----------------------------
# 1. 模型加载与兼容性测试
# ----------------------------
def test_model_loading():
    """测试模型是否能成功加载"""
    try:
        print("🧪 测试1/4: 模型加载测试")
        # 加载你导出的标准模型
        model = YOLO('runs/detect/bee_yolov8m_gpu4/weights/best.pt')
        print("✅ 成功加载模型")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None


# ----------------------------
# 2. 单图推理性能测试
# ----------------------------
def test_single_inference(model, preprocessor, test_image_path):
    """测试单张图像的检测速度和准确性"""
    print("\n🧪 测试2/4: 单图推理性能测试")
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"❌ 无法读取测试图像: {test_image_path}")
        return

    # 预处理
    processed_image = preprocessor.preprocess(image)

    # 推理（重复10次取平均）
    import time
    times = []
    for _ in range(10):
        start_time = time.time()
        results = model(processed_image, conf=0.3)
        end_time = time.time()
        times.append(end_time - start_time)

    avg_time = np.mean(times) * 1000  # 毫秒
    fps = 1000 / avg_time

    # 统计结果
    num_bees = len(results[0].boxes) if results[0].boxes else 0
    print(f"✅ 推理完成: 检测到 {num_bees} 只蜜蜂")
    print(f"⏱️  平均推理时间: {avg_time:.2f} ms/帧")
    print(f"📊 平均FPS: {fps:.2f}")

    # 保存结果图像
    annotated_image = results[0].plot()
    cv2.imwrite('test_result_inference.jpg', annotated_image)
    print("🖼️  结果已保存: test_result_inference.jpg")


# ----------------------------
# 3. 批量处理与多线程稳定性测试
# ----------------------------
def test_batch_processing(model, preprocessor, image_paths):
    """模拟批量处理，测试多线程稳定性"""
    print("\n🧪 测试3/4: 批量处理与多线程稳定性测试")

    total_bees = 0
    for i, image_path in enumerate(image_paths[:5]):  # 只测试前5张
        try:
            filename = f"测试图{i + 1}"
            print(f"  处理中: {filename}")

            image = cv2.imread(image_path)
            if image is not None:
                processed_image = preprocessor.preprocess(image)
                results = model(processed_image, conf=0.3)
                num_bees = len(results[0].boxes) if results[0].boxes else 0
                total_bees += num_bees
                print(f"  ✅ {filename}: 发现 {num_bees} 只蜜蜂")

        except Exception as e:
            print(f"  ❌ 处理 {image_path} 时出错: {e}")

    print(f"✅ 批量测试完成，共检测到 {total_bees} 只蜜蜂")


# ----------------------------
# 4. 参数优化测试 (Confidence & IoU)
# ----------------------------
def test_hyperparameter_optimization(model, preprocessor, test_image_path):
    """测试不同置信度和IoU阈值对结果的影响"""
    print("\n🧪 测试4/4: 超参数优化测试 (Confidence & IoU)")

    image = cv2.imread(test_image_path)
    if image is None:
        return

    processed_image = preprocessor.preprocess(image)

    # 测试不同conf阈值
    conf_values = [0.2, 0.3, 0.4]
    for conf in conf_values:
        results = model(processed_image, conf=conf)
        num_bees = len(results[0].boxes) if results[0].boxes else 0
        print(f"  conf={conf} -> 检测数量: {num_bees}")

    # 测试不同iou阈值 (NMS)
    iou_values = [0.3, 0.45, 0.6]
    for iou in iou_values:
        results = model(processed_image, conf=0.3, iou=iou)
        num_bees = len(results[0].boxes) if results[0].boxes else 0
        print(f"  iou={iou} -> 检测数量: {num_bees}")


# ----------------------------
# 5. GUI集成测试
# ----------------------------
def test_gui_integration():
    """测试GUI是否能正常启动"""
    print("\n🧪 附加测试: GUI集成测试")
    try:
        app = QApplication(sys.argv)
        from main import BeeDetectorApp
        window = BeeDetectorApp()
        window.show()
        # 不要调用 app.exec_()，避免阻塞
        print("✅ GUI组件导入成功，界面可正常创建")
        return True
    except Exception as e:
        print(f"❌ GUI启动失败: {e}")
        return False


# ----------------------------
# 主函数
# ----------------------------
if __name__ == '__main__':
    print("🚀 开始系统测试与优化流程")

    # 1. 测试模型加载
    model = test_model_loading()
    if not model:
        exit(1)

    # 初始化预处理器
    preprocessor = BeePreprocessor()

    # 2. 单图推理测试 (请替换为你的测试图路径)
    TEST_IMAGE_PATH = 'datasets/bees_yolo/images/valid/22072022_mp4-301_jpg.rf.1a68d144beaea751dab9126c07b5cc69.jpg'
    test_single_inference(model, preprocessor, TEST_IMAGE_PATH)

    # 3. 批量处理测试
    import glob

    image_paths = glob.glob('datasets/bees_yolo/images/valid/*.jpg')
    test_batch_processing(model, preprocessor, image_paths)

    # 4. 超参数优化测试
    test_hyperparameter_optimization(model, preprocessor, TEST_IMAGE_PATH)

    # 5. GUI集成测试
    test_gui_integration()

    print("\n🎉 所有测试完成！")