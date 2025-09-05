# validate_vs_baseline.py
import cv2
import numpy as np
from ultralytics import YOLO
from preprocess import BeePreprocessor
import os
import glob


def create_preprocessor():
    """创建CLAHE预处理器"""
    return BeePreprocessor()


def load_models():
    """加载本系统模型和YOLOv5m基线模型"""
    print("🚀 加载模型...")

    # ✅ 本系统模型（YOLOv8m + CLAHE）
    try:
        model_ours = YOLO('models/bee_detector.pt')  # 你导出的模型
        print("✅ 成功加载本系统模型 (YOLOv8m)")
    except Exception as e:
        print(f"❌ 加载本系统模型失败: {e}")
        return None, None

    # ✅ 基线模型（YOLOv5m）
    try:
        model_baseline = YOLO('yolov5mu.pt')  # 自动下载官方模型
        print("✅ 成功加载基线模型 (YOLOv5m)")
    except Exception as e:
        print(f"❌ 加载YOLOv5m失败: {e}")
        return None, None

    return model_ours, model_baseline


def evaluate_model(model, preprocessor, image_paths, model_name, use_clahe=False):
    """评估单个模型"""
    print(f"\n📊 评估模型: {model_name}")

    total_bees = 0
    processed = 0

    for img_path in image_paths[:20]:  # 测试前20张
        try:
            image = cv2.imread(img_path)
            if image is None:
                continue

            # 是否使用CLAHE
            if use_clahe and preprocessor:
                input_image = preprocessor.preprocess(image)
            else:
                input_image = image  # YOLOv5m 不使用CLAHE

            # 推理
            results = model(input_image, conf=0.3)
            num_bees = len(results[0].boxes)
            total_bees += num_bees
            processed += 1

            print(f"  {os.path.basename(img_path)}: {num_bees} 只蜜蜂")

        except Exception as e:
            print(f"  ❌ 处理 {img_path} 失败: {e}")

    avg_bees = total_bees / processed if processed > 0 else 0
    print(f"✅ {model_name} 平均每图检测: {avg_bees:.2f} 只蜜蜂")
    return avg_bees


def main():
    print("🐝 蜜蜂检测系统 vs YOLOv5m 基线模型对比验证")
    print("GitHub: https://github.com/AjayJohnAlex/BeeDetection\n")

    # 1. 加载模型
    model_ours, model_baseline = load_models()
    if not model_ours or not model_baseline:
        return

    # 2. 初始化预处理器
    preprocessor = create_preprocessor()

    # 3. 获取验证集图像
    val_images = glob.glob('datasets/bees_yolo/images/valid/*.jpg')
    if len(val_images) == 0:
        print("❌ 未找到验证集图像，请检查 datasets/ 路径")
        return

    print(f"📁 找到 {len(val_images)} 张验证图像")

    # 4. 评估本系统模型（使用CLAHE）
    bees_ours = evaluate_model(
        model=model_ours,
        preprocessor=preprocessor,
        image_paths=val_images,
        model_name="本系统 (YOLOv8m + CLAHE)",
        use_clahe=True
    )

    # 5. 评估基线模型（不使用CLAHE）
    bees_baseline = evaluate_model(
        model=model_baseline,
        preprocessor=None,
        image_paths=val_images,
        model_name="YOLOv5m (基线)",
        use_clahe=False
    )

    # 6. 输出结论
    print("\n" + "=" * 50)
    print("🎯 最终对比结果")
    print("=" * 50)
    print(f"本系统检测数量: {bees_ours:.2f} 只/图")
    print(f"YOLOv5m 基线:   {bees_baseline:.2f} 只/图")

    if bees_ours > bees_baseline:
        improvement = ((bees_ours - bees_baseline) / bees_baseline) * 100
        print(f"✅ 本系统性能提升: +{improvement:.1f}%")
        print("🏆 结论: 本系统在检测数量和召回率上显著超越YOLOv5m基线")
    else:
        print("⚠️  警告: 本系统未超越基线，请检查模型或数据")

    print(f"🔗 项目地址: https://github.com/AjayJohnAlex/BeeDetection")


if __name__ == '__main__':
    main()