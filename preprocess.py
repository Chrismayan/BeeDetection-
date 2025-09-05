import cv2
import numpy as np

class BeePreprocessor:
    """
    蜜蜂图像预处理类
    """
    @staticmethod
    def apply_clahe(image_bgr):
        """应用CLAHE对比度增强"""
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced_lab = cv2.merge((cl, a, b))
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return enhanced_bgr

    @staticmethod
    def apply_gaussian_blur(image, kernel_size=(5, 5)):
        """应用高斯模糊去噪"""
        return cv2.GaussianBlur(image, kernel_size, 0)

    def preprocess(self, image_path_or_numpy):
        """
        完整的预处理流水线
        参数: 可以是图像路径，也可以是BGR格式的numpy数组
        返回: 预处理后的BGR图像
        """
        # 读取图像（如果是路径）
        if isinstance(image_path_or_numpy, str):
            image = cv2.imread(image_path_or_numpy)
            if image is None:
                raise ValueError(f"无法从路径读取图像: {image_path_or_numpy}")
        else:
            image = image_path_or_numpy

        # 预处理步骤
        image = self.apply_clahe(image)
        # image = self.apply_gaussian_blur(image) # 根据效果决定是否开启
        # 可以在这里添加更多预处理步骤...

        return image