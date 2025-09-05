# main.py
import sys
import cv2
import numpy as np
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
                             QListWidget, QProgressBar, QTextEdit, QSplitter,
                             QGroupBox, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from ultralytics import YOLO
from preprocess import BeePreprocessor


class ProcessingThread(QThread):
    progress_signal = pyqtSignal(int, int, str)
    result_signal = pyqtSignal(np.ndarray, int, str)
    finished_signal = pyqtSignal(int, int)

    def __init__(self, model, preprocessor, image_paths):
        super().__init__()
        self.model = model
        self.preprocessor = preprocessor
        self.image_paths = image_paths
        self.is_running = True

    def run(self):
        total_bees = 0
        processed_count = 0

        for i, image_path in enumerate(self.image_paths):
            if not self.is_running:
                break

            try:
                filename = os.path.basename(image_path)
                self.progress_signal.emit(i + 1, len(self.image_paths), f"处理中: {filename}")

                image = cv2.imread(image_path)
                if image is not None:
                    processed_image = self.preprocessor.preprocess(image)
                    results = self.model(processed_image, conf=0.3, device=0 if torch.cuda.is_available() else 'cpu')
                    annotated_image = results[0].plot()

                    num_bees = len(results[0].boxes) if results[0].boxes else 0
                    total_bees += num_bees
                    processed_count += 1

                    self.result_signal.emit(annotated_image, num_bees, filename)

            except Exception as e:
                print(f"处理 {image_path} 时出错: {e}")

        self.finished_signal.emit(processed_count, total_bees)

    def stop(self):
        self.is_running = False


class BeeDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.preprocessor = BeePreprocessor()
        self.current_image = None
        self.processing_thread = None
        self.image_paths = []

        self.initUI()
        self.load_model()
        self.apply_styles()

    def initUI(self):
        self.setWindowTitle('🐝 蜜蜂智能检测系统 - GPU 加速')
        self.setGeometry(100, 100, 1400, 900)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        left_panel = QGroupBox("控制面板")
        left_panel.setMaximumWidth(300)
        control_layout = QVBoxLayout(left_panel)

        single_group = QGroupBox("单图像检测")
        single_layout = QVBoxLayout(single_group)
        self.btn_load_single = QPushButton('📷 加载单张图像')
        self.btn_load_single.clicked.connect(self.load_single_image)
        self.btn_detect = QPushButton('🔍 检测蜜蜂')
        self.btn_detect.clicked.connect(self.detect_bees)
        self.btn_detect.setEnabled(False)
        single_layout.addWidget(self.btn_load_single)
        single_layout.addWidget(self.btn_detect)

        batch_group = QGroupBox("批量检测")
        batch_layout = QVBoxLayout(batch_group)
        self.btn_load_batch = QPushButton('📂 选择多张图像')
        self.btn_load_batch.clicked.connect(self.load_multiple_images)
        self.btn_load_folder = QPushButton('🗂️ 选择文件夹')
        self.btn_load_folder.clicked.connect(self.load_folder)
        self.btn_process_batch = QPushButton('⚡ 开始批量处理')
        self.btn_process_batch.clicked.connect(self.process_batch)
        self.btn_process_batch.setEnabled(False)
        self.btn_stop = QPushButton('⏹️ 停止处理')
        self.btn_stop.clicked.connect(self.stop_processing)
        self.btn_stop.setEnabled(False)
        batch_layout.addWidget(self.btn_load_batch)
        batch_layout.addWidget(self.btn_load_folder)
        batch_layout.addWidget(self.btn_process_batch)
        batch_layout.addWidget(self.btn_stop)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(150)
        self.info_text.setReadOnly(True)

        control_layout.addWidget(single_group)
        control_layout.addWidget(batch_group)
        control_layout.addWidget(self.progress_bar)
        control_layout.addWidget(QLabel("处理信息:"))
        control_layout.addWidget(self.info_text)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.show_selected_image)
        self.image_list.setMaximumHeight(120)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #ddd; border-radius: 5px;")
        self.image_label.setText("请加载图像")
        self.image_label.setMinimumSize(600, 400)
        self.stats_label = QLabel("就绪")
        self.stats_label.setStyleSheet("background-color: #f0f0f0; padding: 10px; border-radius: 5px;")

        right_layout.addWidget(QLabel("图像列表:"))
        right_layout.addWidget(self.image_list)
        right_layout.addWidget(self.image_label)
        right_layout.addWidget(self.stats_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([300, 1100])
        main_layout.addWidget(splitter)

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #f5f5f5; }
            QGroupBox { font-weight: bold; border: 2px solid #ccc; border-radius: 8px; margin-top: 1ex; padding-top: 10px; }
            QPushButton {
                background-color: #4CAF50; border: none; color: white; padding: 10px;
                border-radius: 5px; font-weight: bold;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #cccccc; }
            QPushButton#stop { background-color: #f44336; }
            QTextEdit { border: 1px solid #ccc; border-radius: 5px; background-color: white; }
        """)

    def load_model(self):
        try:
            # ✅ 使用导出的标准模型
            self.model = YOLO('runs/detect/bee_yolov8m_gpu4/weights/best.pt')
            device = 'GPU' if torch.cuda.is_available() else 'CPU'
            self.log_message(f"✅ 模型加载成功！运行设备: {device}")
        except Exception as e:
            self.log_message(f"❌ 模型加载失败: {e}")

    def load_single_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            self.image_paths = [file_path]
            self.update_image_list()
            self.show_image(file_path)
            self.btn_detect.setEnabled(True)

    def load_multiple_images(self):
        file_paths, _ = QFileDialog.getOpenFileNames(self, "选择多张图像", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if file_paths:
            self.image_paths = file_paths
            self.update_image_list()
            self.btn_process_batch.setEnabled(True)
            self.log_message(f"✅ 已选择 {len(file_paths)} 张图像")

    def load_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if folder_path:
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
            self.image_paths = [
                os.path.join(folder_path, f) for f in os.listdir(folder_path)
                if f.lower().endswith(image_extensions)
            ]
            self.update_image_list()
            self.btn_process_batch.setEnabled(len(self.image_paths) > 0)
            self.log_message(f"✅ 从文件夹加载 {len(self.image_paths)} 张图像")

    def update_image_list(self):
        self.image_list.clear()
        for path in self.image_paths:
            self.image_list.addItem(os.path.basename(path))

    def show_selected_image(self, index):
        if 0 <= index < len(self.image_paths):
            self.show_image(self.image_paths[index])

    def show_image(self, image_path):
        image = cv2.imread(image_path)
        if image is not None:
            self.current_image = image
            self.display_image(image)
            self.stats_label.setText(f"已加载: {os.path.basename(image_path)}")

    def detect_bees(self):
        if self.current_image is None or self.model is None:
            return
        try:
            processed_image = self.preprocessor.preprocess(self.current_image)
            results = self.model(processed_image, conf=0.3, device=0 if torch.cuda.is_available() else 'cpu')
            annotated_image = results[0].plot()
            num_bees = len(results[0].boxes) if results[0].boxes else 0
            self.display_image(annotated_image)
            self.stats_label.setText(f"检测结果: 发现 {num_bees} 只蜜蜂")
            self.log_message(f"🔍 检测完成: 发现 {num_bees} 只蜜蜂")
        except Exception as e:
            self.log_message(f"❌ 检测失败: {e}")

    def process_batch(self):
        if not self.image_paths or self.model is None:
            return
        self.set_processing_ui(True)
        self.processing_thread = ProcessingThread(self.model, self.preprocessor, self.image_paths)
        self.processing_thread.progress_signal.connect(self.update_progress)
        self.processing_thread.result_signal.connect(self.handle_result)
        self.processing_thread.finished_signal.connect(self.processing_finished)
        self.processing_thread.start()

    def stop_processing(self):
        if self.processing_thread:
            self.processing_thread.stop()
            self.log_message("⏹️ 处理已停止")

    def update_progress(self, current, total, message):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.log_message(message)

    def handle_result(self, image, num_bees, filename):
        self.log_message(f"✅ {filename}: 发现 {num_bees} 只蜜蜂")

    def processing_finished(self, processed_count, total_bees):
        self.set_processing_ui(False)
        self.progress_bar.setVisible(False)
        message = f"🎉 批量处理完成！\n处理图像: {processed_count} 张\n总共发现蜜蜂: {total_bees} 只"
        self.stats_label.setText(message)
        self.log_message(message)
        QMessageBox.information(self, "处理完成", message)

    def set_processing_ui(self, processing):
        self.btn_process_batch.setEnabled(not processing)
        self.btn_stop.setEnabled(processing)
        self.progress_bar.setVisible(processing)
        if processing:
            self.progress_bar.setValue(0)

    def log_message(self, message):
        self.info_text.append(message)
        scrollbar = self.info_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def display_image(self, image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.image_label.width() - 20,
            self.image_label.height() - 20,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)


if __name__ == '__main__':
    import torch
    app = QApplication(sys.argv)
    window = BeeDetectorApp()
    window.show()
    sys.exit(app.exec_())