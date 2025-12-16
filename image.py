import sys
import os
import subprocess
import math

# --- 1. 自动依赖安装 (已修复引号问题) ---
def install_dependencies():
    # 如果已经是打包后的 exe 环境，跳过检查
    if getattr(sys, 'frozen', False):
        return
        
    required = {'PyQt6', 'numpy'}
    for package in required:
        try:
            if package == 'PyQt6': import PyQt6
            elif package == 'numpy': import numpy
        except ImportError:
            # 修复了这里的字符串引号
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', package, 
                '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple'
            ])

install_dependencies()

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QGraphicsView, QGraphicsScene, 
                             QGraphicsPixmapItem, QFileDialog, QLabel, QMenu, 
                             QFrame, QGraphicsDropShadowEffect)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QEvent, QObject, QSize
from PyQt6.QtGui import (QPixmap, QImage, QAction, QColor, QPainter, QFont, QBrush, QDragEnterEvent, QDropEvent)
import numpy as np

# --- 2. 核心算法 (希尔伯特/吉尔伯特曲线) ---
class GilbertAlgorithm:
    @staticmethod
    def gilbert2d(width, height):
        coordinates = []
        if width >= height: GilbertAlgorithm.generate2d(0, 0, width, 0, 0, height, coordinates)
        else: GilbertAlgorithm.generate2d(0, 0, 0, height, width, 0, coordinates)
        return coordinates

    @staticmethod
    def generate2d(x, y, ax, ay, bx, by, coordinates):
        w, h = abs(ax + ay), abs(bx + by)
        dax, day = int(math.copysign(1, ax)) if ax != 0 else 0, int(math.copysign(1, ay)) if ay != 0 else 0
        dbx, dby = int(math.copysign(1, bx)) if bx != 0 else 0, int(math.copysign(1, by)) if by != 0 else 0
        if h == 1:
            for i in range(w):
                coordinates.append((x, y)); x, y = x + dax, y + day
            return
        if w == 1:
            for i in range(h):
                coordinates.append((x, y)); x, y = x + dbx, y + dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
        if 2 * w > 3 * h:
            if (w2 % 2) and (w > 2): ax2, ay2 = ax2 + dax, ay2 + day
            GilbertAlgorithm.generate2d(x, y, ax2, ay2, bx, by, coordinates)
            GilbertAlgorithm.generate2d(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by, coordinates)
        else:
            if (h2 % 2) and (h > 2): bx2, by2 = bx2 + dbx, by2 + dby
            GilbertAlgorithm.generate2d(x, y, bx2, by2, ax2, ay2, coordinates)
            GilbertAlgorithm.generate2d(x + bx2, y + by2, ax, ay, bx - bx2, by - by2, coordinates)
            GilbertAlgorithm.generate2d(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2), coordinates)

# --- 3. 图像处理线程 ---
class ImageWorker(QThread):
    finished = pyqtSignal(QImage)
    def __init__(self, mode, qimage):
        super().__init__()
        self.mode, self.qimage = mode, qimage
    def run(self):
        try:
            img = self.qimage.convertToFormat(QImage.Format.Format_RGB888)
            w, h = img.width(), img.height()
            ptr = img.bits()
            ptr.setsize(img.sizeInBytes())
            arr = np.frombuffer(ptr, np.uint8).reshape((h, w, 3)).copy()
            
            curve = GilbertAlgorithm.gilbert2d(w, h)
            total = w * h
            curve_idx = np.array([y * w + x for x, y in curve])
            offset = int(round((math.sqrt(5) - 1) / 2 * total))
            
            flat = arr.reshape(-1, 3)
            res_flat = np.zeros_like(flat)
            idx_in = np.arange(total)
            idx_out = (idx_in + offset) % total
            
            if self.mode == 'encrypt': res_flat[curve_idx[idx_out]] = flat[curve_idx[idx_in]]
            else: res_flat[curve_idx[idx_in]] = flat[curve_idx[idx_out]]
            
            res_img = QImage(res_flat.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            self.finished.emit(res_img)
        except Exception as e:
            print(f"处理出错: {e}")

# --- 4. 预览视图 (已支持右键与全局拖拽兼容) ---
class EnhancedView(QGraphicsView):
    save_requested = pyqtSignal()
    def __init__(self):
        super().__init__()
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setBackgroundBrush(QBrush(QColor("#ffffff")))
        
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene_obj.addItem(self.pixmap_item)

        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)

        self.hint_label = QLabel(" 拖入图片开始工作 ", self)
        self.hint_label.setStyleSheet("color: #ABB2B9; font-size: 20px; font-weight: bold; background: #F4F6F7; border-radius: 10px; padding: 10px;")
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def resizeEvent(self, event):
        self.hint_label.setFixedSize(220, 50)
        self.hint_label.move((self.width()-220)//2, (self.height()-50)//2)
        super().resizeEvent(event)

    def set_image(self, qimage):
        self.hint_label.hide()
        self.pixmap_item.setPixmap(QPixmap.fromImage(qimage))
        self.scene_obj.setSceneRect(self.pixmap_item.boundingRect())
        self.fitInView(self.scene_obj.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        if not self.pixmap_item.pixmap().isNull():
            f = 1.15 if event.angleDelta().y() > 0 else 0.85
            self.scale(f, f)

    def contextMenuEvent(self, event):
        if self.pixmap_item.pixmap().isNull(): return
        menu = QMenu(self)
        menu.setStyleSheet("QMenu { background: white; border: 1px solid #D5DBDB; } QMenu::item { padding: 8px 25px; } QMenu::item:selected { background: #EBF5FB; color: #3498DB; }")
        
        copy_action = QAction("📋 复制图片", self)
        copy_action.triggered.connect(lambda: QApplication.clipboard().setPixmap(self.pixmap_item.pixmap()))
        
        save_action = QAction("💾 保存图片", self)
        save_action.triggered.connect(self.save_requested.emit)
        
        menu.addAction(copy_action)
        menu.addAction(save_action)
        menu.exec(event.globalPos())

# --- 5. 主程序 ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tomato Obfuscator 3.2")
        self.resize(1100, 800)
        self.setAcceptDrops(True)
        
        self.setStyleSheet("""
            QMainWindow { background-color: #F0F3F4; }
            QFrame#ControlCard { background-color: white; border-radius: 20px; }
            QFrame#ViewCard { background-color: white; border-radius: 20px; border: 1px solid #E5E7E9; }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)
        layout.setContentsMargins(25, 25, 25, 25)
        layout.setSpacing(25)

        self.side_panel = QFrame()
        self.side_panel.setObjectName("ControlCard")
        self.side_panel.setFixedWidth(240)
        shadow = QGraphicsDropShadowEffect(blurRadius=30, xOffset=0, yOffset=10, color=QColor(0,0,0,30))
        self.side_panel.setGraphicsEffect(shadow)
        
        side_lyt = QVBoxLayout(self.side_panel)
        side_lyt.setContentsMargins(20, 40, 20, 40)
        side_lyt.setSpacing(15)

        title = QLabel("🍅 Tomato")
        title.setStyleSheet("font-size: 32px; font-weight: 900; color: #E74C3C;")
        side_lyt.addWidget(title)
        
        side_lyt.addSpacing(20)
        self.btn_open = self.create_modern_btn("📂 打开文件", "#3498DB")
        self.btn_enc = self.create_modern_btn("🔒 混淆图片", "#8E44AD")
        self.btn_dec = self.create_modern_btn("🔓 解开混淆", "#E74C3C")
        self.btn_re = self.create_modern_btn("↩️ 还原修改", "#F39C12")
        self.btn_save = self.create_modern_btn("💾 保存结果", "#27AE60")

        for b in [self.btn_open, self.btn_enc, self.btn_dec, self.btn_re, self.btn_save]:
            side_lyt.addWidget(b)
        
        self.btn_enc.setEnabled(False)
        self.btn_dec.setEnabled(False)
        self.btn_save.setEnabled(False)
        side_lyt.addStretch()

        self.view_container = QFrame()
        self.view_container.setObjectName("ViewCard")
        v_lyt = QVBoxLayout(self.view_container)
        self.view = EnhancedView()
        self.view.save_requested.connect(self.save_image)
        v_lyt.addWidget(self.view)

        layout.addWidget(self.side_panel)
        layout.addWidget(self.view_container, 1)

        self.btn_open.clicked.connect(self.manual_open)
        self.btn_enc.clicked.connect(lambda: self.process_image('encrypt'))
        self.btn_dec.clicked.connect(lambda: self.process_image('decrypt'))
        self.btn_re.clicked.connect(self.restore_original)
        self.btn_save.clicked.connect(self.save_image)

        self.original_qimg = None
        self.current_qimg = None

    def create_modern_btn(self, text, color):
        btn = QPushButton(text)
        btn.setFixedHeight(50)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(f"QPushButton {{ background-color: {color}; color: white; border-radius: 12px; font-weight: bold; border: none; }} QPushButton:hover {{ margin-top: -2px; }}")
        return btn

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.view_container.setStyleSheet("QFrame#ViewCard { border: 2px dashed #3498DB; background: #EBF5FB; }")

    def dragLeaveEvent(self, event):
        self.view_container.setStyleSheet("QFrame#ViewCard { border: 1px solid #E5E7E9; background: white; }")

    def dropEvent(self, event):
        self.view_container.setStyleSheet("QFrame#ViewCard { border: 1px solid #E5E7E9; background: white; }")
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                self.load_image_from_path(path)

    def manual_open(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if p: self.load_image_from_path(p)

    def load_image_from_path(self, path):
        img = QImage(path)
        if not img.isNull():
            self.original_qimg = img
            self.current_qimg = img
            self.view.set_image(img)
            self.btn_enc.setEnabled(True)
            self.btn_dec.setEnabled(True)
            self.btn_save.setEnabled(True)

    def process_image(self, mode):
        if not self.current_qimg: return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.worker = ImageWorker(mode, self.current_qimg)
        self.worker.finished.connect(self.on_processing_done)
        self.worker.start()

    def on_processing_done(self, img):
        QApplication.restoreOverrideCursor()
        self.current_qimg = img
        self.view.set_image(img)

    def restore_original(self):
        if self.original_qimg:
            self.current_qimg = self.original_qimg
            self.view.set_image(self.current_qimg)

    def save_image(self):
        if not self.current_qimg: return
        p, _ = QFileDialog.getSaveFileName(self, "保存混淆图片", "tomato_result.png", "PNG (*.png)")
        if p: self.current_qimg.save(p, "PNG", 100)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())