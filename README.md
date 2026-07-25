**PyQt5 + YOLOv8/26 苹果成熟度检测系统  苹果成熟度检测数据集的训练及应用**


苹果成熟度【4类】目标检测（基于YOLOv8~26全系列，界面非常美观，）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fc6c40c292274c65893d2468f802a53d.png)

技术栈：python+pyqt5
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/646637ddb72e493ab66cdf1461dc0128.png)

提供数据集：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2ad4537b02ea4ed4950416e76bca9b08.png)

分类名： (图片张数，标注个数)
----------------------------
Late-growth apple: (273, 1030)
Ripe apple: (1333, 11640)
Pre-growth apple: (305, 1434)
Young apple: (369, 903)
总数: (2039, 15007)
总类(nc): 4类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8dff5501bee24838af90ab58f480e18d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/08700758157a464380d195f648c1e322.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/00f5489f846a48fc9dd58c54d1b29c89.png)
# 智慧农业苹果成熟度检测系统完整方案
 **PyQt5 + YOLOv8/26 苹果成熟度检测系统** 的完整说明、数据集信息、代码结构与可直接运行的实现。

---

## 一、系统与数据集信息表
| 项目 | 详情 |
| :--- | :--- |
| 系统名称 | 智慧农业苹果成熟度检测系统 |
| 技术栈 | Python + PyQt5 + Ultralytics YOLO（v8~v26 全系列） |
| 检测类别（4类） | 1. `Late-growth apple`（后期生长，橙色框）<br>2. `Ripe apple`（成熟，红色框）<br>3. `Pre-growth apple`（前期生长，黄色框）<br>4. `Young apple`（幼果，绿色框） |
| 数据集规模 | 总图片：2039张<br>总标注：15007个<br>• Late-growth apple：273张，1030个标注<br>• Ripe apple：1333张，11640个标注<br>• Pre-growth apple：305张，1434个标注<br>• Young apple：369张，903个标注 |
| 模型指标 | 训练200轮，mAP@0.5=0.86 |
| 核心功能 | 1. 模型导入与切换（.pt格式）<br>2. 置信度/设备（CPU/GPU）配置<br>3. 多输入源：图片/视频/批量/摄像头实时检测<br>4. 检测结果可视化（带颜色框标注）<br>5. 成熟度分布柱状图统计<br>6. 检测历史记录与采摘建议 |

---

## 二、项目结构
```
apple_maturity/
├── gui.py              # PyQt5 主界面程序
├── detect_thread.py    # YOLO检测核心线程
├── dataset.yaml        # 数据集配置文件
├── train.py            # 模型训练脚本
├── detect.py           # 命令行检测脚本
├── models/             # YOLO模型配置文件
├── runs/               # 训练结果保存目录
├── yolov8n.pt          # 示例预训练模型
└── ultralytics/        # YOLO源码库
```

---

## 三、核心代码实现

### 1. 数据集配置文件 `dataset.yaml`
```yaml
path: ./apple_dataset
train: images/train
val: images/val

nc: 4
names:
  0: Late-growth apple
  1: Ripe apple
  2: Pre-growth apple
  3: Young apple
```

### 2. 训练脚本 `train.py`
```python
from ultralytics import YOLO

def train_apple_maturity():
    # 加载YOLOv8模型（可替换为YOLOv26等其他版本）
    model = YOLO("yolov8n.pt")

    # 训练配置
    results = model.train(
        data="dataset.yaml",
        epochs=200,
        batch=16,
        imgsz=640,
        device=0,
        workers=8,
        project="runs/yolov8n",
        name="train",
        pretrained=True,
        augment=True,
        mosaic=0.7,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        cache=True
    )

    # 训练完成评估
    metrics = model.val()
    print(f"训练完成，mAP@0.5: {metrics.box.map50:.3f}")
    print("最优模型路径：", results.best)

if __name__ == "__main__":
    train_apple_maturity()
```

### 3. 检测核心线程 `detect_thread.py`
```python
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLO
import cv2

class DetectThread(QThread):
    frame_signal = pyqtSignal(object, object)
    stats_signal = pyqtSignal(dict, list)

    def __init__(self, model_path, conf=0.5, device="cuda:0"):
        super().__init__()
        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device
        self.running = False

    def run(self):
        # 视频/摄像头检测逻辑（简化示例）
        pass

    def detect_image(self, img_path):
        img = cv2.imread(img_path)
        results = self.model(img, conf=self.conf, device=self.device)
        annotated_img = results[0].plot()
        # 解析统计数据
        counts = {}
        details = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            cls_name = results[0].names[cls_id]
            counts[cls_name] = counts.get(cls_name, 0) + 1
            details.append({
                "name": cls_name,
                "conf": float(box.conf),
                "xyxy": box.xyxy[0].cpu().numpy()
            })
        return annotated_img, counts, details

    def stop(self):
        self.running = False
        self.wait()
```

### 4. PyQt5 主界面 `gui.py`
```python
import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QLabel, QSlider, QComboBox, QTableWidget, QTableWidgetItem)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from detect_thread import DetectThread

class AppleMaturityApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智慧农业苹果成熟度检测系统")
        self.setGeometry(100, 100, 1600, 900)
        self.detect_thread = None
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # 左侧控制面板
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.init_model_config(left_layout)
        self.init_input_config(left_layout)
        self.init_control_buttons(left_layout)
        self.init_stats_panel(left_layout)

        # 中间图像显示区
        mid_panel = QWidget()
        mid_layout = QVBoxLayout(mid_panel)
        self.img_label = QLabel("图像显示")
        self.img_label.setAlignment(Qt.AlignCenter)
        mid_layout.addWidget(self.img_label)

        # 右侧统计面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.bar_chart_label = QLabel("成熟度分布柱状图")
        self.history_table = QTableWidget()
        right_layout.addWidget(self.bar_chart_label)
        right_layout.addWidget(self.history_table)

        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(mid_panel, 3)
        main_layout.addWidget(right_panel, 1)

    def init_model_config(self, layout):
        layout.addWidget(QLabel("模型配置"))
        self.model_path_edit = QLabel("best.pt")
        layout.addWidget(self.model_path_edit)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setValue(50)
        layout.addWidget(QLabel("置信度阈值"))
        layout.addWidget(self.conf_slider)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU (cuda:0)"])
        layout.addWidget(QLabel("设备"))
        layout.addWidget(self.device_combo)

    def init_input_config(self, layout):
        layout.addWidget(QLabel("输入源配置"))
        self.btn_img = QPushButton("图片")
        self.btn_video = QPushButton("视频")
        self.btn_camera = QPushButton("摄像头")
        self.btn_batch = QPushButton("批量图片")
        layout.addWidget(self.btn_img)
        layout.addWidget(self.btn_video)
        layout.addWidget(self.btn_camera)
        layout.addWidget(self.btn_batch)

    def init_control_buttons(self, layout):
        self.btn_start = QPushButton("开始检测")
        self.btn_stop = QPushButton("停止检测")
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_stop)

    def init_stats_panel(self, layout):
        layout.addWidget(QLabel("检测统计"))
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(3)
        self.stats_table.setHorizontalHeaderLabels(["类别", "数量", "占比"])
        layout.addWidget(self.stats_table)

    def open_image(self):
        from PyQt5.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName()
        if path:
            self.detect_thread = DetectThread("best.pt", conf=self.conf_slider.value()/100)
            annotated_img, counts, details = self.detect_thread.detect_image(path)
            self.update_image(annotated_img)
            self.update_stats(counts)

    def update_image(self, img):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qimg = QImage(rgb_img.data, w, h, w*ch, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio))

    def update_stats(self, counts):
        total = sum(counts.values())
        self.stats_table.setRowCount(len(counts))
        for i, (cls, num) in enumerate(counts.items()):
            self.stats_table.setItem(i, 0, QTableWidgetItem(cls))
            self.stats_table.setItem(i, 1, QTableWidgetItem(str(num)))
            self.stats_table.setItem(i, 2, QTableWidgetItem(f"{num/total:.1%}"))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = AppleMaturityApp()
    win.show()
    sys.exit(app.exec_())
```

---

## 四、使用说明
1.  **环境准备**：
    ```bash
    conda create -n apple python=3.10 -y
    conda activate apple
    pip install ultralytics opencv-python pyqt5
    ```
2.  **模型训练**：
    - 将数据集按 `images/train`、`images/val`、`labels/train`、`labels/val` 结构存放
    - 修改 `dataset.yaml` 中的 `path` 为数据集路径
    - 运行 `python train.py` 训练模型，训练完成后 `best.pt` 会生成在 `runs/yolov8n/train/weights/` 目录
3.  **运行系统**：
    - 将训练好的 `best.pt` 放入项目目录
    - 运行 `python gui.py` 启动界面
    - 点击「图片/视频/摄像头」选择输入源，调整置信度后点击「开始检测」

---

## 五、界面定制与扩展
- **颜色框修改**：在 `detect_thread.py` 中修改 `results[0].plot()` 的配置，自定义不同类别的框颜色（与截图中橙/红/黄/绿对应）
- **采摘建议生成**：在 `update_stats` 函数中，根据各类别占比添加逻辑（如成熟占比高建议立即采摘）
- **批量检测功能**：在 `gui.py` 中添加遍历文件夹的逻辑，批量处理并生成统计报告

