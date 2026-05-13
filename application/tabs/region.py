import json

from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QPixmap, QPainter, QPen
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QTextEdit,
)


class ImageLabel(QLabel):
    def __init__(self, parent_tab):
        super().__init__()

        self.parent_tab = parent_tab
        self.start_point = None
        self.end_point = None

    def mousePressEvent(self, event):
        if self.pixmap() is None:
            return

        self.start_point = event.pos()
        self.end_point = event.pos()
        self.update()

    def mouseMoveEvent(self, event):
        if self.start_point:
            self.end_point = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.start_point:
            self.end_point = event.pos()

            x1 = min(self.start_point.x(), self.end_point.x())
            y1 = min(self.start_point.y(), self.end_point.y())
            x2 = max(self.start_point.x(), self.end_point.x())
            y2 = max(self.start_point.y(), self.end_point.y())

            self.parent_tab.add_region(x1, y1, x2, y2)

            self.start_point = None
            self.end_point = None
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)

        if self.start_point and self.end_point:
            painter = QPainter(self)
            painter.setPen(QPen(Qt.red, 2))

            rect = QRect(self.start_point, self.end_point)
            painter.drawRect(rect.normalized())


class RegionTab(QWidget):
    def __init__(self):
        super().__init__()

        self.image_path = None
        self.regions = {}
        self.region_counter = 0

        self.image_label = ImageLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(500)

        self.load_button = QPushButton("Load Warped Image")
        self.save_button = QPushButton("Save Regions JSON")

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)

        layout = QVBoxLayout()

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.load_button)
        button_layout.addWidget(self.save_button)

        layout.addLayout(button_layout)
        layout.addWidget(self.image_label)
        layout.addWidget(self.output_box)

        self.setLayout(layout)

        self.load_button.clicked.connect(self.load_image)
        self.save_button.clicked.connect(self.save_regions)

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Image Files (*.png *.jpg *.jpeg)"
        )

        if file_path:
            self.image_path = file_path
            self.regions = {}
            self.region_counter = 0
            self.output_box.clear()

            pixmap = QPixmap(file_path)
            self.image_label.setPixmap(
                pixmap.scaled(
                    800,
                    500,
                    Qt.KeepAspectRatio
                )
            )

    def add_region(self, x1, y1, x2, y2):
        region_name = chr(ord("A") + self.region_counter)
        self.region_counter += 1

        label_width = self.image_label.width()
        label_height = self.image_label.height()

        region = [
            round(x1 / label_width, 4),
            round(y1 / label_height, 4),
            round(x2 / label_width, 4),
            round(y2 / label_height, 4),
        ]

        self.regions[region_name] = region
        self.output_box.append(f"{region_name}: {region}")

    def save_regions(self):
        if not self.regions:
            self.output_box.append("No regions to save.")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Regions JSON",
            "regions.json",
            "JSON Files (*.json)"
        )

        if save_path:
            with open(save_path, "w") as f:
                json.dump(self.regions, f, indent=4)

            self.output_box.append("")
            self.output_box.append(f"Saved to: {save_path}")