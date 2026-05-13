import json
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QTextEdit,
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QComboBox,
)


class ResultsTab(QWidget):
    def __init__(self):
        super().__init__()

        self.run_folder = None

        self.load_run_button = QPushButton("Load Run Folder")

        self.video_list = QListWidget()

        self.plot_dropdown = QComboBox()
        self.plot_dropdown.addItems([
            "trajectory.png",
            "direction.png",
            "heatmap.png",
            "transition_graph.png",
            "spatial_transition_graph.png"
        ])

        self.load_plot_button = QPushButton("Load Selected Plot")
        self.load_json_button = QPushButton("Load Summary JSON")

        self.image_label = QLabel("No plot loaded")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(400)

        self.json_output = QTextEdit()
        self.json_output.setReadOnly(True)

        layout = QVBoxLayout()

        top_layout = QHBoxLayout()
        top_layout.addWidget(self.load_run_button)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.load_plot_button)
        button_layout.addWidget(self.load_json_button)

        layout.addLayout(top_layout)
        layout.addWidget(QLabel("Processed Videos"))
        layout.addWidget(self.video_list)
        layout.addWidget(QLabel("Select Plot"))
        layout.addWidget(self.plot_dropdown)
        layout.addLayout(button_layout)
        layout.addWidget(self.image_label)
        layout.addWidget(self.json_output)

        self.setLayout(layout)

        self.load_run_button.clicked.connect(self.load_run_folder)
        self.load_plot_button.clicked.connect(self.load_plot)
        self.load_json_button.clicked.connect(self.load_summary_json)

    def load_run_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Run Folder"
        )

        if not folder:
            return

        self.run_folder = folder
        self.video_list.clear()

        for item in os.listdir(folder):
            item_path = os.path.join(folder, item)

            if os.path.isdir(item_path):
                self.video_list.addItem(item)

    def get_selected_video_folder(self):
        selected_item = self.video_list.currentItem()

        if selected_item is None or self.run_folder is None:
            return None

        return os.path.join(
            self.run_folder,
            selected_item.text()
        )

    def load_plot(self):
        video_folder = self.get_selected_video_folder()

        if video_folder is None:
            return

        plot_name = self.plot_dropdown.currentText()

        plot_path = os.path.join(
            video_folder,
            "plots",
            plot_name
        )

        if os.path.exists(plot_path):
            pixmap = QPixmap(plot_path)

            self.image_label.setPixmap(
                pixmap.scaled(
                    900,
                    500,
                    Qt.KeepAspectRatio
                )
            )

    def load_summary_json(self):
        video_folder = self.get_selected_video_folder()

        if video_folder is None:
            return

        json_path = os.path.join(
            video_folder,
            "summary.json"
        )

        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                data = json.load(f)

            self.json_output.setText(
                json.dumps(data, indent=4)
            )