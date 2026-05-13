import os

from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QTextEdit,
    QSpinBox,
    QComboBox,
)

from core.training import train_model


class TrainingTab(QWidget):
    def __init__(self):
        super().__init__()

        self.dataset_yaml_path = None

        self.dataset_label = QLabel("No data.yaml selected")
        self.dataset_button = QPushButton("Select data.yaml")

        self.model_dropdown = QComboBox()
        self.model_dropdown.addItems([
            "yolo11n-obb.pt",
            "yolo11s-obb.pt",
            "yolo11m-obb.pt",
            "yolo11l-obb.pt"
        ])

        self.epochs_box = QSpinBox()
        self.epochs_box.setMinimum(1)
        self.epochs_box.setMaximum(1000)
        self.epochs_box.setValue(100)

        self.batch_box = QSpinBox()
        self.batch_box.setMinimum(1)
        self.batch_box.setMaximum(128)
        self.batch_box.setValue(8)

        self.train_button = QPushButton("Train Model")
        self.train_button.setEnabled(False)

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)

        main_layout = QVBoxLayout()

        dataset_layout = QHBoxLayout()
        dataset_layout.addWidget(self.dataset_button)
        dataset_layout.addWidget(self.dataset_label)

        main_layout.addLayout(dataset_layout)
        main_layout.addWidget(QLabel("Base Model"))
        main_layout.addWidget(self.model_dropdown)
        main_layout.addWidget(QLabel("Epochs"))
        main_layout.addWidget(self.epochs_box)
        main_layout.addWidget(QLabel("Batch Size"))
        main_layout.addWidget(self.batch_box)
        main_layout.addWidget(self.train_button)
        main_layout.addWidget(self.output_box)

        self.setLayout(main_layout)

        self.dataset_button.clicked.connect(self.select_dataset_yaml)
        self.train_button.clicked.connect(self.start_training)

    def select_dataset_yaml(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select data.yaml",
            "",
            "YAML Files (*.yaml *.yml)"
        )

        if file_path:
            self.dataset_yaml_path = file_path
            self.dataset_label.setText(os.path.basename(file_path))
            self.train_button.setEnabled(True)

    def start_training(self):
        self.output_box.clear()

        try:
            self.output_box.append("Starting training...")
            self.output_box.append(f"Dataset: {self.dataset_yaml_path}")
            self.output_box.append(f"Model: {self.model_dropdown.currentText()}")
            self.output_box.append(f"Epochs: {self.epochs_box.value()}")
            self.output_box.append(f"Batch Size: {self.batch_box.value()}")
            self.output_box.append("")

            result = train_model(
                dataset_yaml_path=self.dataset_yaml_path,
                base_model=self.model_dropdown.currentText(),
                epochs=self.epochs_box.value(),
                batch_size=self.batch_box.value()
            )

            self.output_box.append("Training completed.")
            self.output_box.append(f"Output Folder: {result['output_folder']}")
            self.output_box.append(f"Model Folder: {result['model_folder']}")

        except Exception as e:
            self.output_box.append(f"Error: {str(e)}")