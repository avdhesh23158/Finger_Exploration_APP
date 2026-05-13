import os

from PySide6.QtWidgets import (
    QWidget as qWid,
    QLabel as qLab,
    QPushButton as qPushBut,
    QTextEdit as qTxtEdit,
    QVBoxLayout as qVBox,
    QHBoxLayout as qHBox,
    QFileDialog as qFileDig,
)

from core.video_analysis import run_batch_video_analysis


class AnalysisTab(qWid):
    def __init__(self):
        super().__init__()

        self.video_folder = None
        self.model_path = None
        self.region_json_path = None

        self.video_label = qLab("No video folder selected")
        self.model_label = qLab("No model selected")
        self.region_label = qLab("No region JSON selected")

        self.video_button = qPushBut("Select Video Folder")
        self.model_button = qPushBut("Select Model")
        self.region_button = qPushBut("Select Region JSON")
        self.process_button = qPushBut("Run Analysis")

        self.process_button.setEnabled(False)

        self.output_box = qTxtEdit()
        self.output_box.setReadOnly(True)

        main_layout = qVBox()

        video_layout = qHBox()
        video_layout.addWidget(self.video_button)
        video_layout.addWidget(self.video_label)

        model_layout = qHBox()
        model_layout.addWidget(self.model_button)
        model_layout.addWidget(self.model_label)

        region_layout = qHBox()
        region_layout.addWidget(self.region_button)
        region_layout.addWidget(self.region_label)

        main_layout.addLayout(video_layout)
        main_layout.addLayout(model_layout)
        main_layout.addLayout(region_layout)
        main_layout.addWidget(self.process_button)
        main_layout.addWidget(self.output_box)

        self.setLayout(main_layout)

        self.video_button.clicked.connect(self.select_video_folder)
        self.model_button.clicked.connect(self.select_model)
        self.region_button.clicked.connect(self.select_region_json)
        self.process_button.clicked.connect(self.run_analysis)

    def update_process_button(self):
        ready = (
            self.video_folder is not None and
            self.model_path is not None and
            self.region_json_path is not None
        )

        self.process_button.setEnabled(ready)

    def select_video_folder(self):
        folder = qFileDig.getExistingDirectory(
            self,
            "Select Folder Containing Videos"
        )

        if folder:
            self.video_folder = folder
            self.video_label.setText(os.path.basename(folder))
            self.update_process_button()

    def select_model(self):
        file_path, _ = qFileDig.getOpenFileName(
            self,
            "Select YOLO Model",
            "",
            "PyTorch Models (*.pt)"
        )

        if file_path:
            self.model_path = file_path
            self.model_label.setText(os.path.basename(file_path))
            self.update_process_button()

    def select_region_json(self):
        file_path, _ = qFileDig.getOpenFileName(
            self,
            "Select Region JSON",
            "",
            "JSON Files (*.json)"
        )

        if file_path:
            self.region_json_path = file_path
            self.region_label.setText(os.path.basename(file_path))
            self.update_process_button()

    def run_analysis(self):
        self.output_box.clear()

        try:
            self.output_box.append("Starting video analysis...")
            self.output_box.append(f"Video Folder: {self.video_folder}")
            self.output_box.append(f"Model: {self.model_path}")
            self.output_box.append(f"Regions: {self.region_json_path}")
            self.output_box.append("")

            result = run_batch_video_analysis(
                self.video_folder,
                self.model_path,
                self.region_json_path
            )

            self.output_box.append("Analysis completed successfully.")
            self.output_box.append("")
            self.output_box.append(f"Videos Processed: {result['videos_processed']}")
            self.output_box.append(f"Run Folder: {result['run_folder']}")
            self.output_box.append(f"Combined JSON: {result['combined_json']}")
            self.output_box.append("")
            self.output_box.append("Processed Videos:")

            for video_name in result["videos"]:
                self.output_box.append(f"- {video_name}")

        except Exception as e:
            self.output_box.append(f"Error: {str(e)}")