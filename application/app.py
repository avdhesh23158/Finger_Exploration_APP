import sys

from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QTabWidget,
)

from tabs.analysis import AnalysisTab
from tabs.region import RegionTab
from tabs.results import ResultsTab
from tabs.training import TrainingTab


class FingerPatternApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Finger Pattern Analysis System")
        self.resize(1200, 800)

        main_layout = QVBoxLayout()

        self.tabs = QTabWidget()

        self.training_tab = TrainingTab()
        self.region_tab = RegionTab()
        self.analysis_tab = AnalysisTab()
        self.results_tab = ResultsTab()

        self.tabs.addTab(
            self.training_tab,
            "1. Train YOLO Model"
        )

        self.tabs.addTab(
            self.region_tab,
            "2. Mark Salient Regions"
        )

        self.tabs.addTab(
            self.analysis_tab,
            "3. Analyze Video Folder"
        )

        self.tabs.addTab(
            self.results_tab,
            "4. Results"
        )

        main_layout.addWidget(self.tabs)
        self.setLayout(main_layout)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = FingerPatternApp()
    window.show()

    sys.exit(app.exec())