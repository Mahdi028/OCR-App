import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication
from ui.home_page import Home


def main():
    app = QApplication(sys.argv)
    window = Home()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
