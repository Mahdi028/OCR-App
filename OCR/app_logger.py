import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OCRGo" / "logs"
LOG_FILE = LOG_DIR / "ocr.log"
FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

configured = False


def ensure_logger():
    global configured
    if configured:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("ocr")
    root.setLevel(logging.DEBUG)
    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000,
                                       backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(file_handler)
    if os.environ.get("OCR_DEBUG"):
        console = logging.StreamHandler()
        console.setLevel(logging.DEBUG)
        console.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(console)
    root.propagate = False
    configured = True


def get_logger(name: str) -> logging.Logger:
    ensure_logger()
    short = name.split(".")[-1] if "." in name else name
    return logging.getLogger(f"ocr.{short}")
