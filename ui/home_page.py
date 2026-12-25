from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, QSettings, QTimer, QCoreApplication
from PySide6.QtGui import QImage
from OCR.pipeline_worker import OcrWorker
import sys, os
import traceback
import pypdfium2 as pdfium
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QFileDialog,
    QScrollArea,
    QMessageBox,
    QPlainTextEdit,
    QSizePolicy,
    QStackedWidget,
)
from pipeline_strip import PipelineStripMixin
from OCR.preprocessing_engine import (
    run_preprocessing_pipeline,
    recommend_preprocessing,
)
from ui.about_page import build_about_page
from ui.contact_info import (
    CONTACT_PHONE,
    CONTACT_EMAIL,
    CONTACT_GITHUB,
    CONTACT_TELEGRAM,
)
from ui.settings_page import build_settings_page


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DropUploadBox(QFrame):
    file_dropped = Signal(str)

    SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in self.SUPPORTED_SUFFIXES:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if Path(path).suffix.lower() in self.SUPPORTED_SUFFIXES:
                    self.file_dropped.emit(path)
                    event.acceptProposedAction()
                    return
        event.ignore()


class Home(PipelineStripMixin, QMainWindow):
    COLAB_NOTEBOOK_URL = "https://colab.research.google.com/drive/1eL9O09O5eP_yrX3JnvEgF7EHv9oa0r-K?usp=sharing"
    COLAB_SERVER_URL = "https://elite-blimp-lilac.ngrok-free.dev"

    def __init__(self):
        super().__init__()

        self.setWindowTitle("OCR")
        self.resize(1440, 900)
        self.showMaximized()

        self.current_file = None
        self.preprocessing_options = {}
        self.option_widgets = {}
        self.worker = None
        self.last_ocr_result = None
        self.last_report = None
        self.show_raw = False
        self.preview_source_bgr = None
        self.is_pdf = False
        self.auto_mode = True
        self.last_reasons = []
        self.updating_checks = False

        self.settings = QSettings("OCRProject", "OCR")

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(270)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 24, 16, 24)
        sidebar_layout.setSpacing(8)

        logo_layout = QHBoxLayout()
        logo_layout.setContentsMargins(12, 0, 0, 0)
        logo_layout.setSpacing(12)

        logo_icon = QLabel()
        logo_icon.setObjectName("LogoIcon")
        logo_icon.setFixedSize(64, 64)
        logo_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)

        logo_path = Path(__file__).resolve().parent.parent / "images" / "icon1.png"
        logo_pixmap = QPixmap(str(logo_path))

        if not logo_pixmap.isNull():
            logo_icon.setPixmap(
                logo_pixmap.scaled(
                    64, 64,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
            )
        else:
            logo_icon.setText("▣")

        logo_text = QLabel("OCRGo")
        logo_text.setObjectName("LogoText")
        logo_text.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        logo_layout.addWidget(logo_icon)
        logo_layout.addWidget(logo_text)
        logo_layout.addStretch()
        sidebar_layout.addLayout(logo_layout)
        sidebar_layout.addSpacing(24)

        self.home_button = QPushButton("⌂    Home")
        self.settings_button = QPushButton("⚙    Settings")
        self.about_button = QPushButton("ⓘ    About")
        for button in (self.home_button, self.settings_button, self.about_button):
            button.setObjectName("SidebarButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(54)
            sidebar_layout.addWidget(button)

        self.home_button.setObjectName("SidebarButtonActive")
        self.home_button.clicked.connect(lambda: self.show_page(0))
        self.settings_button.clicked.connect(lambda: self.show_page(1))
        self.about_button.clicked.connect(lambda: self.show_page(2))

        sidebar_layout.addStretch()
        separator = QFrame()
        separator.setObjectName("Separator")
        separator.setFixedHeight(1)
        sidebar_layout.addWidget(separator)
        sidebar_layout.addSpacing(18)

        version = QLabel("Version 1.0.0")
        version.setObjectName("Version")
        sidebar_layout.addWidget(version)
        sidebar_layout.addSpacing(20)

        scroll = QScrollArea()
        scroll.setObjectName("MainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QFrame()
        content.setObjectName("Content")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(38, 30, 38, 32)
        content_layout.setSpacing(0)

        self.input_title = QLabel("Input")
        self.input_title.setObjectName("SectionTitle")
        content_layout.addWidget(self.input_title)
        content_layout.addSpacing(6)

        self.input_description = QLabel("Upload an image or PDF")
        self.input_description.setObjectName("SectionDescription")
        content_layout.addWidget(self.input_description)
        content_layout.addSpacing(18)

        self.upload_box = DropUploadBox()
        self.upload_box.setObjectName("UploadBox")
        self.upload_box.setMinimumHeight(220)
        upload_layout = QVBoxLayout(self.upload_box)
        upload_layout.setContentsMargins(24, 22, 24, 22)
        upload_layout.setSpacing(8)

        self.upload_title = QLabel("Drag & drop your file or image here")
        self.upload_title.setObjectName("UploadTitle")
        self.upload_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(self.upload_title)

        self.upload_description = QLabel("Or browse from your computer")
        self.upload_description.setObjectName("UploadDescription")
        self.upload_description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(self.upload_description)

        self.browse_button = QPushButton("Browse File")
        self.browse_button.setObjectName("PrimaryButton")
        self.browse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.browse_button.setFixedSize(160, 42)
        self.browse_button.clicked.connect(self.browse_file)
        upload_layout.addWidget(self.browse_button, alignment=Qt.AlignmentFlag.AlignCenter)

        self.supported_formats = QLabel("Supported: PNG * JPG * JPEG * BMP * TIFF * WEBP * PDF")
        self.supported_formats.setObjectName("MutedLabel")
        self.supported_formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(self.supported_formats)

        self.file_label = QLabel("No file selected")
        self.file_label.setObjectName("SelectedFile")
        self.file_label.setWordWrap(True)
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(self.file_label)

        self.upload_box.file_dropped.connect(self.load_file)

        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        top_row.addWidget(self.upload_box, 3)

        preview_column = QVBoxLayout()
        preview_column.setSpacing(6)

        preview_header = QHBoxLayout()
        self.preview_title = QLabel("Preview")
        self.preview_title.setObjectName("SubsectionTitle")
        preview_header.addWidget(self.preview_title)
        preview_header.addStretch()

        self.remove_file_button = QPushButton("Remove")
        self.remove_file_button.setObjectName("SecondaryButton")
        self.remove_file_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_file_button.clicked.connect(self.clear_file)
        preview_header.addWidget(self.remove_file_button)
        preview_column.addLayout(preview_header)

        self.preview_frame = QFrame()
        self.preview_frame.setObjectName("PreviewFrame")
        self.preview_frame.setMinimumHeight(130)
        preview_layout = QVBoxLayout(self.preview_frame)
        preview_layout.setContentsMargins(12, 12, 12, 12)

        self.preview_label = QLabel("Image preview will appear here")
        self.preview_label.setObjectName("PreviewLabel")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(100)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.preview_label)
        preview_column.addWidget(self.preview_frame)
        top_row.addLayout(preview_column, 2)
        content_layout.addLayout(top_row)
        content_layout.addSpacing(22)

        prep_header = QHBoxLayout()
        self.preprocessing_title = QLabel("Preprocessing")
        self.preprocessing_title.setObjectName("SubsectionTitle")
        prep_header.addWidget(self.preprocessing_title)
        prep_header.addStretch()

        self.auto_mode_button = QPushButton("Auto")
        self.auto_mode_button.setCheckable(True)
        self.auto_mode_button.setObjectName("TypeButton")
        self.auto_mode_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_mode_button.setMinimumHeight(36)
        self.auto_mode_button.setChecked(True)
        self.auto_mode_button.clicked.connect(self.on_mode_changed)

        self.manual_mode_button = QPushButton("Manual")
        self.manual_mode_button.setCheckable(True)
        self.manual_mode_button.setObjectName("TypeButton")
        self.manual_mode_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.manual_mode_button.setMinimumHeight(36)
        self.manual_mode_button.clicked.connect(self.on_mode_changed)

        self.reset_options_button = QPushButton("Reset")
        self.reset_options_button.setObjectName("SecondaryButton")
        self.reset_options_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_options_button.clicked.connect(self.reset_preprocessing_options)

        prep_header.addWidget(self.auto_mode_button)
        prep_header.addWidget(self.manual_mode_button)
        prep_header.addWidget(self.reset_options_button)
        content_layout.addLayout(prep_header)
        content_layout.addSpacing(6)

        self.auto_info_label = QLabel("")
        self.auto_info_label.setObjectName("SectionDescription")
        self.auto_info_label.setWordWrap(True)
        content_layout.addWidget(self.auto_info_label)
        content_layout.addSpacing(8)

        self.manual_info_label = QLabel("")
        self.manual_info_label.setObjectName("SectionDescription")
        self.manual_info_label.setWordWrap(True)
        content_layout.addWidget(self.manual_info_label)
        content_layout.addSpacing(8)

        self.preprocessing_frame = QFrame()
        self.preprocessing_frame.setObjectName("PreprocessingFrame")
        self.preprocessing_layout = QVBoxLayout(self.preprocessing_frame)
        self.preprocessing_layout.setContentsMargins(18, 14, 18, 14)
        self.preprocessing_layout.setSpacing(8)
        content_layout.addWidget(self.preprocessing_frame)
        content_layout.addSpacing(22)

        action_row = QHBoxLayout()
        action_row.addStretch()
        self.run_button = QPushButton("Run OCR")
        self.run_button.setObjectName("PrimaryButton")
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.setFixedSize(170, 48)
        self.run_button.clicked.connect(self.run_ocr_placeholder)
        action_row.addWidget(self.run_button)
        action_row.addStretch()
        content_layout.addLayout(action_row)

        self.engine_hint = QLabel("")
        self.engine_hint.setObjectName("MutedLabel")
        self.engine_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(self.engine_hint)
        content_layout.addSpacing(18)

        self.status_title = QLabel("Status")
        self.status_title.setObjectName("SubsectionTitle")
        content_layout.addWidget(self.status_title)
        content_layout.addSpacing(5)

        self.status_text = QPlainTextEdit()
        self.status_text.setObjectName("StatusText")
        self.status_text.setReadOnly(True)
        self.status_text.setPlaceholderText("...")
        self.status_text.setFixedHeight(96)
        content_layout.addWidget(self.status_text)
        content_layout.addSpacing(28)

        self.output_title = QLabel("Output")
        self.output_title.setObjectName("SectionTitle")
        content_layout.addWidget(self.output_title)
        content_layout.addSpacing(5)

        self.output_description = QLabel("Extracted text will appear here.")
        self.output_description.setObjectName("SectionDescription")
        content_layout.addWidget(self.output_description)
        content_layout.addSpacing(10)

        self.output_box = QFrame()
        self.output_box.setObjectName("OutputBox")
        output_layout = QVBoxLayout(self.output_box)
        output_layout.setContentsMargins(16, 16, 16, 14)
        output_layout.setSpacing(10)

        self.output_text = QPlainTextEdit()
        self.output_text.setObjectName("OutputText")
        self.output_text.setPlaceholderText("No text extracted yet.")
        self.output_text.setMinimumHeight(340)
        output_layout.addWidget(self.output_text)

        output_buttons_layout = QHBoxLayout()
        output_buttons_layout.addStretch()

        self.copy_button = QPushButton("Copy")
        self.copy_button.setObjectName("SecondaryButton")
        self.copy_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_button.clicked.connect(self.copy_output)

        self.export_button = QPushButton("Export")
        self.export_button.setObjectName("SecondaryButton")
        self.export_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_button.clicked.connect(self.export_output)

        output_buttons_layout.addWidget(self.copy_button)
        output_buttons_layout.addWidget(self.export_button)
        self.output_buttons = [self.copy_button, self.export_button]
        output_layout.addLayout(output_buttons_layout)
        content_layout.addWidget(self.output_box)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        self.pages = QStackedWidget()
        self.pages.addWidget(scroll)

        build_settings_page(self)
        build_about_page(self)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.pages, 1)

        self.build_strip_widgets()

        self.apply_theme()

        self.build_preprocessing_checks({
            "perspective": False, "illumination": True, "denoise": False,
            "contrast": False, "sharpening": False, "deskew": True,
            "binarize": False, "crop": False, "upscale": False, "background": False,
            "grayscale": False, "denoise_median": False,
            "thresholding": False, "morphology": False,
        })

        self.load_settings()
        self.language_combo.currentIndexChanged.connect(self.on_language_changed)
        self.theme_combo.currentIndexChanged.connect(self.on_theme_changed)
        self.show_report_checkbox.toggled.connect(self.save_settings)
        self.export_dir_edit.editingFinished.connect(self.save_settings)
        self.default_engine_combo.currentIndexChanged.connect(self.on_engine_changed)
        self.default_engine_combo.currentIndexChanged.connect(lambda i: self.update_engine_hint())
        self.default_prep_mode_combo.currentIndexChanged.connect(self.on_default_mode_changed)
        self.update_engine_hint()
        self.clear_output_checkbox.toggled.connect(self.save_settings)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(250)
        self.preview_timer.timeout.connect(self.render_live_preview)

    PREP_ORDER = ["perspective", "illumination", "denoise", "contrast",
                   "sharpening", "deskew", "binarize", "crop", "upscale", "background"]

    def build_preprocessing_checks(self, options_dict):
        self.build_strip_chips(options_dict)

    def on_manual_toggle(self, checked=False):
        if self.updating_checks:
            return
        self.sync_options_from_checks()
        self.schedule_preview()

    def set_mode(self, auto):
        self.auto_mode = auto
        self.auto_mode_button.blockSignals(True)
        self.manual_mode_button.blockSignals(True)
        self.auto_mode_button.setChecked(auto)
        self.manual_mode_button.setChecked(not auto)
        self.auto_mode_button.blockSignals(False)
        self.manual_mode_button.blockSignals(False)
        for w in self.option_widgets.values():
            w.setEnabled(not auto)
        self.update_mode_info_labels()
        self.schedule_preview()

    def on_mode_changed(self, checked=False):
        sender = self.sender()
        if sender is self.auto_mode_button:
            self.set_mode(True)
        elif sender is self.manual_mode_button:
            self.set_mode(False)
        self.save_settings()

    def on_default_mode_changed(self, index):
        self.set_mode(index == 0)
        self.save_settings()

    def reset_preprocessing_options(self):
        if self.preview_source_bgr is None:
            return
        if self.auto_mode:
            self.apply_auto_recommendations()
        else:
            self.updating_checks = True
            defaults = {"perspective": False, "illumination": True, "denoise": False,
                        "contrast": False, "sharpening": False, "deskew": True,
                        "binarize": False, "crop": False, "upscale": False, "background": False}
            for key, w in self.option_widgets.items():
                w.setChecked(defaults.get(key, False))
            self.updating_checks = False
            self.strip_reset_params()
            self.sync_options_from_checks()
            self.schedule_preview()

    def apply_auto_recommendations(self):
        if self.preview_source_bgr is None:
            return
        options, reasons = recommend_preprocessing(self.preview_source_bgr)
        self.last_reasons = reasons
        self.updating_checks = True
        for key, w in self.option_widgets.items():
            w.blockSignals(True)
            w.setChecked(bool(options.get(key, False)))
            w.blockSignals(False)
        self.updating_checks = False
        self.sync_options_from_checks()
        self.update_mode_info_labels()
        self.schedule_preview()

    def update_mode_info_labels(self):
        if self.auto_mode:
            self.params_row.setVisible(False)
            self.selected_strip_key = None
        lang = getattr(Home, "current_language", "English")
        if self.auto_mode:
            if self.last_reasons:
                lines = []
                for r in self.last_reasons:
                    lines.append("• " + (r["fa"] if lang != "English" else r["en"]))
                self.auto_info_label.setText("\n".join(lines))
            else:
                self.auto_info_label.setText("")
            self.manual_info_label.setText("")
        else:
            self.auto_info_label.setText("")
            if lang != "English":
                self.manual_info_label.setText(
                    "گزینه‌ها را به دلخواه فعال / غیرفعال کنید — پیش‌ نمایش پایین‌ تر بلافاصله آپدیت می‌شود.")
            else:
                self.manual_info_label.setText(
                    "Toggle any option — the preview below updates instantly.")
        self.auto_info_label.setVisible(self.auto_mode)
        self.manual_info_label.setVisible(not self.auto_mode)
        self.preprocessing_frame.setVisible(True)

    def schedule_preview(self):
        if not hasattr(self, "preview_timer"):
            return
        self.preview_timer.start()

    def render_live_preview(self):
        if self.preview_source_bgr is None:
            return
        self.sync_options_from_checks()
        source = self.preview_source_bgr
        h, w = source.shape[:2]
        max_preview_side = 1280
        if max(h, w) > max_preview_side:
            scale = max_preview_side / max(h, w)
            source = cv2.resize(
                source,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
        try:
            result, _report = run_preprocessing_pipeline(
                source.copy(), dict(self.preprocessing_options)
            )
        except Exception as exc:
            self.status_text.setPlainText(
                "⚠ Preview error:\n"
                + f"{type(exc).__name__}: {exc}\n"
                + "\n".join(traceback.format_exc().splitlines()[-4:])
            )
            result = source.copy()
        self.show_bgr_in_preview(result)

    def show_bgr_in_preview(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 \
            else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        scaled = QPixmap.fromImage(qimage).scaled(
            900, 320, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.preview_label.setText("")
        self.preview_label.setPixmap(scaled)

    def load_preview_source(self, path):
        self.is_pdf = path.lower().endswith(".pdf")
        if self.is_pdf:
            pdf = pdfium.PdfDocument(path)
            try:
                pil = pdf[0].render(scale=1.5).to_pil()
                self.preview_source_bgr = cv2.cvtColor(
                    np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            finally:
                pdf.close()
        else:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError("تصویر قابل خواندن نیست")
            self.preview_source_bgr = img

    THEMES = {
        "Dark": {
            "window": "#101827", "sidebar": "#07182d", "content": "#101827",
            "card": "#0c1d32", "border": "#1b3d60", "border_soft": "#28547f",
            "card_border": "#17375e", "sep": "#17375e", "hover": "#102b4d",
            "hover2": "#174066", "title": "#f4f7fb", "sub": "#eaf2fc",
            "desc": "#8ba6c5", "muted": "#6887a9", "text": "#dcecff",
            "btn2_bg": "#122d4a", "btn2_fg": "#a9d0ff", "field": "#07182d",
            "upload_bg": "#0c1d32", "accent": "#087ff5", "logo_bg": "#087ff5",
            "side_fg": "#9cc8ff", "status_fg": "#9cc8ff", "typecard": "#0c1d32",
            "typebtn_bg": "#122d4a", "typebtn_fg": "#b9d9ff", "type_border": "#234567",
        },
        "Light": {
            "window": "#f2f5fa", "sidebar": "#ffffff", "content": "#f2f5fa",
            "card": "#ffffff", "border": "#c3d4e8", "border_soft": "#9db9d8",
            "card_border": "#d7e3f0", "sep": "#d7e3f0", "hover": "#e8f1fb",
            "hover2": "#d6e8f9", "title": "#16233b", "sub": "#22314d",
            "desc": "#5a6f8c", "muted": "#8294ab", "text": "#1d2b44",
            "btn2_bg": "#e7eff9", "btn2_fg": "#2a5f9e", "field": "#ffffff",
            "upload_bg": "#ffffff", "accent": "#087ff5", "logo_bg": "#087ff5",
            "side_fg": "#3f6ea8", "status_fg": "#2a5f9e", "typecard": "#ffffff",
            "typebtn_bg": "#e7eff9", "typebtn_fg": "#2a5f9e", "type_border": "#c3d4e8",
        },
    }

    def apply_theme(self):
        theme = self.THEMES[self.theme_combo.currentText()]
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {theme['window']}; }}
            QWidget {{ font-family: "Segoe UI"; font-size: 14px; color: {theme['text']}; }}
            QLabel {{ background: transparent; color: {theme['text']}; }}
            #Sidebar {{ background-color: {theme['sidebar']}; border-right: 1px solid {theme['card_border']}; }}
            #Content {{ background-color: {theme['content']}; }}
            #MainScroll {{ background-color: {theme['content']}; border: none; }}
            #LogoIcon {{
                background-color: {theme['logo_bg']}; color: white; border-radius: 16px;
                font-size: 36px; font-weight: bold;
            }}
            #LogoText {{ color: {theme['title']}; font-size: 34px; font-weight: 700; }}
            #SidebarButton {{
                background-color: transparent; color: {theme['side_fg']}; border: none;
                border-radius: 10px; text-align: left; padding-left: 16px;
                font-size: 18px; font-weight: 500;
            }}
            #SidebarButton:hover {{ background-color: {theme['hover']}; color: {theme['title']}; }}
            #SidebarButtonActive {{
                background-color: {theme['accent']}; color: white; border: none;
                border-radius: 10px; text-align: left; padding-left: 16px;
                font-size: 18px; font-weight: 600;
            }}
            #Separator {{ background-color: {theme['sep']}; }}
            #Version {{ color: {theme['side_fg']}; font-size: 14px; padding-left: 12px; }}
            #SectionTitle {{ color: {theme['title']}; font-size: 28px; font-weight: 700; }}
            #SubsectionTitle {{ color: {theme['sub']}; font-size: 19px; font-weight: 600; }}
            #SectionDescription {{ color: {theme['desc']}; font-size: 14px; }}
            #UploadBox {{
                background-color: {theme['upload_bg']}; border: 2px dashed {theme['border_soft']};
                border-radius: 16px;
            }}
            #UploadIcon {{ color: {theme['accent']}; font-size: 40px; font-weight: bold; }}
            #UploadTitle {{ color: {theme['title']}; font-size: 20px; font-weight: 600; }}
            #UploadDescription {{ color: {theme['desc']}; font-size: 14px; }}
            #PrimaryButton {{
                background-color: {theme['accent']}; color: white; border: none;
                border-radius: 9px; font-size: 15px; font-weight: 600; padding: 8px 16px;
            }}
            #PrimaryButton:hover {{ background-color: #1689fa; }}
            #PrimaryButton:pressed {{ background-color: #066ed5; }}
            #PrimaryButton:disabled {{ background-color: #274766; color: #7c95ad; }}
            #SecondaryButton {{
                background-color: {theme['btn2_bg']}; color: {theme['btn2_fg']};
                border: 1px solid {theme['border_soft']}; border-radius: 8px;
                font-size: 13px; padding: 8px 12px;
            }}
            #SecondaryButton:hover {{ background-color: {theme['hover2']}; color: {theme['title']}; }}
            #MutedLabel {{ color: {theme['muted']}; font-size: 12px; }}
            #SelectedFile {{ color: {theme['side_fg']}; font-size: 13px; }}
            #PreviewFrame, #PreprocessingFrame, #OutputBox {{
                background-color: {theme['card']}; border: 1px solid {theme['border']}; border-radius: 12px;
            }}
            #PreviewLabel {{ color: {theme['muted']}; font-size: 13px; }}
            #TypeCard {{ background-color: {theme['typecard']}; border: 1px solid {theme['type_border']}; border-radius: 12px; }}
            #TypeButton {{
                background-color: {theme['typebtn_bg']}; color: {theme['typebtn_fg']};
                border: 1px solid {theme['border_soft']};
                border-radius: 8px; font-size: 14px; font-weight: 600; padding: 8px;
            }}
            #TypeButton:hover {{ background-color: {theme['hover2']}; }}
            #TypeButton:checked {{ background-color: {theme['accent']}; color: white; border: 1px solid #48a0ff; }}
            QCheckBox {{ color: {theme['text']}; spacing: 10px; font-size: 14px; }}
            QCheckBox::indicator {{ width: 17px; height: 17px; }}
            QCheckBox::indicator:unchecked {{
                background-color: {theme['field']}; border: 1px solid {theme['border_soft']}; border-radius: 4px;
            }}
            QCheckBox::indicator:checked {{
                background-color: {theme['accent']}; border: 1px solid {theme['accent']}; border-radius: 4px;
            }}
            QCheckBox:disabled {{ color: {theme['muted']}; }}
            QComboBox {{
                background-color: {theme['field']}; color: {theme['text']};
                border: 1px solid {theme['border_soft']}; border-radius: 8px; padding: 6px 10px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {theme['card']}; color: {theme['text']};
                selection-background-color: {theme['accent']};
            }}
            QLineEdit {{
                background-color: {theme['field']}; color: {theme['text']};
                border: 1px solid {theme['border_soft']}; border-radius: 8px; padding: 6px 10px;
            }}
            #OutputText {{
                background-color: {theme['field']}; color: {theme['text']}; border: 1px solid {theme['border']};
                border-radius: 8px; padding: 10px; font-size: 14px;
                selection-background-color: {theme['accent']};
            }}
            #StatusText {{
                background-color: {theme['field']}; color: {theme['status_fg']}; border: 1px solid {theme['border']};
                border-radius: 8px; padding: 8px; font-size: 13px;
                selection-background-color: {theme['accent']};
            }}
            QMessageBox {{ background-color: {theme['window']}; }}
        """)
        self.strip_apply_theme(theme)

    I18N = {
        "English": {
            "input_title": "Input",
            "input_description": "Upload an image or PDF",
            "upload_title": "Drag and drop your file or image here",
            "upload_description": "Or browse from your computer",
            "browse": "Browse File",
            "supported": "Supported: PNG * JPG * JPEG * BMP * TIFF * WEBP * PDF",
            "preview_title": "Preview",
            "remove_file": "Remove file",
            "preprocessing_title": "Preprocessing",
            "auto_mode": "Auto",
            "manual_mode": "Manual",
            "reset": "Reset",
            "run": "Run OCR",
            "processing": "Processing...",
            "status_title": "Status",
            "output_title": "Output",
            "output_description": "Extracted text will appear here.",
            "copy": "Copy",
            "export": "Export",
            "preview_placeholder": "Image preview will appear here",
            "preview_failed": "Could not preview this file.",
            "output_placeholder": "No text extracted yet.",
            "status_placeholder": "Processing log will appear here.",
            "no_file": "No file selected",
            "selected_file": "Selected: {name}",
            "engine_hint": "Active engine: {engine}",
            "done_summary": "Done — engine: {engine}\n   confidence: {conf} | words: {words}",
            "prep_summary": "   preprocessing: {items}",
            "prep_on": "on",
            "prep_off": "off",
            "no_text_found": "(no text found)",
            "failed_title": "OCR failed",
            "failed_status": "OCR failed:\n{message}",
            "pdf_note": "PDF: preprocessing preview and Auto analysis run on page 1; OCR runs on all pages.",
            "prep": {
                "perspective": "Correct page perspective",
                "illumination": "Reduce uneven lighting and shadows",
                "denoise": "Reduce image noise",
                "contrast": "Improve text contrast",
                "deskew": "Straighten tilted text",
                "binarize": "Convert to black and white",
                "crop": "Trim unnecessary borders",
                "upscale": "Upscale small text",
                "sharpening": "Sharpen blurry text",
                "background": "Clean up page background",
            },
            "nav": ["⌂    Home", "⚙    Settings", "ⓘ    About"],
            "settings": {
                "general": "General",
                "general_desc": "App-wide settings",
                "language": "Language",
                "theme": "Theme",
                "report": "Display the processing report in the status section",
                "ocr_prefs": "OCR Preferences",
                "ocr_prefs_desc": "Default extraction settings",
                "engine": "OCR engine — default engine",
                "prep_mode": "Preprocessing mode — default mode",
                "output": "Output",
                "output_desc": "Export settings",
                "format": "Format — output format",
                "save_path": "Save path — default folder",
                "ocr_lang": "OCR language — for the Tesseract engine",
                "colab_url": "Colab server URL — ngrok address from the notebook",
                "clear_output": "Clear previous output when selecting a new file",
            },
            "about": {
                "title": "About OCR",
                "t1": "What does this app do?",
                "d1": "This app extracts text from images or PDFs. Drop a file — Auto mode analyzes it and applies the right preprocessing (you can switch to Manual and adjust anything, the preview updates live). Then run any OCR engine to get your text. Output can be copied or exported as TXT/MD.",
                "t2": "OCR engines — which one to pick?",
                "d2": "• Tesseract — fully offline and fast; good for everyday printed text, weaker on handwriting.\n• PaddleOCR — offline with confidence scores; more accurate than Tesseract on printed text.\n• DeepSeek-OCR (Hugging Face) — zero setup; processing runs on a public server, so it is not for sensitive documents but is highly accurate.\n• DeepSeek-OCR (Google Colab) — the most accurate option for sensitive documents; runs on your own Google Colab server.",
                "t3": "Setting up the Colab engine (most accurate)",
                "steps": "1. Open the Colab notebook:\nhttps://colab.research.google.com/drive/1eL9O09O5eP_yrX3JnvEgF7EHv9oa0r-K?usp=sharing\n\n2. From the Runtime menu choose Run all and wait for the model to load (a few minutes).\n\n3. In the output find a line titled PUBLIC URL like:\nhttps://xxxx.ngrok-free.dev\n\n4. Your local server is ready; back to app.\n\n5. On the main page set the engine to DeepSeek-OCR (Google Colab) and hit Run OCR.\n\nNote: every Colab restart changes the URL — repeat steps 2 to 4. Use this engine for private documents",
                "t4": "Contact",
                "copy_link": "Copy link",
                "copy": "Copy",
            },
        },
        "فارسی (Persian)": {
            "input_title": "ورودی",
            "input_description": "یک تصویر یا PDF انتخاب کنید",
            "upload_title": "فایل را اینجا رها کنید",
            "upload_description": "یا از کامپیوتر خود انتخاب کنید",
            "browse": "انتخاب فایل",
            "supported": "فرمت‌های پشتیبانی‌شده: PNG * JPG * JPEG * BMP * TIFF * WEBP * PDF",
            "preview_title": "پیش‌نمایش",
            "remove_file": "حذف فایل",
            "preprocessing_title": "پیش‌پردازش",
            "auto_mode": "خودکار",
            "manual_mode": "دستی",
            "reset": "بازنشانی",
            "run": "اجرا کردن OCR",
            "processing": "در حال پردازش...",
            "status_title": "وضعیت",
            "output_title": "خروجی",
            "output_description": "متن استخراج‌شده اینجا نمایش داده می‌شود.",
            "copy": "کپی",
            "export": "ذخیره",
            "preview_placeholder": "پیش‌نمایش تصویر اینجا نمایش داده می‌شود",
            "preview_failed": "پیش‌نمایش این فایل ممکن نیست.",
            "output_placeholder": "هنوز متنی استخراج نشده است.",
            "status_placeholder": "گزارش پردازش اینجا نمایش داده می‌شود.",
            "no_file": "فایلی انتخاب نشده",
            "selected_file": "انتخاب‌شده: {name}",
            "engine_hint": "موتور فعال: {engine}",
            "done_summary": "انجام شد — موتور: {engine}\n   دقت: {conf} | تعداد کلمات: {words}",
            "prep_summary": "   پیش‌پردازش: {items}",
            "prep_on": "روشن",
            "prep_off": "خاموش",
            "no_text_found": "(متنی پیدا نشد)",
            "failed_title": "خطا در OCR",
            "failed_status": "خطا در OCR:\n{message}",
            "pdf_note": "PDF: پیش‌نمایش پیش‌پردازش و تحلیل Auto روی صفحه‌ی اول انجام می‌شود؛ OCR روی همه‌ی صفحات اجرا می‌شود.",
            "prep": {
                "perspective": "اصلاح زاویه‌ی صفحه",
                "illumination": "رفع نور غیریکنواخت و سایه",
                "denoise": "کاهش نویز تصویر",
                "contrast": "بهبود کنتراست متن",
                "deskew": "صاف کردن متن کج",
                "binarize": "تبدیل به سیاه و سفید",
                "crop": "حذف حاشیه‌های اضافی",
                "upscale": "بزرگ‌نمایی متن ریز",
                "sharpening": "شفاف‌سازی متن تار",
                "background": "پاک‌سازی پس‌زمینه‌ی صفحه",
            },
            "nav": ["⌂    خانه", "⚙    تنظیمات", "ⓘ    درباره"],
            "settings": {
                "general": "عمومی",
                "general_desc": "تنظیمات عمومی برنامه",
                "language": "زبان",
                "theme": "تم",
                "report": "نمایش گزارش پردازش در بخش وضعیت",
                "ocr_prefs": "تنظیمات OCR",
                "ocr_prefs_desc": "تنظیمات پیش‌فرض استخراج متن",
                "engine": "موتور OCR — موتور پیش‌فرض",
                "prep_mode": "حالت پیش‌پردازش — حالت پیش‌فرض",
                "output": "خروجی",
                "output_desc": "تنظیمات خروجی",
                "format": "فرمت — فرمت خروجی",
                "save_path": "مسیر ذخیره — پوشه پیش‌فرض",
                "ocr_lang": "زبان OCR — مخصوص موتور Tesseract",
                "colab_url": "آدرس سرور Colab — همان PUBLIC URL نوتبوک",
                "clear_output": "پاک کردن خروجی قبلی هنگام انتخاب فایل جدید",
            },
            "about": {
                "title": "درباره برنامه",
                "t1": "این برنامه چه می‌کند؟",
                "d1": "این اپلیکیشن متن را از تصویر یا PDF استخراج می‌کند. فایل را رها کنید — حالت Auto تصویر را تحلیل و پیش‌پردازش مناسب را اعمال می‌کند (می‌توانید به حالت دستی بروید و هر گزینه را تغییر دهید؛ پیش‌نمایش بلافاصله به‌روز می‌شود). سپس با هر موتور OCR متن را بگیرید. خروجی قابل کپی و ذخیره در TXT/MD است.",
                "t2": "موتورهای OCR — کدام را انتخاب کنم؟",
                "d2": "• Tesseract — آفلاین - خیلی سریع - کم ترین دقت - مناسب فونت های ساده\n• PaddleOCR — آفلاین - به نسبت موتور tesseract دقیق تر, کند تر - درصد اطمینان بالا\n• DeepSeek-OCR (Hugging Face) — آنلاین - دقت بسیار بالا - پردازش روی سرور عمومی انجام می‌شود بنابراین برای اسناد حساس مناسب نیست\n• DeepSeek-OCR (Google Colab) — آنلاین - دقت بسیار بالا - پردازش روی سرور شخصی شما در Google Colab انجام می‌شود بنابراین قابل استفاده برای اسناد حساس و خصوصی",
                "t3": "راه‌اندازی موتور Colab (دقیق‌ترین حالت)",
                "steps": "۱. لینک نوتبوک Colab را باز کنید:\nhttps://colab.research.google.com/drive/1eL9O09O5eP_yrX3JnvEgF7EHv9oa0r-K?usp=sharing\n\n۲. از منوی Runtime گزینه‌ی Run all را بزنید و صبر کنید تا مدل بالا بیاید (چند دقیقه).\n\n۳. در انتهای خروجی، خطی با عنوان PUBLIC URL به این شکل پیدا می‌شود:\nhttps://xxxx.ngrok-free.dev\n\n۴. این آدرس به معنی راه اندازی سرور شخصی شما با موفقیت است; به برنامه بازگردید.\n\n۵. در صفحه‌ی اصلی، موتور را روی DeepSeek-OCR (Google Colab) بگذارید و Run OCR بزنید.\n\nنکته: هر بار که Colab ری‌استارت شود، URL عوض می‌شود — مرحله‌ی ۲ تا ۴ را تکرار کنید. ",
                "t4": "راه‌های ارتباطی",
                "copy_link": "کپی لینک",
                "copy": "کپی",
            },
        },
    }

    def apply_language(self):
        lang = self.language_combo.currentText()
        Home.current_language = lang
        QApplication.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if lang != "English"
            else Qt.LayoutDirection.LeftToRight)
        texts = self.I18N[lang]
        self.strip_set_language(lang)
        self.input_title.setText(texts["input_title"])
        self.input_description.setText(texts["input_description"])
        self.upload_title.setText(texts["upload_title"])
        self.upload_description.setText(texts["upload_description"])
        self.browse_button.setText(texts["browse"])
        self.supported_formats.setText(texts["supported"])
        self.preview_title.setText(texts["preview_title"])
        self.remove_file_button.setText(texts["remove_file"])
        self.preprocessing_title.setText(texts["preprocessing_title"])
        self.auto_mode_button.setText(texts["auto_mode"])
        self.manual_mode_button.setText(texts["manual_mode"])
        self.reset_options_button.setText(texts["reset"])
        self.run_button.setText(texts["run"] if self.worker is None or not self.worker.isRunning()
                                else texts["processing"])
        self.status_title.setText(texts["status_title"])
        self.output_title.setText(texts["output_title"])
        self.output_description.setText(texts["output_description"])
        self.copy_button.setText(texts["copy"])
        self.export_button.setText(texts["export"])
        self.apply_placeholders_and_labels(texts)
        self.strip_refresh_texts()
        self.update_mode_info_labels()
        st = texts["settings"]
        title_map = {"general": "general", "ocr_prefs": "ocr_prefs", "output": "output"}
        def settings_text(key, default=""):
            try:
                sec, field = key.split(":")
                if field == "title":
                    return st[title_map.get(sec, sec)]
                return st.get(sec + "_desc", st.get(sec, default))
            except Exception:
                return default
        for label, key in getattr(self, "settings_label_refs", []):
            label.setText(settings_text(key))
        self.row_lang.setText(st["language"])
        self.row_theme.setText(st["theme"])
        self.row_engine.setText(st["engine"])
        self.row_mode.setText(st["prep_mode"])
        self.row_lang_ocr.setText(st["ocr_lang"])
        self.row_colab_url.setText(st["colab_url"])
        self.row_format.setText(st["format"])
        self.row_path.setText(st["save_path"])
        self.show_report_checkbox.setText(st["report"])
        self.clear_output_checkbox.setText(st["clear_output"])
        ab = texts["about"]
        self.about_title.setText(ab["title"])
        self.about_t1.setText(ab["t1"])
        self.about_d1.setText(ab["d1"])
        self.about_t2.setText(ab["t2"])
        self.about_d2.setText(ab["d2"])
        self.about_t3.setText(ab["t3"])
        self.about_steps.setText(ab["steps"])
        self.about_t4.setText(ab["t4"])
        self.copy_colab_btn.setText(ab["copy_link"])
        for btn in self.contact_copy_buttons:
            btn.setText(ab["copy"])
        nav = texts["nav"]
        for btn, t in zip([self.home_button, self.settings_button, self.about_button], nav):
            btn.setText(t)

    def apply_placeholders_and_labels(self, texts=None):
        lang = getattr(Home, "current_language", "English")
        texts = texts or self.I18N.get(lang, self.I18N["English"])
        self.output_text.setPlaceholderText(texts["output_placeholder"])
        self.status_text.setPlaceholderText(texts["status_placeholder"])
        pm = self.preview_label.pixmap()
        if pm is None or pm.isNull():
            self.preview_label.setText(texts["preview_placeholder"])
        if self.current_file:
            self.file_label.setText(texts["selected_file"].format(
                name=Path(self.current_file).name))
        else:
            self.file_label.setText(texts["no_file"])
        self.update_engine_hint()

    @staticmethod
    def prep_label(key):
        lang = getattr(Home, "current_language", "English")
        try:
            return Home.I18N[lang]["prep"].get(key, key)
        except Exception:
            return key

    def on_language_changed(self, index):
        self.apply_language()
        self.save_settings()

    def on_theme_changed(self, index):
        self.apply_theme()
        self.save_settings()

    def load_settings(self):
        default_engine = self.settings.value("default_engine", 0, type=int)
        clear_output = self.settings.value("clear_output", True, type=bool)
        theme = self.settings.value("theme", 0, type=int)
        language = self.settings.value("language", 0, type=int)
        export_format = self.settings.value("export_format", 0, type=int)
        export_dir = self.settings.value("export_dir", "", type=str)
        prep_mode = self.settings.value("prep_mode", 0, type=int)

        if not 0 <= default_engine < self.default_engine_combo.count():
            default_engine = 0
        if not 0 <= theme < self.theme_combo.count():
            theme = 0
        if not 0 <= language < self.language_combo.count():
            language = 0
        if not 0 <= export_format < self.export_format_combo.count():
            export_format = 0
        if not 0 <= prep_mode < self.default_prep_mode_combo.count():
            prep_mode = 0

        self.default_engine_combo.setCurrentIndex(default_engine)
        self.clear_output_checkbox.setChecked(clear_output)
        self.theme_combo.setCurrentIndex(theme)
        self.language_combo.setCurrentIndex(language)
        self.export_format_combo.setCurrentIndex(export_format)
        self.export_dir_edit.setText(export_dir)
        ocr_lang = self.settings.value("ocr_lang", 0, type=int)
        colab_url = self.settings.value("colab_url", "", type=str)
        if 0 <= ocr_lang < self.ocr_lang_combo.count():
            self.ocr_lang_combo.setCurrentIndex(ocr_lang)
        self.colab_url_edit.setText(colab_url or self.COLAB_SERVER_URL)
        self.default_prep_mode_combo.setCurrentIndex(prep_mode)
        self.set_mode(prep_mode == 0)
        # apply what was just restored
        self.apply_theme()
        self.apply_language()

    def save_settings(self):
        try:
            self.settings.setValue("default_engine", self.default_engine_combo.currentIndex())
            self.settings.setValue("clear_output", self.clear_output_checkbox.isChecked())
            self.settings.setValue("theme", self.theme_combo.currentIndex())
            self.settings.setValue("language", self.language_combo.currentIndex())
            self.settings.setValue("export_format", self.export_format_combo.currentIndex())
            self.settings.setValue("export_dir", self.export_dir_edit.text())
            self.settings.setValue("prep_mode", self.default_prep_mode_combo.currentIndex())
            self.settings.setValue("ocr_lang", self.ocr_lang_combo.currentIndex())
            self.settings.setValue("colab_url", self.colab_url_edit.text())
            self.settings.sync()
        except AttributeError:
            pass

    def on_engine_changed(self, index):
        self.save_settings()

    def show_page(self, index):
        self.pages.setCurrentIndex(index)
        buttons = [self.home_button, self.settings_button, self.about_button]
        for i, button in enumerate(buttons):
            if i == index:
                button.setObjectName("SidebarButtonActive")
            else:
                button.setObjectName("SidebarButton")
            button.style().unpolish(button)
            button.style().polish(button)

    def browse_file(self):
        file_path, checked = QFileDialog.getOpenFileName(
            self, "Select input file", "",
            "Supported files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pdf);;"
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;PDF files (*.pdf);;All files (*)")
        if file_path:
            self.load_file(file_path)

    def browse_export_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select default export folder")
        if d:
            self.export_dir_edit.setText(d)
            self.save_settings()

    def load_file(self, file_path):
        path = Path(file_path)
        if not path.is_file():
            QMessageBox.warning(self, "File not found", "The selected file could not be found.")
            return
        allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}
        if path.suffix.lower() not in allowed:
            QMessageBox.warning(self, "Unsupported file", "Please select a supported image or PDF file.")
            return

        self.current_file = str(path)
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.file_label.setText(texts["selected_file"].format(name=path.name))
        if self.clear_output_checkbox.isChecked():
            self.output_text.clear()

        try:
            self.load_preview_source(str(path))
        except Exception:
            self.preview_source_bgr = None
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(texts["preview_failed"])
            return

        texts = self.I18N[getattr(Home, "current_language", "English")]
        if self.is_pdf:
            self.auto_info_label.setText(texts.get("pdf_note", ""))
        else:
            self.auto_info_label.setText("")

        if self.auto_mode:
            self.apply_auto_recommendations()
        else:
            self.update_mode_info_labels()
            self.schedule_preview()

    def clear_file(self):
        self.current_file = None
        self.preview_source_bgr = None
        self.last_reasons = []
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.file_label.setText(texts["no_file"])
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.setText(texts["preview_placeholder"])
        self.auto_info_label.setText("")
        self.output_text.clear()

    def run_ocr_placeholder(self):
        if not self.current_file:
            QMessageBox.information(self, "No input", "Please select an image or PDF first.")
            return
        if getattr(self, "worker", None) is not None and self.worker.isRunning():
            QMessageBox.information(self, "Busy", "A job is already running. Please wait.")
            return

        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.run_button.setEnabled(False)
        self.run_button.setText(texts["processing"])
        self.output_text.setPlainText(texts["processing"])
        self.last_ocr_result = None
        self.last_report = None

        engine = {
            0: "tesseract",
            1: "paddle",
            2: "deepseek_hfspace",
            3: "deepseek_cloud",
        }[self.default_engine_combo.currentIndex()]
        server_url = (self.colab_url_edit.text().strip() or self.COLAB_SERVER_URL) \
            if engine == "deepseek_cloud" else None
        self.worker = OcrWorker(self.current_file, dict(self.preprocessing_options),
                                engine=engine, server_url=server_url,
                                ocr_lang=self.ocr_lang_combo.currentText().split(" ")[0])
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.on_ocr_done)
        self.worker.failed.connect(self.on_ocr_failed)
        self.worker.start()

    def on_progress(self, message):
        self.status_text.setPlainText(message)

    def update_engine_hint(self):
        name = self.default_engine_combo.currentText()
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.engine_hint.setText(texts["engine_hint"].format(engine=name))

    def on_ocr_done(self, processed_image, report, ocr_result):
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.run_button.setEnabled(True)
        self.run_button.setText(texts["run"])
        self.last_ocr_result = ocr_result
        self.last_report = report
        self.render_output()

    def render_output(self):
        result = self.last_ocr_result
        report = self.last_report
        if result is None:
            return
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.output_text.setPlainText(result.get("text", "").strip() or texts["no_text_found"])
        conf = result.get("mean_conf")
        conf_str = f"{conf:.1f}%" if isinstance(conf, (int, float)) else "N/A"
        summary_lines = [texts["done_summary"].format(
            engine=result.get("engine", "?"), conf=conf_str,
            words=result.get("word_count", 0))]
        if report:
            sep = " ، " if getattr(Home, "current_language", "English") != "English" else ", "
            items = sep.join(
                f"{self.prep_label(k)}={texts['prep_on'] if v else texts['prep_off']}"
                for k, v in report.items())
            summary_lines.append(texts["prep_summary"].format(items=items))
        self.status_text.setPlainText("\n".join(summary_lines))

    def on_ocr_failed(self, message):
        texts = self.I18N[getattr(Home, "current_language", "English")]
        self.run_button.setEnabled(True)
        self.run_button.setText(texts["run"])
        self.status_text.setPlainText(texts["failed_status"].format(message=message))
        QMessageBox.critical(self, texts["failed_title"], message)

    def copy_output(self):
        text = self.output_text.toPlainText()
        if not text.strip():
            QMessageBox.information(self, "Nothing to copy", "There is no extracted text to copy yet.")
            return
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", "Output text copied to clipboard.")

    def export_output(self):
        text = self.output_text.toPlainText()
        if not text.strip():
            QMessageBox.information(self, "Nothing to export", "There is no extracted text to export yet.")
            return
        fmt = self.export_format_combo.currentText().lower()
        default_dir = self.export_dir_edit.text().strip()
        if not default_dir and self.current_file:
            default_dir = str(Path(self.current_file).parent)
        file_name = f"ocr_output.{fmt}"
        default_path = str(Path(default_dir) / file_name) if default_dir else file_name
        file_path, selected = QFileDialog.getSaveFileName(
            self, "Export extracted text", default_path,
            "Text files (*.txt);;Markdown files (*.md);;All files (*)")
        if not file_path:
            return
        if not Path(file_path).suffix:
            file_path += f".{fmt}"
        try:
            Path(file_path).write_text(text, encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"Could not save the file:\n{exc}")
            return
        QMessageBox.information(self, "Export complete", "The text was exported successfully.")

    def copy_to_clipboard(self, text, what=""):
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", f"{what} copied to clipboard.")

    @staticmethod
    def clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            elif item.layout() is not None:
                Home.clear_layout(item.layout())

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Processing",
                "OCR is still running. Please wait until processing finishes."
            )
            event.ignore()
            return

        self.save_settings()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Home()
    window.show()
    sys.exit(app.exec())
