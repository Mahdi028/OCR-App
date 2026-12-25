from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QScrollArea,
    QComboBox, QCheckBox, QLineEdit, QFormLayout, QPushButton,
)


def build_settings_page(home):
    settings_page = QWidget()
    settings_scroll = QScrollArea()
    settings_scroll.setWidgetResizable(True)
    settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
    settings_inner = QWidget()
    settings_layout = QVBoxLayout(settings_inner)
    settings_layout.setContentsMargins(48, 32, 48, 32)
    settings_layout.setSpacing(0)

    settings_title = QLabel("Settings")
    settings_title.setObjectName("SectionTitle")
    settings_layout.addWidget(settings_title)
    settings_layout.addSpacing(20)

    home.settings_label_refs = []

    def section(title, desc, key=None):
        box = QVBoxLayout()
        t = QLabel(title)
        t.setObjectName("SubsectionTitle")
        box.addWidget(t)
        d = QLabel(desc)
        d.setObjectName("SectionDescription")
        box.addWidget(d)
        box.addSpacing(8)
        settings_layout.addLayout(box)
        if key:
            home.settings_label_refs.append((t, key + ":title"))
            home.settings_label_refs.append((d, key + ":desc"))

    def card():
        f = QFrame()
        f.setObjectName("PreprocessingFrame")
        form = QFormLayout(f)
        form.setContentsMargins(20, 16, 20, 16)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(14)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        settings_layout.addWidget(f)
        settings_layout.addSpacing(20)
        return form

    section("General", "تنظیمات عمومی", key="general")
    gl = card()
    home.language_combo = QComboBox()
    home.language_combo.addItems(["English", "فارسی (Persian)"])
    home.language_combo.setFixedWidth(280)
    home.row_lang = QLabel("Language — زبان"); gl.addRow(home.row_lang, home.language_combo)

    home.theme_combo = QComboBox()
    home.theme_combo.addItems(["Dark", "Light"])
    home.theme_combo.setFixedWidth(280)
    home.row_theme = QLabel("Theme — تم"); gl.addRow(home.row_theme, home.theme_combo)

    home.show_report_checkbox = QCheckBox("Display the processing report in the status section")
    home.show_report_checkbox.setChecked(True)
    gl.addRow("", home.show_report_checkbox)

    section("Default", "تنظیمات پیش‌ فرض", key="ocr_prefs")
    ol = card()
    home.default_engine_combo = QComboBox()
    home.default_engine_combo.addItems([
        "Tesseract",
        "PaddleOCR",
        "DeepSeek-OCR (Hugging Face)",
        "DeepSeek-OCR (Google Colab)"
    ])
    home.default_engine_combo.setFixedWidth(280)
    home.row_engine = QLabel("OCR engine — موتور پیش‌ فرض"); ol.addRow(home.row_engine, home.default_engine_combo)

    home.default_prep_mode_combo = QComboBox()
    home.default_prep_mode_combo.addItems(["Auto", "Manual"])
    home.default_prep_mode_combo.setFixedWidth(280)
    home.row_mode = QLabel("Preprocessing mode — حالت پیش‌پردازش"); ol.addRow(home.row_mode, home.default_prep_mode_combo)

    home.row_lang_ocr = QLabel("OCR language — زبان OCR")
    home.ocr_lang_combo = QComboBox()
    home.ocr_lang_combo.addItems(["FA+ENG (Persian + English)", "ENG (English only)", "FA (Persian only)"])
    home.ocr_lang_combo.setFixedWidth(280)
    ol.addRow(home.row_lang_ocr, home.ocr_lang_combo)
    home.ocr_lang_combo.currentIndexChanged.connect(home.save_settings)

    home.row_colab_url = QLabel("Colab server URL — آدرس سرور Colab")
    home.colab_url_edit = QLineEdit()
    home.colab_url_edit.setPlaceholderText("https://xxxx.ngrok-free.dev")
    home.colab_url_edit.setFixedWidth(280)
    home.colab_url_edit.textChanged.connect(home.save_settings)
    # ol.addRow(home.row_colab_url, home.colab_url_edit)

    section("Output", "تنظیمات خروجی", key="output")
    out = card()
    home.export_format_combo = QComboBox()
    home.export_format_combo.addItems(["TXT", "MD"])
    home.export_format_combo.setFixedWidth(280)
    home.row_format = QLabel("Format — فرمت خروجی"); out.addRow(home.row_format, home.export_format_combo)
    home.export_format_combo.currentIndexChanged.connect(home.save_settings)

    dir_row = QWidget()
    dir_lay = QHBoxLayout(dir_row)
    dir_lay.setContentsMargins(0, 0, 0, 0)
    home.export_dir_edit = QLineEdit()
    home.export_dir_edit.setPlaceholderText("Same folder as the input file")
    dir_lay.addWidget(home.export_dir_edit, 1)
    home.browse_dir_button = QPushButton("Browse")
    home.browse_dir_button.setObjectName("SecondaryButton")
    home.browse_dir_button.setCursor(Qt.CursorShape.PointingHandCursor)
    home.browse_dir_button.clicked.connect(home.browse_export_dir)
    dir_lay.addWidget(home.browse_dir_button)
    home.row_path = QLabel("Save path — مسیر ذخیره"); out.addRow(home.row_path, dir_row)

    home.clear_output_checkbox = QCheckBox(
        "Clear previous output when selecting a new file"
    )
    home.clear_output_checkbox.setChecked(True)
    out.addRow("", home.clear_output_checkbox)

    settings_layout.addStretch()

    settings_layout.addStretch()
    settings_scroll.setWidget(settings_inner)
    settings_page_lay = QVBoxLayout(settings_page)
    settings_page_lay.setContentsMargins(0, 0, 0, 0)
    settings_page_lay.addWidget(settings_scroll)
    home.pages.addWidget(settings_page)
    return settings_page
