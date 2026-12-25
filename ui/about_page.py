from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QScrollArea, QPushButton,
)
from ui.contact_info import (
    CONTACT_PHONE, CONTACT_TELEGRAM, CONTACT_EMAIL, CONTACT_GITHUB,
)


def build_about_page(home):
    about_page = QWidget()
    about_scroll = QScrollArea()
    about_scroll.setWidgetResizable(True)
    about_scroll.setFrameShape(QFrame.Shape.NoFrame)
    about_inner = QWidget()
    about_layout = QVBoxLayout(about_inner)
    about_layout.setContentsMargins(38, 30, 38, 32)
    about_layout.setSpacing(0)

    home.about_title = QLabel("About OCR")
    home.about_title.setObjectName("SectionTitle")
    about_layout.addWidget(home.about_title)
    about_layout.addSpacing(16)

    def about_card():
        f = QFrame()
        f.setObjectName("PreprocessingFrame")
        lay = QVBoxLayout(f)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(8)
        about_layout.addWidget(f)
        about_layout.addSpacing(18)
        return lay

    l1 = about_card()
    home.about_t1 = QLabel("این برنامه چه می‌کند؟")
    home.about_t1.setObjectName("SubsectionTitle")
    l1.addWidget(home.about_t1)
    home.about_d1 = QLabel("")
    home.about_d1.setObjectName("SectionDescription")
    home.about_d1.setWordWrap(True)
    l1.addWidget(home.about_d1)

    l2 = about_card()
    home.about_t2 = QLabel("موتورهای OCR — کدام را انتخاب کنم؟")
    home.about_t2.setObjectName("SubsectionTitle")
    l2.addWidget(home.about_t2)
    home.about_d2 = QLabel("")
    home.about_d2.setObjectName("SectionDescription")
    home.about_d2.setWordWrap(True)
    l2.addWidget(home.about_d2)

    l3 = about_card()
    home.about_t3 = QLabel("راه‌اندازی موتور Colab (دقیق‌ترین حالت)")
    home.about_t3.setObjectName("SubsectionTitle")
    l3.addWidget(home.about_t3)
    home.about_steps = QLabel("")
    home.about_steps.setObjectName("SectionDescription")
    home.about_steps.setWordWrap(True)
    home.about_steps.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    l3.addWidget(home.about_steps)

    home.colab_link_row = QHBoxLayout()
    home.colab_link_label = QLabel(home.COLAB_NOTEBOOK_URL)
    home.colab_link_label.setObjectName("SelectedFile")
    home.colab_link_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    home.copy_colab_btn = QPushButton("Copy link")
    home.copy_colab_btn.setObjectName("SecondaryButton")
    home.copy_colab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    home.copy_colab_btn.clicked.connect(
        lambda: home.copy_to_clipboard(home.COLAB_NOTEBOOK_URL, "Colab link"))
    home.colab_link_row.addWidget(home.colab_link_label, 1)
    home.colab_link_row.addWidget(home.copy_colab_btn)
    l3.addLayout(home.colab_link_row)

    l4 = about_card()
    home.about_t4 = QLabel("راه‌های ارتباطی")
    home.about_t4.setObjectName("SubsectionTitle")
    l4.addWidget(home.about_t4)

    home.contact_value_labels = []
    home.contact_copy_buttons = []

    def contact_row(label, value, plain):
        row = QHBoxLayout()
        k = QLabel(label)
        k.setObjectName("MutedLabel")
        k.setFixedWidth(120)
        v = QLabel(value)
        v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.setOpenExternalLinks(True)
        btn = QPushButton("Copy")
        btn.setObjectName("SecondaryButton")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(
            lambda checked=False, val=plain, lab=label: home.copy_to_clipboard(val, lab))
        row.addWidget(k)
        row.addWidget(v, 1)
        row.addWidget(btn)
        l4.addLayout(row)
        home.contact_value_labels.append(v)
        home.contact_copy_buttons.append(btn)

    home.contact_rows_data = [
        ("Phone:", f'<a href="{CONTACT_PHONE}">{CONTACT_PHONE}</a>', CONTACT_PHONE),
        ("Telegram:", f'<a href="{CONTACT_TELEGRAM}">{CONTACT_TELEGRAM}</a>', CONTACT_TELEGRAM),
        ("Email:", f'<a href="{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>', CONTACT_EMAIL),
        ("GitHub:", f'<a href="{CONTACT_GITHUB}">{CONTACT_GITHUB}</a>', CONTACT_GITHUB),
    ]
    for label, value, plain in home.contact_rows_data:
        contact_row(label, value, plain)

    about_scroll.setWidget(about_inner)

    page_layout = QVBoxLayout(about_page)
    page_layout.setContentsMargins(0, 0, 0, 0)
    page_layout.addWidget(about_scroll)

    home.pages.addWidget(about_page)
    return about_page
