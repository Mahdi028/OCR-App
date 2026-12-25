from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QComboBox, QSlider,
    QWidget, QScrollArea, QSizePolicy,
)

STRIP_ORDER = [
    "perspective", "illumination", "denoise", "contrast", "sharpening",
    "background", "deskew", "upscale", "crop", "binarize",
    "grayscale", "denoise_median", "thresholding", "morphology",
]

STRIP_DEFS = {
    "perspective":    {"params": []},
    "illumination":   {"params": [
        {"kind": "slider", "key": "illumination_strength", "label": "strength",
         "min": 5, "max": 10, "step": 1, "scale": 10, "fmt": "{:.1f}"},
    ]},
    "denoise":        {"params": [
        {"kind": "combo", "key": "denoise_strength", "label": "strength",
         "options": ["light", "medium", "strong"]},
    ]},
    "contrast":       {"params": [
        {"kind": "combo", "key": "contrast_method", "label": "method",
         "options": ["clahe", "histeq"]},
        {"kind": "slider", "key": "contrast_clip", "label": "clip",
         "min": 10, "max": 40, "step": 1, "scale": 10, "fmt": "{:.1f}",
         "only_if": ("contrast_method", "clahe")},
    ]},
    "sharpening":     {"params": [
        {"kind": "slider", "key": "sharpen_amount", "label": "amount",
         "min": 0, "max": 30, "step": 1, "scale": 10, "fmt": "{:.1f}"},
    ]},
    "background":     {"params": [
        {"kind": "combo", "key": "background_method", "label": "method",
         "options": ["otsu", "binary"]},
        {"kind": "slider", "key": "background_value", "label": "value",
         "min": 1, "max": 255, "step": 1,
         "only_if": ("background_method", "binary")},
    ]},
    "deskew":         {"params": [
        {"kind": "slider", "key": "deskew_max_angle", "label": "max angle",
         "min": 5, "max": 30, "step": 1},
    ]},
    "upscale":        {"params": [
        {"kind": "slider", "key": "upscale_factor", "label": "factor",
         "min": 15, "max": 40, "step": 5, "scale": 10, "fmt": "{:.1f}"},
    ]},
    "crop":           {"params": [
        {"kind": "slider", "key": "crop_margin", "label": "margin",
         "min": 0, "max": 60, "step": 5},
    ]},
    "binarize":       {"params": [
        {"kind": "combo", "key": "binarize_method", "label": "method",
         "options": ["otsu", "binary"]},
        {"kind": "slider", "key": "binarize_value", "label": "value",
         "min": 1, "max": 255, "step": 1,
         "only_if": ("binarize_method", "binary")},
    ]},
    "grayscale":      {"params": []},
    "denoise_median": {"params": [
        {"kind": "slider", "key": "median_kernel", "label": "kernel",
         "min": 3, "max": 9, "step": 2},
    ]},
    "thresholding":   {"params": [
        {"kind": "combo", "key": "threshold_method", "label": "method",
         "options": ["binary", "otsu", "adaptive"]},
        {"kind": "slider", "key": "threshold_value", "label": "value",
         "min": 1, "max": 255, "step": 1,
         "only_if": ("threshold_method", "binary")},
        {"kind": "slider", "key": "adaptive_block_size", "label": "block",
         "min": 3, "max": 31, "step": 2,
         "only_if": ("threshold_method", "adaptive")},
        {"kind": "slider", "key": "adaptive_c", "label": "C",
         "min": 1, "max": 10, "step": 1,
         "only_if": ("threshold_method", "adaptive")},
    ]},
    "morphology":     {"params": [
        {"kind": "combo", "key": "morphology_op", "label": "op",
         "options": ["erode", "dilate", "opening", "closing",
                     "gradient", "tophat", "blackhat"]},
        {"kind": "slider", "key": "morphology_kernel_size", "label": "kernel",
         "min": 1, "max": 9, "step": 2},
        {"kind": "slider", "key": "morphology_iterations", "label": "iter",
         "min": 1, "max": 5, "step": 1},
    ]},
}

STRIP_PARAM_DEFAULTS = {
    "illumination_strength": 1.0,
    "denoise_strength": "medium",
    "contrast_method": "clahe",
    "contrast_clip": 2.5,
    "sharpen_amount": 1.0,
    "background_method": "otsu",
    "background_value": 127,
    "deskew_max_angle": 15,
    "upscale_factor": 2.0,
    "crop_margin": 10,
    "binarize_method": "otsu",
    "binarize_value": 127,
    "median_kernel": 5,
    "threshold_method": "otsu",
    "threshold_value": 127,
    "adaptive_block_size": 11,
    "adaptive_c": 2,
    "morphology_op": "closing",
    "morphology_kernel_size": 3,
    "morphology_iterations": 1,
}

# ICONS = {
#     "perspective": "◧", "illumination": "◐", "denoise": "⁂", "contrast": "◑",
#     "sharpening": "✧", "background": "▫", "deskew": "⤢", "upscale": "⤥",
#     "crop": "⧉", "binarize": "▦", "grayscale": "◐", "denoise_median": "⁂",
#     "thresholding": "▤", "morphology": "⊔",
# }

SHORT_NAMES_EN = {
    "perspective": "Perspective", "illumination": "Illumination", "denoise": "Denoise",
    "contrast": "Contrast", "sharpening": "Sharpen", "background": "Background",
    "deskew": "Deskew", "upscale": "Upscale", "crop": "Crop", "binarize": "Binarize",
    "grayscale": "Grayscale", "denoise_median": "Median DN", "thresholding": "Threshold",
    "morphology": "Morphology",
}
SHORT_NAMES_FA = {
    "perspective": "پرسپکتیو", "illumination": "نور غیریکنواخت", "denoise": "حذف نویز",
    "contrast": "کنتراست", "sharpening": "شارپ", "background": "پس‌زمینه",
    "deskew": "صاف‌سازی", "upscale": "بزرگ‌نمایی", "crop": "برش حاشیه",
    "binarize": "سیاه‌سفید", "grayscale": "خاکستری", "denoise_median": "فیلتر میانه",
    "thresholding": "آستانه‌گذاری", "morphology": "مورفولوژی",
}

PARAM_LABELS = {
    "en": {
        "strength": "Strength", "amount": "Amount", "kernel": "Kernel",
        "method": "Method", "op": "Operation", "value": "Value", "block": "Block",
        "C": "C", "iter": "Iterations", "clip": "Clip", "max angle": "Max angle",
        "margin": "Margin", "factor": "Factor",
        "denoise_strength": {"light": "Light", "medium": "Medium", "strong": "Strong"},
        "threshold_method": {"binary": "Binary", "otsu": "Otsu", "adaptive": "Adaptive"},
        "binarize_method": {"otsu": "Otsu", "binary": "Binary"},
        "background_method": {"otsu": "Otsu", "binary": "Binary"},
        "contrast_method": {"clahe": "CLAHE", "histeq": "Histogram EQ"},
        "morphology_op": {"erode": "Erode", "dilate": "Dilate", "opening": "Opening",
                          "closing": "Closing", "gradient": "Gradient",
                          "tophat": "Top-hat", "blackhat": "Black-hat"},
        "steps_active": "{n} of {total} steps active",
        "params_hint": "Click: toggle + select  ·  Right-click: parameters",
        "no_params": "This step runs automatically — no adjustable parameters",
    },
    "fa": {
        "strength": "شدت", "amount": "میزان", "kernel": "کرنل",
        "method": "روش", "op": "عملیات", "value": "آستانه", "block": "بلوک",
        "C": "ثابت", "iter": "تکرار", "clip": "حد برش", "max angle": "حداکثر زاویه",
        "margin": "حاشیه", "factor": "ضریب",
        "denoise_strength": {"light": "ملایم", "medium": "متوسط", "strong": "قوی"},
        "threshold_method": {"binary": "دویی (ثابت)", "otsu": "اوتسو", "adaptive": "تطبیقی"},
        "binarize_method": {"otsu": "اوتسو", "binary": "دویی (ثابت)"},
        "background_method": {"otsu": "اوتسو", "binary": "دویی (ثابت)"},
        "contrast_method": {"clahe": "CLAHE", "histeq": "توزیع هیستوگرام"},
        "morphology_op": {"erode": "فرسایش", "dilate": "اتساع", "opening": "باز‌کردن",
                          "closing": "بستن", "gradient": "گرادیان",
                          "tophat": "کلاه‌بالا", "blackhat": "کلاه‌پایین"},
        "steps_active": "{n} از {total} مرحله فعال",
        "params_hint": "کلیک: انتخاب + روشن / خاموش  ·  راست‌ کلیک: تنظیم پارامترها",
        "no_params": "این مرحله به‌صورت خودکار اجرا می‌شود — پارامتری ندارد",
    },
}


class PipelineStripMixin:
    @staticmethod
    def clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            elif item.layout() is not None:
                PipelineStripMixin.clear_layout(item.layout())

    def build_strip_widgets(self):
        self.strip_params = dict(STRIP_PARAM_DEFAULTS)
        self.selected_strip_key = None
        self.strip_buttons = {}
        self.strip_lang = "en"
        self.strip_theme = {}

        host = QWidget()
        host.setObjectName("StripHost")
        self.strip_host_layout = QHBoxLayout(host)
        self.strip_host_layout.setContentsMargins(2, 2, 2, 2)
        self.strip_host_layout.setSpacing(6)

        self.strip_scroll = QScrollArea()
        self.strip_scroll.setWidgetResizable(True)
        self.strip_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip_scroll.setFixedHeight(82)
        self.strip_scroll.setWidget(host)
        self.strip_scroll.setStyleSheet(
            "QScrollArea{border:none;background:transparent;}")

        self.strip_status_label = QLabel("")
        self.strip_status_label.setObjectName("MutedLabel")

        self.params_row = QWidget()
        self.params_row.setObjectName("StripParams")
        pv = QVBoxLayout(self.params_row)
        pv.setContentsMargins(6, 2, 6, 2)
        pv.setSpacing(4)
        self.params_title = QLabel("")
        self.params_title.setObjectName("SectionDescription")
        self.params_controls_host = QWidget()
        self.params_controls_layout = QHBoxLayout(self.params_controls_host)
        self.params_controls_layout.setContentsMargins(0, 0, 0, 0)
        self.params_controls_layout.setSpacing(10)
        pv.addWidget(self.params_title)
        pv.addWidget(self.params_controls_host)
        self.params_row.setVisible(False)

    def build_strip_chips(self, options_dict):
        self.clear_layout(self.strip_host_layout)
        self.option_widgets = {}
        self.strip_buttons = {}
        for pos, key in enumerate(STRIP_ORDER, start=1):
            if key not in options_dict:
                continue
            btn = QPushButton()
            btn.setProperty("prepKey", key)
            btn.setCheckable(True)
            btn.setChecked(bool(options_dict[key]))
            btn.setEnabled(not self.auto_mode)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(66)
            btn.setMinimumWidth(118)
            btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            btn.customContextMenuRequested.connect(
                lambda p, k=key: self.show_strip_params(k))
            btn.clicked.connect(lambda c=False, k=key: self.on_strip_chip_clicked(k))
            self.strip_host_layout.addWidget(btn)
            self.strip_buttons[key] = (btn, pos)
            self.option_widgets[key] = btn
        self.strip_host_layout.addStretch(1)

        self.clear_layout(self.preprocessing_layout)
        self.preprocessing_layout.addWidget(self.strip_scroll)
        self.preprocessing_layout.addWidget(self.strip_status_label)
        self.preprocessing_layout.addWidget(self.params_row)
        self.strip_refresh_texts()
        self.sync_options_from_checks()

    def strip_style_chip(self, btn, on):
        t = self.strip_theme
        card = t.get("card", "#0c1d32")
        border = t.get("border_soft", "#28547f")
        accent = t.get("accent", "#087ff5")
        on_bg = t.get("chip_on_bg", "#08325f")
        on_border = t.get("chip_on_border", "#48a0ff")
        on_fg = t.get("title", "#f4f7fb")
        off_fg = t.get("sub", "#eaf2fc")
        if on:
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {on_bg}; border: 2px solid {on_border};
                    border-radius: 10px; padding: 4px 6px; color: {on_fg};
                    font-weight: 600;
                }}
                QPushButton:hover {{ border-color: {accent}; }}
                QPushButton:disabled {{ background-color: {card};
                    border: 1px solid {border}; color: #6887a9; font-weight: 400; }}
            """)
        else:
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {card}; border: 1px solid {border};
                    border-radius: 10px; padding: 4px 6px; color: {off_fg};
                }}
                QPushButton:hover {{ border-color: {accent}; }}
                QPushButton:disabled {{ color: #6887a9; }}
            """)

    def strip_chip_text(self, key):
        short = (SHORT_NAMES_FA if self.strip_lang == "fa" else SHORT_NAMES_EN).get(key, key)
        return short

    def strip_refresh_texts(self):
        if not hasattr(self, "strip_buttons") or not self.strip_buttons:
            return
        for key, (btn, pos) in self.strip_buttons.items():
            btn.setText(self.strip_chip_text(key))
            self.strip_style_chip(btn, btn.isChecked())
        if hasattr(self, "strip_status_label"):
            n = sum(1 for b, unused in self.strip_buttons.values() if b.isChecked())
            total = len(self.strip_buttons)
            lbl = PARAM_LABELS[self.strip_lang]
            self.strip_status_label.setText(
                lbl["steps_active"].format(n=n, total=total) + "   ·   " + lbl["params_hint"])
        self.show_strip_params(self.selected_strip_key)

    def strip_set_enabled(self, enabled):
        for btn, unused in self.strip_buttons.values():
            btn.setEnabled(enabled)

    def strip_reset_params(self):
        self.strip_params = dict(STRIP_PARAM_DEFAULTS)
        self.show_strip_params(self.selected_strip_key)

    def strip_apply_theme(self, theme):
        self.strip_theme = dict(theme)
        if not hasattr(self, "strip_buttons") or not self.strip_buttons:
            return
        self.strip_refresh_texts()

    def strip_set_language(self, lang):
        self.strip_lang = "fa" if lang != "English" else "en"
        if not hasattr(self, "strip_buttons") or not self.strip_buttons:
            return
        self.strip_refresh_texts()

    def on_strip_chip_clicked(self, key):
        self.selected_strip_key = key
        btn, pos = self.strip_buttons[key]
        self.strip_style_chip(btn, btn.isChecked())
        self.show_strip_params(key)
        if getattr(self, "updating_checks", False):
            return
        self.sync_options_from_checks()
        self.strip_refresh_texts()
        self.schedule_preview()

    def show_strip_params(self, key):
        if not hasattr(self, "params_row"):
            return
        self.selected_strip_key = key
        if key is None:
            self.params_row.setVisible(False)
            return
        lbl = PARAM_LABELS[self.strip_lang]
        names = SHORT_NAMES_FA if self.strip_lang == "fa" else SHORT_NAMES_EN
        while self.params_controls_layout.count():
            item = self.params_controls_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        specs = STRIP_DEFS.get(key, {}).get("params", [])
        if not specs:
            self.params_title.setText(
                f"{names.get(key, key)}  —  {lbl['no_params']}")
            self.params_controls_host.setVisible(False)
            self.params_row.setVisible(True)
            return
        for spec in specs:
            only_if = spec.get("only_if")
            if only_if and self.strip_params.get(only_if[0]) != only_if[1]:
                continue
            name = QLabel(lbl.get(spec["label"], spec["label"]))
            name.setObjectName("MutedLabel")
            self.params_controls_layout.addWidget(name)
            if spec["kind"] == "combo":
                combo = QComboBox()
                shown = [lbl.get(spec["key"], {}).get(o, o) for o in spec["options"]]
                combo.addItems(shown)
                cur = self.strip_params.get(spec["key"], spec["options"][0])
                if cur in spec["options"]:
                    combo.setCurrentIndex(spec["options"].index(cur))
                combo.currentIndexChanged.connect(
                    lambda i, s=spec, opts=spec["options"]:
                    self.on_strip_param_changed(s["key"], opts[i]))
                combo.setEnabled(not self.auto_mode)
                self.params_controls_layout.addWidget(combo)
            else:
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(spec["min"], spec["max"])
                slider.setSingleStep(spec.get("step", 1))
                slider.setPageStep(spec.get("step", 1) * 2)
                scale = spec.get("scale", 1)
                slider.setValue(int(round(float(
                    self.strip_params.get(spec["key"], spec["min"])) * scale)))
                slider.setFixedWidth(140)
                val = QLabel(self.strip_format_param(spec))
                val.setObjectName("MutedLabel")
                slider.valueChanged.connect(
                    lambda v, s=spec, lab=val:
                    (self.on_strip_param_changed(s["key"], v / s.get("scale", 1)),
                     lab.setText(self.strip_format_param(s))))
                slider.setEnabled(not self.auto_mode)
                self.params_controls_layout.addWidget(slider)
                self.params_controls_layout.addWidget(val)
        self.params_controls_host.setVisible(True)
        self.params_controls_layout.addStretch(1)
        self.params_title.setText(
            f"{names.get(key, key)}  —  {lbl['params_hint']}")
        self.params_row.setVisible(True)

    def strip_format_param(self, spec):
        v = float(self.strip_params.get(spec["key"], spec.get("min", 0)))
        scale = spec.get("scale", 1)
        if scale != 1:
            return spec.get("fmt", "{:.1f}").format(v)
        return str(int(v))

    def on_strip_param_changed(self, key, value):
        self.strip_params[key] = value
        if key in ("threshold_method", "binarize_method",
                   "background_method", "contrast_method"):
            # نمایش/مخفی‌سازی اسلایدرهای وابسته به روش
            self.show_strip_params(self.selected_strip_key)
        self.sync_options_from_checks()
        self.schedule_preview()

    def sync_options_from_checks(self):
        self.preprocessing_options = {
            key: w.isChecked() for key, w in self.option_widgets.items()
        }
        for k, v in self.strip_params.items():
            self.preprocessing_options[k] = v
        if not hasattr(self, "strip_buttons") or not self.strip_buttons:
            return
        for key, (btn, pos) in self.strip_buttons.items():
            on = btn.isChecked()
            self.strip_style_chip(btn, on)
            btn.setText(self.strip_chip_text(key))
        if hasattr(self, "strip_status_label"):
            n = sum(1 for b, unused in self.strip_buttons.values() if b.isChecked())
            total = len(self.strip_buttons)
            lbl = PARAM_LABELS[self.strip_lang]
            self.strip_status_label.setText(
                lbl["steps_active"].format(n=n, total=total) + "   ·   " + lbl["params_hint"])
