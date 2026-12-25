from paddleocr import PaddleOCR
import cv2
import re

AR2FA = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا"})
JUNK_RE = re.compile(r"[:;.,|/\\\-—_RC\s❖®©®]+")

DET_MODEL = "PP-OCRv5_mobile_det"
REC_MODEL = "arabic_PP-OCRv5_mobile_rec"


def clean_line(line):
    line = line.translate(AR2FA).strip()
    if len(line) >= 3 and JUNK_RE.fullmatch(line):
        return ""
    return line


class PaddleEngine:
    instance = None

    def __init__(self, det_model=DET_MODEL, rec_model=REC_MODEL):
        kwargs = dict(
            text_detection_model_name=det_model,
            text_recognition_model_name=rec_model,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True
        )
        try:
            self._ocr = PaddleOCR(enable_mkldnn=False, **kwargs)
        except Exception:
            # older parameter names
            try:
                self._ocr = PaddleOCR(det_model_dir=None, rec_model_dir=None,
                                     lang="ar", show_log=False, **{})
            except Exception:
                self._ocr = PaddleOCR(lang="ar")
        self._ready = True

    @classmethod
    def get(cls, det_model=DET_MODEL, rec_model=REC_MODEL):
        if cls.instance is None:
            cls.instance = cls(det_model=det_model, rec_model=rec_model)
        return cls.instance

    def parse(self, result):
        texts, scores = [], []
        for res in result:
            data = None
            if hasattr(res, "json"):
                data = res.json
                if isinstance(data, dict) and "res" in data:
                    data = data["res"]
            if isinstance(data, dict) and "rec_texts" in data:
                texts.extend(data.get("rec_texts") or [])
                scores.extend(data.get("rec_scores") or [])
            else:
                for item in (res if isinstance(res, list) else []):
                    if isinstance(item, (list, tuple)) and len(item) >= 2 \
                            and isinstance(item[1], (list, tuple)):
                        t, c = item[1][0], item[1][1]
                        texts.append(t)
                        scores.append(float(c) if c is not None else 0.0)
        return texts, scores

    def ocr(self, image):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        rgb = image[:, :, ::-1]
        result = self._ocr.predict(rgb)
        texts, scores = self.parse(result)

        lines, kept_scores = [], []
        for t, c in zip(texts, scores):
            line = clean_line(str(t))
            if line:
                lines.append(line)
                kept_scores.append(float(c) if c is not None else 0.0)

        words = [w for ln in lines for w in ln.split()]
        mean_conf = (sum(kept_scores) / len(kept_scores) * 100
                     if kept_scores else 0.0)
        return {
            "text": "\n".join(lines),
            "lines": lines,
            "word_count": len(words),
            "mean_conf": round(mean_conf, 1),
            "engine": "paddle",
        }


def run_paddle_ocr(image, det_model=DET_MODEL, rec_model=REC_MODEL):
    return PaddleEngine.get(det_model, rec_model).ocr(image)
