from pathlib import Path
import traceback
import cv2
import numpy as np
import pypdfium2 as pdfium
from PySide6.QtCore import QThread, Signal
from OCR.app_logger import get_logger
from OCR.deepseek_engine import CloudOcrError, DeepSeekCloudClient, HFSpaceClient
from OCR.paddle_engine import run_paddle_ocr
from OCR.preprocessing_engine import run_preprocessing_pipeline
from OCR.tesseract_engine import run_ocr

log = get_logger(__name__)


def normalize_engine_result(res, engine):
    if not isinstance(res, dict):
        raise RuntimeError(f"خروجی موتور {engine} نامعتبر است.")
    text = str(res.get("text") or "")
    lines = res.get("lines")
    if not isinstance(lines, list):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    word_count = res.get("word_count")
    if not isinstance(word_count, int):
        word_count = len([w for ln in text.splitlines() for w in ln.split()])
    out = {
        "text": text,
        "lines": lines,
        "word_count": word_count,
        "mean_conf": res.get("mean_conf"),
        "engine": res.get("engine") or engine,
    }
    if res.get("status_note"):
        out["status_note"] = res["status_note"]
    return out


class OcrWorker(QThread):
    finished_ok = Signal(object, dict, object)
    progress = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        file_path,
        options,
        parent=None,
        engine="tesseract",
        server_url=None,
        ocr_lang="fas+eng",
    ):
        super().__init__(parent)
        self.file_path = file_path
        self.options = options
        self.engine = engine
        self.server_url = server_url
        self.ocr_lang = ocr_lang or "fas+eng"

    def load_image(self, path):
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("تصویر قابل خواندن نیست!")
        h, w = image.shape[:2]
        max_side = 1600
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            image = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        return image

    def load_pdf_pages(self, path):
        pdf = pdfium.PdfDocument(path)
        try:
            total = len(pdf)
            n = min(total, 50)
            if total > n:
                self.progress.emit(
                    f"⚠️ PDF شما {total} صفحه دارد؛ فقط {n} صفحه اول پردازش می‌شود."
                )
            pages = []
            for i in range(n):
                bitmap = pdf[i].render(scale=1.5)
                pil = bitmap.to_pil()
                pages.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
            return pages
        finally:
            pdf.close()

    def run_tesseract(self, processed):
        self.progress.emit("در حال تشخیص متن (Tesseract)...")
        best = None
        for psm in (6, 11):
            res = run_ocr(processed, psm=psm, langs=self.ocr_lang)
            res["psm"] = psm
            res["engine"] = "tesseract"

            confidence = res.get("mean_conf")
            confidence = confidence if isinstance(confidence, (int, float)) else 0
            score = res.get("word_count", 0) * max(confidence, 0)

            best_confidence = (
                best.get("mean_conf")
                if best is not None and isinstance(best.get("mean_conf"), (int, float))
                else 0
            )
            best_score = (
                best.get("word_count", 0) * max(best_confidence, 0)
                if best is not None
                else -1
            )
            if best is None or score > best_score:
                best = res
        return normalize_engine_result(best, "tesseract")

    def run_cloud(self, processed):
        if not self.server_url:
            raise CloudOcrError(
                "آدرس سرور ابری تنظیم نشده. از منوی Settings آدرس Colab را وارد کنید."
            )
        self.progress.emit(
            "در حال ارسال تصویر به سرور DeepSeek-OCR (Google Colab)..."
        )
        client = DeepSeekCloudClient(self.server_url)
        return normalize_engine_result(client.ocr(processed), "deepseek_cloud")

    def run_paddle(self, processed):
        self.progress.emit("در حال تشخیص با PaddleOCR...")
        return normalize_engine_result(run_paddle_ocr(processed), "paddle")

    def run_hfspace(self, processed):
        self.progress.emit(
            "در حال ارسال تصویر به سرور DeepSeek-OCR (Hugging Face)..."
        )
        client = HFSpaceClient()
        try:
            return normalize_engine_result(client.ocr(processed), "deepseek_hfspace")
        except CloudOcrError as exc:
            log.warning("HF Space unavailable: %s", exc)
            msg = "Error!"
            self.progress.emit(msg)
            return normalize_engine_result(
                {
                    "text": "",
                    "lines": [],
                    "word_count": 0,
                    "mean_conf": None,
                    "engine": "deepseek_hfspace",
                    "status_note": msg,
                },
                "deepseek_hfspace",
            )

    ENGINE_RUNNERS = {
        "deepseek_cloud": "run_cloud",
        "paddle": "run_paddle",
        "deepseek_hfspace": "run_hfspace",
        "tesseract": "run_tesseract",
    }

    def run_one(self, processed):
        runner = self.ENGINE_RUNNERS.get(self.engine)
        if runner is None:
            raise ValueError(f"موتور ناشناخته: {self.engine}")
        return getattr(self, runner)(processed)

    def run(self):
        log.info("OCR start | engine=%s file=%s", self.engine, self.file_path)
        try:
            suffix = Path(self.file_path).suffix.lower()
            if suffix == ".pdf":
                pages = self.load_pdf_pages(self.file_path)
                self.progress.emit(f"PDF با {len(pages)} صفحه — شروع پردازش...")
                all_lines, total_words, confs = [], 0, []
                first_processed, first_report = None, None
                for i, page in enumerate(pages, 1):
                    self.progress.emit(f"صفحه {i} از {len(pages)}: پیش‌پردازش...")
                    processed, report = run_preprocessing_pipeline(page, self.options)
                    if first_processed is None:
                        first_processed, first_report = processed, report
                    self.progress.emit(f"صفحه {i} از {len(pages)}: تشخیص متن...")
                    try:
                        res = self.run_one(processed)
                    except Exception as page_exc:
                        raise RuntimeError(
                            f"خطا در صفحه {i} از {len(pages)}: {page_exc}"
                        ) from page_exc
                    all_lines.append(res["text"])
                    total_words += res["word_count"]
                    if isinstance(res.get("mean_conf"), (int, float)) and res["mean_conf"] >= 0:
                        confs.append(res["mean_conf"])
                log.info("PDF done | pages=%d words=%d", len(pages), total_words)
                best = {
                    "text": "\n\n".join(all_lines),
                    "lines": [ln for t in all_lines for ln in t.splitlines()],
                    "word_count": total_words,
                    "mean_conf": round(sum(confs) / len(confs), 1) if confs else None,
                    "engine": self.engine,
                }
                self.finished_ok.emit(first_processed, first_report, best)
            else:
                image = self.load_image(self.file_path)
                self.progress.emit("در حال پیش‌پردازش...")
                processed, report = run_preprocessing_pipeline(image, self.options)
                best = self.run_one(processed)
                log.info(
                    "OCR done | engine=%s words=%s conf=%s",
                    self.engine,
                    best.get("word_count"),
                    best.get("mean_conf"),
                )
                self.finished_ok.emit(processed, report, best)
        except Exception as exc:
            tb = traceback.format_exc(limit=3)
            log.exception("OCR failed | engine=%s file=%s", self.engine, self.file_path)
            self.failed.emit(f"{exc}\n\nجزئیات فنی:\n{tb[-600:]}")


PreprocessWorker = OcrWorker