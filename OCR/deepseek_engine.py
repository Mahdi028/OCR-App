import base64
import os
import re
import tempfile
import time
import requests
from gradio_client import handle_file


class CloudOcrError(Exception):
    pass


_REF_TAG_RE = re.compile(r"<\|ref\|>.*?<\|/det\|>\n?", flags=re.S)


def clean_deepseek_text(text):
    if not text:
        return ""
    text = _REF_TAG_RE.sub("", text)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه")
    return text.strip()


def encode_jpeg(image, quality=95):
    import cv2

    if image is None or getattr(image, "size", 0) == 0:
        raise CloudOcrError("تصویر ورودی خالی یا نامعتبر است!")
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise CloudOcrError("تصویر قابل ارسال نیست!")
    return buf.tobytes()


def parse_json_response(resp, context_name):
    try:
        data = resp.json()
    except ValueError as exc:
        snippet = (resp.text or "").strip().replace("\n", " ")[:200]
        raise CloudOcrError(
            f"پاسخ {context_name} قالب JSON معتبر نداشت "
            f"(HTTP {resp.status_code}): {snippet or 'پاسخ خالی'}"
        ) from exc
    if not isinstance(data, dict):
        raise CloudOcrError(f"ساختار پاسخ {context_name} نامعتبر است.")
    return data


def shape(text, engine):
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    words = [w for ln in lines for w in ln.split()]
    return {
        "text": text or "",
        "mean_conf": None,
        "word_count": len(words),
        "lines": lines,
        "engine": engine,
    }


class DeepSeekCloudClient:
    def __init__(self, server_url, timeout=600):
        url = (server_url or "").strip().rstrip("/")
        if not url:
            raise CloudOcrError("آدرس سرور ابری خالی است.")
        if not url.endswith("/ocr"):
            url += "/ocr"
        self.url = url
        self.timeout = timeout

    def ocr(self, image, prompt="<image>\nFree OCR."):
        payload = {
            "file": ("image.jpg", encode_jpeg(image), "image/jpeg"),
        }
        try:
            resp = requests.post(
                self.url,
                files=payload,
                data={"prompt": prompt},
                timeout=self.timeout,
            )
        except requests.exceptions.ConnectionError as exc:
            raise CloudOcrError(
                "اتصال به سرور ابری برقرار نشد. آدرس ngrok و وضعیت Colab را چک کنید.\n"
                + str(exc)[:250]
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise CloudOcrError(
                "سرور Colab پاسخ نداد (timeout). اگر اولین درخواست بعد از لود مدل است، "
                "یک بار دیگر تلاش کنید یا آدرس/وضعیت نوتبوک را بررسی کنید."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise CloudOcrError(
                "خطای شبکه در ارتباط با سرور Colab:\n" + str(exc)[:250]
            ) from exc

        if resp.status_code != 200:
            raise CloudOcrError(
                f"سرور خطا داد: HTTP {resp.status_code} — {(resp.text or '')[:300]}"
            )

        data = parse_json_response(resp, "سرور Colab")
        raw = data.get("text")
        if raw is None:
            raise CloudOcrError(
                "سرور کلید 'text' را برنگرداند. سلول سرور را در Colab بررسی یا دوباره اجرا کنید."
            )
        text = clean_deepseek_text(str(raw))
        return shape(text, "deepseek_cloud")


class OllamaLocalClient:
    def __init__(
        self,
        base_url="http://localhost:11434",
        model="deepseek-ocr:3b",
        timeout=1800,
    ):
        self.url = base_url.strip().rstrip("/") + "/api/chat"
        self.model = model
        self.timeout = timeout

    def ocr(self, image, prompt="Free OCR."):
        b64 = base64.b64encode(encode_jpeg(image)).decode()
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64],
                }
            ],
        }
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout)
        except requests.exceptions.ConnectionError as exc:
            raise CloudOcrError(
                "Ollama در حال اجرا نیست. برنامه‌ی Ollama را باز کنید "
                "(یا اول `ollama pull deepseek-ocr:3b` را اجرا کنید)."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise CloudOcrError(
                "Ollama خیلی دیر جواب داد. مدل روی CPU کند است؛ "
                "عکس را کوچک‌تر کنید یا timeout را افزایش دهید."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise CloudOcrError(
                "خطای شبکه در ارتباط با Ollama:\n" + str(exc)[:250]
            ) from exc

        if resp.status_code == 404:
            raise CloudOcrError(
                "مدل deepseek-ocr روی Ollama نصب نیست. در خط فرمان اجرا کنید: "
                "ollama pull deepseek-ocr:3b"
            )
        if resp.status_code != 200:
            raise CloudOcrError(
                f"Ollama خطا داد: HTTP {resp.status_code} — {(resp.text or '')[:300]}"
            )

        data = parse_json_response(resp, "Ollama")
        message = data.get("message")
        raw = message.get("content", "") if isinstance(message, dict) else ""
        text = clean_deepseek_text(str(raw))
        return shape(text, "deepseek_ollama")


class HFSpaceClient:
    DEFAULT_SPACE = "khang119966/DeepSeek-OCR-DEMO"

    def __init__(self, space=DEFAULT_SPACE, timeout=300, hf_token=None):
        self.space = space
        self.timeout = timeout
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self._client = None

    def get_client(self):
        if self._client is None:
            try:
                from gradio_client import Client
            except ImportError as exc:
                raise CloudOcrError("کتابخانه‌ی gradio_client نصب نیست.") from exc

            last_exc = None
            for _ in range(3):
                try:
                    try:
                        self._client = Client(self.space, hf_token=self.hf_token)
                    except TypeError:
                        self._client = Client(self.space, token=self.hf_token)
                    return self._client
                except Exception as exc:
                    last_exc = exc
                    time.sleep(2)
            raise CloudOcrError(
                "اتصال به Hugging Face بعد از ۳ تلاش برقرار نشد. "
                "چند دقیقه بعد دوباره تلاش کنید یا از موتور Colab استفاده کنید.\n"
                + str(last_exc)[:200]
            ) from last_exc
        return self._client

    def ocr(self, image, prompt=None):
        client = self.get_client()
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        try:
            tmp.write(encode_jpeg(image))
            tmp.close()
            result = client.predict(
                image=handle_file(tmp.name),
                model_size="Gundam (Recommended)",
                task_type="📝 Free OCR",
                ref_text="",
                api_name="/process_ocr_task",
            )
        except Exception as exc:
            raise CloudOcrError(
                "خطا در پردازش روی Hugging Face (ممکن است صف شلوغ باشد؛ "
                "چند لحظه بعد دوباره تلاش کنید).\n" + str(exc)[:200]
            ) from exc
        finally:
            if os.path.exists(tmp.name):
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass

        raw = result[0] if isinstance(result, (list, tuple)) and result else result
        if raw is None:
            raise CloudOcrError("سرویس Hugging Face خروجی خالی برگرداند.")
        text = clean_deepseek_text(str(raw))
        return shape(text, "deepseek_hfspace")