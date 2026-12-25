import contextlib
import glob
import os
import shutil
import subprocess
import sys
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

OCR_LANGS = "fas+eng"


COMMON_DIRS = [
    r"C:\Program Files\Tesseract-OCR",
    r"C:\Program Files (x86)\Tesseract-OCR",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR"),
    os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR"),
    os.path.expandvars(r"%ProgramFiles%\Tesseract-OCR"),
    r"C:\ProgramData\chocolatey\lib\tesseract\tools\tesseract",
    os.path.expandvars(r"%USERPROFILE%\scoop\apps\tesseract\current"),
]


def resolve_tesseract_cmd():
    if getattr(sys, "frozen", False):
        bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        bundled_cmd = os.path.join(
            bundle_dir, "Tesseract-OCR", "tesseract.exe"
        )

        if os.path.isfile(bundled_cmd):
            pytesseract.pytesseract.tesseract_cmd = bundled_cmd
            return bundled_cmd

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found

    for d in COMMON_DIRS:
        candidate = os.path.join(d, "tesseract.exe")
        if os.path.isfile(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return candidate

    for root in (r"C:\Program Files", r"C:\Program Files (x86)",
                 os.path.expandvars(r"%LOCALAPPDATA%\Programs")):
        if os.path.isdir(root):
            for hit in glob.glob(os.path.join(root, "**", "tesseract.exe"),
                                 recursive=True):
                pytesseract.pytesseract.tesseract_cmd = hit
                return hit

    return None


TESSERACT_CMD = resolve_tesseract_cmd()


DLL_HINT = (
    "Tesseract crashed on start-up (Windows error 0xC0000139, DLL problem).\n"
    "Fixes, in order of likelihood:\n"
    "1) In CMD run:  \"C:\\Program Files\\Tesseract-OCR\\tesseract.exe\" --version\n"
    "   - If THIS also fails: reinstall Tesseract (latest 64-bit, UB-Mannheim).\n"
    "   - If CMD works but the app fails: an old DLL from another folder on your\n"
    "     PATH (Anaconda, CUDA, ...) shadows tesseract's DLLs. Move\n"
    "     C:\\Program Files\\Tesseract-OCR to the TOP of your system PATH.\n"
    "2) Install the Microsoft Visual C++ Redistributable 2015-2022 (x64)."
)

DLL_BROKEN = False


def tesseract_dir():
    return os.path.dirname(str(pytesseract.pytesseract.tesseract_cmd))


def minimal_path():
    if os.name != "nt":
        return os.environ.get("PATH", "")
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    return os.pathsep.join([
        tesseract_dir(),
        os.path.join(sysroot, "System32"),
        sysroot,
        os.path.join(sysroot, "System32", "Wbem"),
    ])


def clean_env():
    env = dict(os.environ)
    env["PATH"] = minimal_path()
    return env


@contextlib.contextmanager
def maybe_clean_env():
    if DLL_BROKEN:
        old = os.environ.get("PATH", "")
        os.environ["PATH"] = minimal_path()
        try:
            yield
        finally:
            os.environ["PATH"] = old
    else:
        yield


def check_tesseract():
    global DLL_BROKEN

    cmd = pytesseract.pytesseract.tesseract_cmd
    if not cmd or not os.path.isfile(cmd):
        raise RuntimeError(
            "tesseract.exe not found."
        )

    if DLL_BROKEN:
        return
    cmd = str(pytesseract.pytesseract.tesseract_cmd)
    try:
        proc = subprocess.run([cmd, "--version"], capture_output=True, timeout=30)
    except FileNotFoundError:
        raise RuntimeError(
            "tesseract.exe not found.\n"
            "Install Tesseract OCR (UB-Mannheim installer, latest 64-bit, tick "
            "Persian under Additional language data), then either:\n"
            "  - add its install folder to your system PATH, or\n"
            "  - set the environment variable  TESSERACT_CMD  to the full path "
            "of tesseract.exe, e.g.\n"
            "      setx TESSERACT_CMD \"C:\\Program Files\\Tesseract-OCR\\tesseract.exe\"\n"
            "Detected command was: " + str(pytesseract.pytesseract.tesseract_cmd)
        )
    code = proc.returncode & 0xFFFFFFFF
    if proc.returncode != 0 and code == 0xC0000139:
        try:
            ok = subprocess.run([cmd, "--version"], capture_output=True,
                                timeout=30, env=clean_env()).returncode == 0
        except Exception:
            ok = False
        if ok:
            DLL_BROKEN = True
            return
        raise RuntimeError(DLL_HINT)
    if proc.returncode != 0:
        raise RuntimeError(
            f"tesseract.exe exited with status {proc.returncode}.\n{DLL_HINT}"
        )


def to_rgb(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def normalize_ocr_lang(langs):
    aliases = {
        "fa": "fas",
        "FA": "fas",
        "persian": "fas",
        "Persian": "fas",
    }

    parts = langs.split("+")
    parts = [aliases.get(lang.strip(), lang.strip()) for lang in parts]

    return "+".join(parts)


def run_ocr(image, psm=6, langs=OCR_LANGS, min_confidence=0):
    check_tesseract()
    langs = normalize_ocr_lang(langs)
    rgb = to_rgb(image)
    config = f"--oem 3 --psm {int(psm)} -l {langs}"

    with maybe_clean_env():
        data = pytesseract.image_to_data(rgb, config=config, output_type=Output.DICT)

    words = []
    confs = []
    lines = {}

    n = len(data["text"])
    for i in range(n):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])
        if not word or conf < min_confidence:
            continue
        words.append(word)
        confs.append(conf)
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((word, conf))

    with maybe_clean_env():
        text = pytesseract.image_to_string(rgb, config=config)

    line_entries = []
    for key in sorted(lines):
        parts = lines[key]
        line_text = " ".join(w for w, _ in parts)
        line_conf = sum(c for _, c in parts) / len(parts)
        line_entries.append((line_text, line_conf))

    mean_conf = float(np.mean(confs)) if confs else -1.0

    return {
        "text": text,
        "mean_conf": mean_conf,
        "word_count": len(words),
        "lines": line_entries,
    }


def ocr_with_boxes(image, psm=6, langs=OCR_LANGS):
    rgb = to_rgb(image)
    config = f"--oem 3 --psm {int(psm)}"
    with maybe_clean_env():
        data = pytesseract.image_to_data(rgb, lang=langs, config=config,
                                         output_type=Output.DICT)
    boxes = []
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        if not word or float(data["conf"][i]) < 0:
            continue
        x, y, w, h = (data["left"][i], data["top"][i],
                      data["width"][i], data["height"][i])
        boxes.append({
            "word": word,
            "conf": float(data["conf"][i]),
            "box": (x, y, w, h),
        })
    return boxes


def format_ocr_result(result, report=None):
    sections = []

    if report:
        report_lines = "\n".join(
            f"  {k}: {v}" for k, v in report.items()
        )
        sections.append(
            "─── Preprocessing report ───\n" + report_lines
        )

    word_count = result.get("word_count", 0) or 0
    mean_conf = result.get("mean_conf")

    try:
        mean_conf = float(mean_conf)
    except (TypeError, ValueError):
        mean_conf = None

    if mean_conf is not None and np.isfinite(mean_conf) and mean_conf >= 0:
        stats = (
            "─── OCR stats ───\n"
            f"words: {word_count}\n"
            f"mean confidence: {mean_conf:.1f}%"
        )
    else:
        stats = (
            "─── OCR stats ───\n"
            f"words: {word_count}\n"
            "mean confidence: unavailable"
        )

    sections.append(stats)

    extracted_text = result.get("text") or ""

    sections.append(
        "─── Extracted text ───\n"
        + (extracted_text.strip() or "(no text found)")
    )

    return "\n\n".join(sections)
