import cv2
import numpy as np


def read_image(image_path):
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"تصویر قابل خواندن نیست! {image_path}")
    return image


def analyze_illumination_quality(image, grid_size=4):
    if image is None:
        raise ValueError("تصویر ورودی معتبر نیست!")
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1:
        raise ValueError("grid_size باید عدد صحیح و مثبت باشد!")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    height, width = gray.shape
    regional_mean = []

    for row in range(grid_size):
        for col in range(grid_size):
            y_start = row * height // grid_size
            y_end = (row + 1) * height // grid_size
            x_start = col * width // grid_size
            x_end = (col + 1) * width // grid_size

            region = gray[y_start:y_end, x_start:x_end]
            if region.size > 0:
                regional_mean.append(float(np.mean(region)))

    regional_brightness_std = float(np.std(regional_mean)) if regional_mean else 0.0
    verdict = (
        "even"
        if regional_brightness_std < 15
        else ("moderate" if regional_brightness_std < 30 else "uneven")
    )
    return {
        "mean_brightness": float(np.mean(gray)),
        "brightness_std": float(np.std(gray)),
        "regional_brightness_std": regional_brightness_std,
        "verdict": verdict,
    }


def analyze_illumination(image, grid_size=4):
    metrics = analyze_illumination_quality(image, grid_size=grid_size)
    return {
        "mean_brightness": metrics["mean_brightness"],
        "brightness_std": metrics["brightness_std"],
        "regional_brightness_std": metrics["regional_brightness_std"],
    }


def create_morphology_kernel(kernel_size=3, kernel_shape="rect"):
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size < 1:
        raise ValueError("اندازه Kernel باید عدد صحیح و مثبت باشد!")

    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    if kernel_shape not in shape_map:
        raise ValueError(f"شکل Kernel نامعتبر است! {kernel_shape}")

    return cv2.getStructuringElement(shape_map[kernel_shape], (kernel_size, kernel_size))


def preprocess_image(
    image,
    image_type,
    grayscale=False,
    denoise=False,
    thresholding=None,
    morphology=None,
    threshold_value=127,
    adaptive_block_size=11,
    adaptive_c=2,
    morphology_kernel_size=3,
    morphology_iterations=1,
    morphology_kernel_shape="rect",
):
    if image_type not in ("photo", "screenshot", "scan"):
        raise ValueError(f"نوع تصویر نامعتبر است! {image_type}")

    if thresholding not in (None, "binary", "otsu", "adaptive"):
        raise ValueError(f"روش Thresholding نامعتبر است! {thresholding}")

    if isinstance(threshold_value, bool) or not isinstance(threshold_value, int) or not 0 <= threshold_value <= 255:
        raise ValueError("مقدار Thresholding باید یک عدد صحیح بین 0 تا 255 باشد!")

    if (
        isinstance(adaptive_block_size, bool)
        or not isinstance(adaptive_block_size, int)
        or adaptive_block_size <= 1
        or adaptive_block_size % 2 == 0
    ):
        raise ValueError("Adaptive block size باید عدد صحیح فرد و بزرگتر از 1 باشد!")

    if morphology not in (
        None,
        "erode",
        "dilate",
        "opening",
        "closing",
        "gradient",
        "tophat",
        "blackhat",
    ):
        raise ValueError(f"عملیات مورفولوژیک نامعتبر است! {morphology}")

    if isinstance(morphology_iterations, bool) or not isinstance(morphology_iterations, int) or morphology_iterations < 1:
        raise ValueError("تعداد تکرارها باید عدد صحیح و مثبت باشد!")

    if morphology is not None:
        if isinstance(morphology_kernel_size, bool) or not isinstance(morphology_kernel_size, int) or morphology_kernel_size < 1:
            raise ValueError("اندازه Kernel باید عدد صحیح و مثبت باشد!")
        if morphology_kernel_shape not in ("rect", "ellipse", "cross"):
            raise ValueError(f"شکل Kernel نامعتبر است! {morphology_kernel_shape}")

    processed_image = image.copy()

    if grayscale or thresholding is not None:
        if processed_image.ndim == 3:
            processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)

    if denoise:
        processed_image = cv2.medianBlur(processed_image, 3)

    if thresholding == "binary":
        _, processed_image = cv2.threshold(
            processed_image, threshold_value, 255, cv2.THRESH_BINARY
        )
    elif thresholding == "otsu":
        _, processed_image = cv2.threshold(
            processed_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    elif thresholding == "adaptive":
        processed_image = cv2.adaptiveThreshold(
            processed_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            adaptive_block_size,
            adaptive_c,
        )

    if morphology is not None:
        if processed_image.ndim == 3:
            processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)

        kernel = create_morphology_kernel(morphology_kernel_size, morphology_kernel_shape)

        if morphology == "erode":
            processed_image = cv2.erode(
                processed_image, kernel, iterations=morphology_iterations
            )
        elif morphology == "dilate":
            processed_image = cv2.dilate(
                processed_image, kernel, iterations=morphology_iterations
            )
        else:
            operations = {
                "opening": cv2.MORPH_OPEN,
                "closing": cv2.MORPH_CLOSE,
                "gradient": cv2.MORPH_GRADIENT,
                "tophat": cv2.MORPH_TOPHAT,
                "blackhat": cv2.MORPH_BLACKHAT,
            }
            processed_image = cv2.morphologyEx(
                processed_image,
                operations[morphology],
                kernel,
                iterations=morphology_iterations,
            )

    return processed_image


def order_corners(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(d)]
    bottom_left = pts[np.argmax(d)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def find_document_contour(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    best = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.15 * h * w:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    return best


def correct_perspective(image, debug_contour=None):
    contour = find_document_contour(image)
    if debug_contour is not None:
        debug_contour.append(contour)
    if contour is None:
        return image

    corners = order_corners(contour)
    (tl, tr, br, bl) = corners

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    out_w = int(max(width_top, width_bottom))
    out_h = int(max(height_left, height_right))
    if out_w < 50 or out_h < 50:
        return image

    dst = np.array(
        [
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)


def normalize_illumination(image, strength=1.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    k = max(gray.shape) // 15
    if k % 2 == 0:
        k += 1
    k = max(21, k)

    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    background = cv2.medianBlur(background, 21)
    norm = cv2.divide(gray, background, scale=255)

    strength = float(min(max(strength, 0.0), 1.0))
    out = cv2.addWeighted(norm, strength, gray, 1.0 - strength, 0)

    if image.ndim == 3:
        gain = np.divide(out.astype(np.float32), np.maximum(gray.astype(np.float32), 1))
        gain = cv2.GaussianBlur(gain, (0, 0), 8)
        result = image.astype(np.float32) * gain[..., None]
        return np.clip(result, 0, 255).astype(np.uint8)
    return out


def improve_contrast(image, method="clahe", clip=2.5):
    if method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
        if image.ndim == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = clahe.apply(l_chan)
            return cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
        return clahe.apply(image)
    if method == "histeq":
        if image.ndim == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
            y_chan = cv2.equalizeHist(y_chan)
            return cv2.cvtColor(cv2.merge([y_chan, cr_chan, cb_chan]), cv2.COLOR_YCrCb2BGR)
        return cv2.equalizeHist(image)
    raise ValueError(f"روش Contrast نامعتبر است! {method}")


def sharpen(image, amount=1.0):
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    amount = float(min(max(amount, 0.0), 3.0))
    out = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(out, 0, 255).astype(image.dtype) if out.dtype != image.dtype else out


def estimate_skew_angle(gray):
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.medianBlur(inverted, 3)

    h, w = blurred.shape
    scale = 400 / max(1, w)
    small = cv2.resize(
        blurred, (400, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )

    def score_at(img, angle, cx):
        matrix = cv2.getRotationMatrix2D((cx, img.shape[0] / 2), angle, 1.0)
        rotated = cv2.warpAffine(
            img,
            matrix,
            (img.shape[1], img.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        profile = np.sum(rotated, axis=1, dtype=np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    best_angle = 0.0
    best_score = -1.0
    cx = small.shape[1] / 2
    for angle in np.arange(-15, 15.25, 1.0):
        score = score_at(small, angle, cx)
        if score > best_score:
            best_score, best_angle = score, float(angle)
    for angle in np.arange(best_angle - 1.0, best_angle + 1.01, 0.25):
        score = score_at(small, angle, cx)
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_angle


def deskew(image, max_angle=15.0):
    angle = estimate_skew_angle(image)
    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return image, angle

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def denoise_image(image, strength="medium"):
    kernels = {"light": 3, "medium": 5, "strong": 7}
    if strength not in kernels:
        raise ValueError(f"شدت نویزگیری نامعتبر است! {strength}")

    h = image.shape[0]
    k = 3 if h < 300 else kernels[strength]
    if image.ndim == 3:
        return cv2.bilateralFilter(image, k, 75, 75)
    return cv2.medianBlur(image, k)


def run_preprocessing_pipeline(image, options):
    report = {}
    result = image.copy()

    if options.get("perspective"):
        dbg = []
        result = correct_perspective(result, debug_contour=dbg)
        report["perspective"] = (
            "کاغذ شناسایی و صاف شد"
            if dbg and dbg[0] is not None
            else "مرز کاغذ پیدا نشد؛ تصویر دست‌نخورده ماند"
        )

    if options.get("illumination"):
        before = analyze_illumination_quality(result)
        result = normalize_illumination(
            result, strength=float(options.get("illumination_strength", 1.0))
        )
        after = analyze_illumination_quality(result)
        report["illumination"] = (
            f"regional_std: {before['regional_brightness_std']:.1f} → "
            f"{after['regional_brightness_std']:.1f}"
        )

    if options.get("denoise"):
        strength = options.get("denoise_strength", "medium")
        result = denoise_image(result, strength=strength)
        report["denoise"] = f"انجام شد (bilateral/median — {strength})"

    if options.get("contrast"):
        cmethod = options.get("contrast_method", "clahe")
        cclip = float(options.get("contrast_clip", 2.5))
        result = improve_contrast(result, method=cmethod, clip=cclip)
        report["contrast"] = f"{cmethod} (clip={cclip:.1f})" if cmethod == "clahe" else cmethod

    if options.get("sharpening"):
        amount = float(options.get("sharpen_amount", 1.0))
        result = sharpen(result, amount=amount)
        report["sharpening"] = f"unsharp mask (amount={amount:.1f})"

    if options.get("deskew"):
        result, angle = deskew(
            result, max_angle=float(options.get("deskew_max_angle", 15.0))
        )
        report["deskew"] = f"زاویه تشخیصی: {angle:+.2f}°"

    if options.get("upscale"):
        h, w = result.shape[:2]
        factor = float(options.get("upscale_factor", 2.0))
        if max(h, w) * factor <= 5000:
            result = cv2.resize(
                result, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
            )
            report["upscale"] = f"×{factor:.1f}"
        else:
            report["upscale"] = "خروجی بیش از حد بزرگ می‌شد؛ رد شد"

    if options.get("crop"):
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if result.ndim == 3 else result
        _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        ys, xs = np.where(th > 0)
        if len(xs) and len(ys):
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            margin = int(options.get("crop_margin", 10))
            result = result[
                max(0, y0 - margin) : min(result.shape[0], y1 + margin),
                max(0, x0 - margin) : min(result.shape[1], x1 + margin),
            ]
            report["crop"] = "حاشیه‌ها بریده شد"
        else:
            report["crop"] = "محتوایی برای بریدن پیدا نشد"

    if options.get("background"):
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if result.ndim == 3 else result
        if options.get("background_method", "otsu") == "binary":
            bg_val = int(options.get("background_value", 127))
            _, result = cv2.threshold(gray, bg_val, 255, cv2.THRESH_BINARY)
            report["background"] = f"پس‌زمینه سفید شد (binary={bg_val})"
        else:
            _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            report["background"] = "پس‌زمینه سفید شد (Otsu)"

    if options.get("binarize"):
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if result.ndim == 3 else result
        if gray.mean() < 100:
            gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=20)
        if options.get("binarize_method", "otsu") == "binary":
            bin_val = int(options.get("binarize_value", 127))
            _, result = cv2.threshold(gray, bin_val, 255, cv2.THRESH_BINARY)
            report["binarize"] = f"Binary ({bin_val})"
        else:
            _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            report["binarize"] = "Otsu"

    thresholding = None
    morphology = None
    if options.get("thresholding") is True:
        thresholding = options.get("threshold_method") or "otsu"
    if options.get("morphology") is True:
        morphology = options.get("morphology_op") or "closing"
    if thresholding is None and isinstance(options.get("thresholding"), str):
        thresholding = options["thresholding"]
    if morphology is None and isinstance(options.get("morphology"), str):
        morphology = options["morphology"]

    wants_advanced = bool(
        thresholding
        or morphology
        or options.get("grayscale")
        or options.get("denoise_median")
    )
    if wants_advanced:
        before_shape = result.shape
        median_k = int(options.get("median_kernel", 5))
        if options.get("denoise_median"):
            result = cv2.medianBlur(result, median_k)
        result = preprocess_image(
            result,
            image_type="photo",
            grayscale=bool(options.get("grayscale")),
            denoise=False,
            thresholding=thresholding,
            threshold_value=int(options.get("threshold_value", 127)),
            adaptive_block_size=int(options.get("adaptive_block_size", 11)),
            adaptive_c=int(options.get("adaptive_c", 2)),
            morphology=morphology,
            morphology_kernel_size=int(options.get("morphology_kernel_size", 3)),
            morphology_iterations=int(options.get("morphology_iterations", 1)),
        )
        parts = []
        if options.get("grayscale"):
            parts.append("grayscale")
        if options.get("denoise_median"):
            parts.append("median-denoise")
        if thresholding:
            parts.append(f"threshold={thresholding}")
        if morphology:
            parts.append(
                f"morph={morphology}(k={options.get('morphology_kernel_size', 3)},"
                f"i={options.get('morphology_iterations', 1)})"
            )
        shape_note = (
            f" | {before_shape[1]}x{before_shape[0]} → {result.shape[1]}x{result.shape[0]}"
            if len(result.shape) != len(before_shape) or result.shape != before_shape
            else ""
        )
        report["advanced"] = ", ".join(parts) + shape_note

    return result, report


def analyze_image_quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    med = cv2.medianBlur(gray, 3)
    noise_score = float(
        np.median(np.abs(gray.astype(np.float32) - med.astype(np.float32)))
    )

    illum = analyze_illumination_quality(gray)
    return {
        "blur": blur_score,
        "noise": noise_score,
        "illumination_std": illum["regional_brightness_std"],
        "contrast": float(gray.std()),
        "skew": estimate_skew_angle(gray) if max(h, w) >= 600 else 0.0,
        "size": (w, h),
    }


def page_tilt_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.15 * h * w:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    if best is None:
        return False, 0.0
    pts = best.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    w_top = np.linalg.norm(tr - tl)
    w_bot = np.linalg.norm(br - bl)
    h_left = np.linalg.norm(bl - tl)
    h_right = np.linalg.norm(br - tr)
    ratio_w = max(w_top, w_bot) / max(1e-3, min(w_top, w_bot))
    ratio_h = max(h_left, h_right) / max(1e-3, min(h_left, h_right))
    tilt = max(abs(ratio_w - 1.0), abs(ratio_h - 1.0)) * 100.0
    return True, float(tilt)


AUTO_THRESHOLDS = {
    "illumination_std": 20.0,
    "contrast": 40.0,
    "blur": 100.0,
    "noise": 12.0,
    "skew_deg": 1.5,
    "min_size": 1200,
    "keystone_pct": 8.0,
}


def recommend_preprocessing(image):
    m = analyze_image_quality(image)
    options = {
        key: False
        for key in (
            "perspective",
            "illumination",
            "denoise",
            "contrast",
            "sharpening",
            "deskew",
            "binarize",
            "crop",
            "upscale",
            "background",
        )
    }
    reasons = []

    def add(code, en, fa):
        reasons.append({"code": code, "en": en, "fa": fa})

    looks_like_photo = (
        m["illumination_std"] >= AUTO_THRESHOLDS["illumination_std"] * 0.75
        or m["blur"] < AUTO_THRESHOLDS["blur"]
    )
    found, tilt = page_tilt_score(image)
    if found and tilt >= AUTO_THRESHOLDS["keystone_pct"]:
        options["perspective"] = True
        add(
            "perspective",
            f"Page appears tilted in the frame (keystone {tilt:.0f}%) → perspective correction enabled",
            f"کاغذ داخل کادر کج است (انحراف {tilt:.0f}٪) → اصلاح پرسپکتیو فعال شد",
        )
    elif not found and looks_like_photo:
        options["perspective"] = True
        add(
            "perspective",
            "Page boundary not clearly detected in a camera photo → perspective correction enabled as a precaution",
            "مرز کاغذ در عکس دوربینی به‌روشنی پیدا نشد → اصلاح پرسپکتیو فعال شد",
        )

    if m["illumination_std"] >= AUTO_THRESHOLDS["illumination_std"]:
        options["illumination"] = True
        add(
            "illumination",
            f"Uneven lighting detected (std={m['illumination_std']:.0f}) → illumination fix enabled",
            f"نور غیریکنواخت تشخیص داده شد (std={m['illumination_std']:.0f}) → رفع نور فعال شد",
        )
    if m["contrast"] < AUTO_THRESHOLDS["contrast"]:
        options["contrast"] = True
        add(
            "contrast",
            f"Low contrast ({m['contrast']:.0f}) → contrast improvement enabled",
            f"کنتراست پایین است ({m['contrast']:.0f}) → بهبود کنتراست فعال شد",
        )
    if m["blur"] < AUTO_THRESHOLDS["blur"]:
        options["sharpening"] = True
        add(
            "sharpening",
            f"Image looks blurry (score={m['blur']:.0f}) → sharpening enabled",
            f"تصویر تار به نظر می‌رسد (score={m['blur']:.0f}) → شفاف‌سازی فعال شد",
        )
    if m["noise"] > AUTO_THRESHOLDS["noise"]:
        options["denoise"] = True
        add(
            "denoise",
            f"Noticeable noise ({m['noise']:.1f}) → denoise enabled",
            f"نویز قابل توجه است ({m['noise']:.1f}) → نویزگیری فعال شد",
        )
    if abs(m["skew"]) >= AUTO_THRESHOLDS["skew_deg"]:
        options["deskew"] = True
        add(
            "deskew",
            f"Text is tilted ({m['skew']:+.1f}°) → deskew enabled",
            f"متن کج است ({m['skew']:+.1f}°) → صاف‌سازی فعال شد",
        )
    w, h = m["size"]
    if max(w, h) < AUTO_THRESHOLDS["min_size"]:
        options["upscale"] = True
        add(
            "upscale",
            f"Low resolution ({w}×{h}) → upscale enabled",
            f"رزولوشن کم است ({w}×{h}) → بزرگ‌نمایی فعال شد",
        )

    if not reasons:
        add(
            "ok",
            "Image quality looks good — no preprocessing needed. You can still enable options manually.",
            "کیفیت تصویر مناسب است — نیازی به پیش‌پردازش نیست؛ در صورت تمایل گزینه‌ها را دستی فعال کنید",
        )

    return options, reasons