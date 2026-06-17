"""
AIMS Research Console — app.py
Aggregate Image Measurement System for bond strength research.
Fixes all bugs from v1 and adds GLCM texture + mm-unit output.
"""

from flask import Flask, render_template, request, send_from_directory, jsonify
import os, csv, math
import cv2
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER    = "uploads"
PROCESSED_FOLDER = "processed"
CSV_FILE         = "results/results.csv"

for d in [UPLOAD_FOLDER, PROCESSED_FOLDER, "results"]:
    os.makedirs(d, exist_ok=True)

app.config["UPLOAD_FOLDER"]    = UPLOAD_FOLDER
app.config["PROCESSED_FOLDER"] = PROCESSED_FOLDER

ALLOWED = {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"}

def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


# ── texture helpers ──────────────────────────────────────────────────────────

def glcm_features(patch, levels=16):
    """Pure-NumPy GLCM: contrast, correlation, energy, homogeneity (4 offsets)."""
    offsets = [(1, 0), (0, 1), (1, 1), (1, -1)]
    results = {"contrast": [], "correlation": [], "energy": [], "homogeneity": []}

    for dx, dy in offsets:
        q = (patch.astype(np.float32) * (levels - 1) / 255).astype(np.int32)
        q = np.clip(q, 0, levels - 1)
        g = np.zeros((levels, levels), dtype=np.float64)
        h, w = q.shape
        rs = max(0, -dy); re = h - max(0, dy)
        cs = max(0, -dx); ce = w - max(0, dx)
        src = q[rs:re, cs:ce]; dst = q[rs+dy:re+dy, cs+dx:ce+dx]
        for i, j in zip(src.ravel(), dst.ravel()):
            g[i, j] += 1
        g += g.T
        tot = g.sum()
        if tot > 0:
            g /= tot
        ii, jj = np.mgrid[0:levels, 0:levels]
        contrast    = float(np.sum(g * (ii - jj) ** 2))
        energy      = float(np.sum(g ** 2))
        homogeneity = float(np.sum(g / (1 + np.abs(ii - jj))))
        mu_i  = float(np.sum(ii * g))
        mu_j  = float(np.sum(jj * g))
        sig_i = math.sqrt(max(float(np.sum(g * (ii - mu_i) ** 2)), 1e-9))
        sig_j = math.sqrt(max(float(np.sum(g * (jj - mu_j) ** 2)), 1e-9))
        correlation = float(np.sum(g * (ii - mu_i) * (jj - mu_j)) / (sig_i * sig_j))
        results["contrast"].append(contrast)
        results["correlation"].append(correlation)
        results["energy"].append(energy)
        results["homogeneity"].append(homogeneity)

    return {k: round(float(np.mean(v)), 4) for k, v in results.items()}


def angularity_index(contour, n_points=32):
    """
    Normalised angularity index 0–1.
    0 = perfect circle, 1 = very angular.
    """
    pts = contour.reshape(-1, 2).astype(float)
    if len(pts) < 6:
        return 0.0
    arc = np.cumsum(np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
    total = arc[-1]
    if total < 1e-6:
        return 0.0
    sa  = np.linspace(0, total, n_points, endpoint=False)
    sx  = np.interp(sa, arc, pts[:, 0])
    sy  = np.interp(sa, arc, pts[:, 1])
    smp = np.column_stack([sx, sy])
    v1  = np.roll(smp, -1, axis=0) - smp
    v2  = np.roll(smp, -2, axis=0) - np.roll(smp, -1, axis=0)
    dot   = np.einsum("ij,ij->i", v1, v2)
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    angles   = np.abs(np.arctan2(cross, dot))
    expected = 2 * math.pi / n_points
    ai = float(np.mean(angles) / (expected + 1e-9)) - 1.0
    return round(max(0.0, min(ai, 1.0)), 4)


def feret_diameters(contour):
    """Rotating-caliper Feret max and min (pixels)."""
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(float)
    if len(hull) < 2:
        return 0.0, 0.0
    max_d, min_d = 0.0, float("inf")
    for theta in np.linspace(0, math.pi, 180):
        proj = hull[:, 0] * math.cos(theta) + hull[:, 1] * math.sin(theta)
        d = proj.max() - proj.min()
        max_d = max(max_d, d)
        min_d = min(min_d, d)
    return max_d, min_d


# ── routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    # ── validate inputs ──────────────────────────────────────────────────────
    file = request.files.get("image")
    if not file or file.filename == "" or not allowed(file.filename):
        return render_template("index.html", error="Please upload a valid image file.")

    try:
        mm_per_px = float(request.form.get("mm_per_px", 0.058))
        if mm_per_px <= 0:
            raise ValueError
    except ValueError:
        return render_template("index.html", error="Calibration value must be a positive number.")

    # ── save upload ──────────────────────────────────────────────────────────
    safe_name = file.filename.replace(" ", "_")
    filepath  = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(filepath)

    img = cv2.imread(filepath)
    if img is None:
        return render_template("index.html", error="Could not read image.")

    # ── preprocessing ────────────────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE contrast enhancement
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Bilateral denoising (edge-preserving)
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Save grayscale
    gray_path = os.path.join(PROCESSED_FOLDER, "gray_" + safe_name)
    cv2.imwrite(gray_path, denoised)

    # ── surface ROI detection ────────────────────────────────────────────────
    # Detect the aggregate face (largest bright region after threshold)
    _, thresh = cv2.threshold(
        denoised, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    binary_path = os.path.join(PROCESSED_FOLDER, "binary_" + safe_name)
    cv2.imwrite(binary_path, thresh)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return render_template("index.html", error="No aggregate detected in image.")

    cnt = max(contours, key=cv2.contourArea)

    # ── measurements (pixels first, then convert) ────────────────────────────
    area_px      = cv2.contourArea(cnt)
    perimeter_px = cv2.arcLength(cnt, True)

    if perimeter_px == 0:
        return render_template("index.html", error="Contour perimeter is zero.")

    # Bounding rect
    x, y, w, h = cv2.boundingRect(cnt)

    # Convex hull
    hull      = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)

    # Shape metrics
    circularity = (4 * math.pi * area_px / (perimeter_px ** 2))
    circularity = min(circularity, 1.0)
    aspect_ratio = w / h if h > 0 else 0
    solidity     = area_px / hull_area if hull_area > 0 else 0
    equiv_diam_px = math.sqrt(4 * area_px / math.pi)

    # Feret (rotating caliper)
    feret_max_px, feret_min_px = feret_diameters(cnt)
    elongation = feret_max_px / feret_min_px if feret_min_px > 0 else 1.0

    # Angularity index (0–1)
    ai = angularity_index(cnt)

    # ── mm conversions ───────────────────────────────────────────────────────
    def px2mm(px):  return round(px  * mm_per_px, 3)
    def px2mm2(px): return round(px  * mm_per_px ** 2, 3)

    area_mm2       = px2mm2(area_px)
    perimeter_mm   = px2mm(perimeter_px)
    equiv_diam_mm  = px2mm(equiv_diam_px)
    feret_max_mm   = px2mm(feret_max_px)
    feret_min_mm   = px2mm(feret_min_px)
    width_mm       = px2mm(w)
    height_mm      = px2mm(h)

    # ── GLCM surface texture ─────────────────────────────────────────────────
    roi   = denoised[y:y+h, x:x+w]
    tex   = glcm_features(roi) if roi.size > 16 else {
        "contrast": 0, "correlation": 0, "energy": 0, "homogeneity": 0
    }

    # Simple roughness proxy: std-dev of Laplacian in the ROI
    lap       = cv2.Laplacian(roi, cv2.CV_64F)
    roughness = round(float(lap.std()), 3)

    # Entropy of the ROI
    hist = cv2.calcHist([roi], [0], None, [256], [0, 256]).ravel()
    hist = hist[hist > 0] / hist.sum()
    entropy = round(float(-np.sum(hist * np.log2(hist))), 4)

    # ── annotate output image ────────────────────────────────────────────────
    out = img.copy()

    # Contour (green)
    cv2.drawContours(out, [cnt], -1, (0, 255, 0), 2)
    # Convex hull (red)
    cv2.drawContours(out, [hull], -1, (0, 0, 255), 2)
    # Bounding rect (blue)
    cv2.rectangle(out, (x, y), (x+w, y+h), (255, 0, 0), 2)
    # Feret line (yellow)
    cv2.line(out, (x, y + h//2), (x+w, y + h//2), (0, 255, 255), 2)
    # ROI box (magenta)
    cv2.rectangle(out, (x-2, y-2), (x+w+2, y+h+2), (255, 0, 255), 1)

    processed_path = os.path.join(PROCESSED_FOLDER, safe_name)
    cv2.imwrite(processed_path, out)

    # Gradient map
    grad_x = cv2.Sobel(denoised, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(denoised, cv2.CV_64F, 0, 1, ksize=3)
    grad   = cv2.magnitude(grad_x, grad_y)
    grad   = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(PROCESSED_FOLDER, "grad_" + safe_name), grad)

    # LBP map
    lbp = np.zeros_like(denoised)
    for i in range(1, denoised.shape[0]-1):
        for j in range(1, denoised.shape[1]-1):
            center = denoised[i, j]
            code   = 0
            nbrs   = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
            for bit, (di, dj) in enumerate(nbrs):
                if denoised[i+di, j+dj] >= center:
                    code |= (1 << bit)
            lbp[i, j] = code
    cv2.imwrite(os.path.join(PROCESSED_FOLDER, "lbp_" + safe_name), lbp)

    # ── save to CSV ──────────────────────────────────────────────────────────
    headers = [
        "Image", "mm_per_px",
        "Area_mm2", "Perimeter_mm", "Equiv_Diameter_mm",
        "Feret_Max_mm", "Feret_Min_mm", "Width_mm", "Height_mm",
        "Circularity", "Aspect_Ratio", "Solidity", "Elongation",
        "Angularity_Index",
        "GLCM_Contrast", "GLCM_Correlation", "GLCM_Energy", "GLCM_Homogeneity",
        "Roughness", "Entropy"
    ]
    file_exists = os.path.isfile(CSV_FILE)

    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow([
            safe_name, mm_per_px,
            area_mm2, perimeter_mm, equiv_diam_mm,
            feret_max_mm, feret_min_mm, width_mm, height_mm,
            round(circularity, 4), round(aspect_ratio, 4),
            round(solidity, 4), round(elongation, 4),
            ai,
            tex["contrast"], tex["correlation"], tex["energy"], tex["homogeneity"],
            roughness, entropy
        ])

    # ── render ───────────────────────────────────────────────────────────────
    return render_template(
        "index.html",
        filename        = safe_name,
        mm_per_px       = mm_per_px,
        area            = area_mm2,
        perimeter       = perimeter_mm,
        equiv_diameter  = equiv_diam_mm,
        feret_max       = feret_max_mm,
        feret_min       = feret_min_mm,
        width           = width_mm,
        height          = height_mm,
        circularity     = round(circularity, 4),
        aspect_ratio    = round(aspect_ratio, 4),
        solidity        = round(solidity, 4),
        elongation      = round(elongation, 4),
        angularity      = ai,
        glcm_contrast   = tex["contrast"],
        glcm_correlation= tex["correlation"],
        glcm_energy     = tex["energy"],
        glcm_homogeneity= tex["homogeneity"],
        roughness       = roughness,
        entropy         = entropy,
    )


@app.route("/uploads/<filename>")
def uploads(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/processed/<filename>")
def processed(filename):
    return send_from_directory(PROCESSED_FOLDER, filename)


@app.route("/results/results.csv")
def download_csv():
    return send_from_directory("results", "results.csv", as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
