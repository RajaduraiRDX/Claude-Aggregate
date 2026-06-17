# AIMS Research Console

Aggregate Image Measurement System — IIT Madras internship build.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000

## What it measures

### Size (all in mm, calibrated)
- Area, Perimeter, Equivalent diameter
- Feret max / min (rotating caliper)
- Bounding width / height

### Shape
- Circularity (4πA/P²) — 1 = perfect circle
- Aspect ratio, Solidity, Elongation
- Angularity index (0–1) — 0 = smooth, 1 = very angular

### Surface texture
- GLCM contrast, correlation, energy, homogeneity (4 offsets averaged)
- Roughness — Laplacian standard deviation
- Entropy — Shannon entropy of pixel intensity

## Calibration
Set mm/pixel based on your scanner or microscope.
Example: flatbed scanner at 440 dpi → 25.4/440 ≈ 0.058 mm/px

## Output
All results auto-saved to results/results.csv for correlation analysis.
