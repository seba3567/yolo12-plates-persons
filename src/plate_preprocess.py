"""
Preprocesamiento de crops de patentes para mejorar OCR.

Pipeline:
  1. Padding alrededor del crop (margen para no cortar letras en el borde)
  2. Conversion a gris
  3. Auto-contraste (normalize)
  4. Deskew (enderezar si esta rotada) usando Hough
  5. Binarizacion adaptativa (letras negras, fondo blanco)
  6. Upscale 2-3x con Lanczos
  7. Denoise con fastNlMeans
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def add_padding(img: np.ndarray, pad_pct: float = 0.10) -> np.ndarray:
    """Agrega padding alrededor de la imagen (en pixeles proporcionales al menor lado)."""
    h, w = img.shape[:2]
    pad = int(min(h, w) * pad_pct)
    if pad < 4:
        pad = 4
    if len(img.shape) == 3:
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def auto_contrast(gray: np.ndarray) -> np.ndarray:
    """Normaliza el rango dinamico al 0-255 completo."""
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def compute_skew_angle(gray: np.ndarray) -> float:
    """Estima el angulo de rotacion de la patente en grados."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=80,
        minLineLength=max(20, gray.shape[1] // 6),
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0
    angles = []
    # lines shape: (N, 1, 4) -> tomamos (N, 4)
    arr = lines.reshape(-1, 4)
    for line in arr:
        x1, y1, x2, y2 = line
        if x2 == x1:
            continue
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Solo nos importan rotaciones pequenas (no verticales)
        if -30 < ang < 30:
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rota la imagen para corregir el angulo estimado."""
    if abs(angle) < 0.5:
        return gray
    h, w = gray.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def binarize(gray: np.ndarray) -> np.ndarray:
    """Binarizacion adaptativa: letras negras, fondo blanco."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 10,
    )
    return binary


def upscale(img: np.ndarray, target_min_height: int = 80) -> np.ndarray:
    """Aumenta la imagen para que el lado menor tenga al menos target_min_height px."""
    h, w = img.shape[:2]
    if h >= target_min_height:
        return img
    scale = target_min_height / h
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def denoise(img: np.ndarray) -> np.ndarray:
    """Quita ruido preservando bordes."""
    if len(img.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, 8, 8, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, 8, 7, 21)


def preprocess_for_ocr(
    crop: np.ndarray,
    target_min_height: int = 200,
    pad_pct: float = 0.40,
    use_deskew: bool = True,
    use_binarize: bool = False,
) -> np.ndarray:
    """
    Pipeline completo de preprocesamiento para OCR de patentes.
    Devuelve una imagen en escala de grises lista para OCR.

    Defaults optimizados:
      - pad_pct=0.40 (40% de margen) - el bbox del YOLO suele ser ajustado
      - target_min_height=200 (upscale agresivo para OCR)
      - use_binarize=False (binarizar rompe a Tesseract en muchos casos)
    """
    img = add_padding(crop, pad_pct=pad_pct)
    gray = to_grayscale(img)
    gray = auto_contrast(gray)
    if use_deskew:
        angle = compute_skew_angle(gray)
        gray = deskew(gray, angle)
    if use_binarize:
        out = binarize(gray)
    else:
        out = gray
    out = upscale(out, target_min_height=target_min_height)
    return out


def debug_save_steps(crop: np.ndarray, out_dir: Path, name: str = "debug") -> list:
    """Devuelve una lista de (nombre, imagen) con cada paso del pipeline. Util para debug."""
    steps = []
    padded = add_padding(crop, pad_pct=0.10)
    steps.append((f"{name}_01_padded", padded))
    gray = to_grayscale(padded)
    steps.append((f"{name}_02_gray", gray))
    gray = auto_contrast(gray)
    steps.append((f"{name}_03_contrast", gray))
    angle = compute_skew_angle(gray)
    steps.append((f"{name}_04_angle_{angle:.1f}", gray))
    gray = deskew(gray, angle)
    steps.append((f"{name}_05_deskewed", gray))
    binary = binarize(gray)
    steps.append((f"{name}_06_binary", binary))
    final = upscale(binary, target_min_height=80)
    steps.append((f"{name}_07_final", final))
    return steps
