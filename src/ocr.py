"""
OCR engines para patentes. Wrapper con soporte para EasyOCR y Tesseract,
y un selector que devuelve el mejor resultado de los dos.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np

from .plate_preprocess import preprocess_for_ocr


# Whitelist de caracteres para patentes chilenas
PLATE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Patentes chilenas posibles
PLATE_RE_CHILE = re.compile(r"^[A-Z]{2,4}[\s\-\.]?[0-9]{2,4}$")


def _normalize(text: str) -> str:
    """Mayus + solo chars de patente + espacios/guiones/puntos."""
    if not text:
        return ""
    t = text.upper()
    t = re.sub(r"[^A-Z0-9\-\s\.]", "", t)
    return t.strip()


def _score_plate(text: str) -> float:
    """Score: que tan 'plausible' es una patente (0-1)."""
    if not text:
        return 0.0
    cleaned = re.sub(r"[\s\-\.]", "", text)
    if not (4 <= len(cleaned) <= 8):
        return 0.0
    # Debe tener al menos una letra y al menos un numero
    has_letter = any(c.isalpha() for c in cleaned)
    has_digit = any(c.isdigit() for c in cleaned)
    if not (has_letter and has_digit):
        return 0.0
    # Bonus si matchea regex chilena
    if PLATE_RE_CHILE.match(text):
        return 1.0
    # Score proporcional al largo
    return 0.5


# ---------- EasyOCR ----------

_easy_reader = None


def _get_easy_reader(langs: List[str] = None):
    global _easy_reader
    if _easy_reader is None:
        import easyocr  # type: ignore
        if langs is None:
            langs = ["en", "es"]
        _easy_reader = easyocr.Reader(langs, gpu=False, verbose=False)
    return _easy_reader


def ocr_easy(crop: np.ndarray, langs: List[str] = None) -> Tuple[str, float]:
    """EasyOCR. Devuelve (texto, confianza)."""
    try:
        reader = _get_easy_reader(langs)
        results = reader.readtext(crop, detail=1, paragraph=False)
        if not results:
            return ("", 0.0)
        # Tomar el mejor candidato
        best = max(results, key=lambda r: r[2])
        text = _normalize(best[1])
        return (text, float(best[2]))
    except Exception as e:
        return ("", 0.0)


# ---------- Tesseract ----------

_tesseract_available: Optional[bool] = None


def _find_tesseract() -> Optional[str]:
    """Busca el binario de tesseract en ubicaciones conocidas."""
    import shutil
    import os
    # Primero, en PATH
    found = shutil.which("tesseract")
    if found:
        return found
    # Ubicaciones conocidas en Windows
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def is_tesseract_available() -> bool:
    global _tesseract_available
    if _tesseract_available is None:
        try:
            import pytesseract  # type: ignore
            tess_path = _find_tesseract()
            if tess_path:
                pytesseract.pytesseract.tesseract_cmd = tess_path
            pytesseract.get_tesseract_version()
            _tesseract_available = True
        except Exception:
            _tesseract_available = False
    return _tesseract_available


def ocr_tesseract(
    crop: np.ndarray,
    lang: str = "eng",
    psm: int = 7,  # single line
    whitelist: str = PLATE_CHARS,
) -> Tuple[str, float]:
    """Tesseract con LSTM. Devuelve (texto, confianza)."""
    if not is_tesseract_available():
        return ("", 0.0)
    try:
        import pytesseract  # type: ignore
        # Asegurar que el path está seteado
        tess_path = _find_tesseract()
        if tess_path:
            pytesseract.pytesseract.tesseract_cmd = tess_path
        config = (
            f"--oem 1 --psm {psm} "
            f"-c tessedit_char_whitelist={whitelist}"
        )
        # Texto
        text = pytesseract.image_to_string(crop, lang=lang, config=config)
        text = _normalize(text)
        # Confianza por palabra
        try:
            data = pytesseract.image_to_data(
                crop, lang=lang, config=config, output_type=pytesseract.Output.DICT
            )
            confs = [int(c) for c in data["conf"] if c not in ("-1", "", -1)]
            avg_conf = (sum(confs) / len(confs)) / 100.0 if confs else 0.0
        except Exception:
            avg_conf = 0.7 if text else 0.0
        return (text, float(avg_conf))
    except Exception:
        return ("", 0.0)


# ---------- Selector: preprocessed + multiple engines ----------

def ocr_plate(
    crop: np.ndarray,
    engines: List[str] = ("easyocr",),
    use_preprocess: bool = True,
    preprocess_kwargs: Optional[dict] = None,
) -> dict:
    """
    Lee el texto de una patente con el mejor engine disponible.

    Estrategia por engine (basada en pruebas reales):
      - easyocr: padding + grayscale + upscale 2x (sin binarizar)
      - tesseract: padding + grayscale + binarizar + upscale ligero
                   (Tesseract con LSTM es robusto pero prefiere B/N)
    """
    preprocess_kwargs = preprocess_kwargs or {}

    # Preparar 2 crops segun la estrategia
    crop_for_easy = crop
    crop_for_tess = crop
    if use_preprocess:
        try:
            # EasyOCR: padding 40% + grayscale + upscale 200 (sin binarizar)
            crop_for_easy = preprocess_for_ocr(
                crop, pad_pct=0.40, target_min_height=200, use_binarize=False,
                use_deskew=True,
            )
        except Exception:
            crop_for_easy = crop
        try:
            # Tesseract: padding 30% + grayscale + binarizar + upscale 100
            crop_for_tess = preprocess_for_ocr(
                crop, pad_pct=0.30, target_min_height=100, use_binarize=True,
                use_deskew=False,
            )
        except Exception:
            crop_for_tess = crop

    raw: dict = {}
    for eng in engines:
        eng = eng.strip().lower()
        if eng in ("easy", "easyocr"):
            t, c = ocr_easy(crop_for_easy)
            raw["easyocr"] = (t, c)
        elif eng in ("tess", "tesseract"):
            t, c = ocr_tesseract(crop_for_tess)
            raw["tesseract"] = (t, c)

    # Elegir el mejor: score por plausibilidad * confianza
    best_text, best_conf, best_engine = "", 0.0, ""
    for eng, (t, c) in raw.items():
        score = _score_plate(t) * max(c, 0.0)
        if score > _score_plate(best_text) * max(best_conf, 0.0):
            best_text, best_conf, best_engine = t, c, eng

    return {
        "text": best_text,
        "confidence": best_conf,
        "engine": best_engine or (next(iter(raw)) if raw else "none"),
        "raw": raw,
    }


# ---------- Ensemble multi-engine + multi-scale ----------

def _vote_candidates(candidates: List[Tuple[str, float, str]]) -> Tuple[str, float, str]:
    """
    Dado [(text, conf, engine), ...] elige el mejor por votacion + score.

    Estrategia:
      1. Agrupar textos similares (mismo set de chars alfanumericos)
      2. Sumar scores (plausibilidad * conf) de cada grupo
      3. Elegir el de mayor score acumulado
    """
    if not candidates:
        return ("", 0.0, "")
    # Agrupar por texto "normalizado" (sin guiones, espacios, case)
    groups: dict = {}
    for text, conf, engine in candidates:
        key = re.sub(r"[^A-Z0-9]", "", text.upper())
        if not key:
            continue
        if key not in groups:
            groups[key] = []
        groups[key].append((text, conf, engine))

    if not groups:
        # Si todo da vacio, devolvemos el de mayor confianza raw
        best = max(candidates, key=lambda x: x[1])
        return best

    # Score por grupo: sum(scores) + bonus por cantidad de votos
    best_key = None
    best_score = -1.0
    best_text = ""
    best_engine = ""
    for key, items in groups.items():
        score = sum(_score_plate(t) * max(c, 0.0) for t, c, _ in items)
        score += 0.1 * (len(items) - 1)  # bonus por acuerdo
        if score > best_score:
            best_score = score
            best_key = key
            # Tomar el de mayor confianza dentro del grupo como representativo
            top = max(items, key=lambda x: x[1])
            best_text, _, best_engine = top
    if not best_text:
        best = max(candidates, key=lambda x: x[1])
        return best
    return (best_text, best_score, best_engine)


def ocr_plate_ensemble(
    crop: np.ndarray,
    engines: List[str] = ("easyocr", "tesseract"),
    scales: Tuple[float, ...] = (1.0, 2.0, 3.0),
    use_preprocess: bool = True,
) -> dict:
    """
    Ensemble OCR: prueba multiples engines y multiples escalas, vota.

    Para cada engine y cada escala:
      1. Reescala crop
      2. Preprocesa segun el engine
      3. Corre OCR
      4. Acumula candidatos

    Luego vota: agrupa por texto normalizado y elige el de mayor score.
    """
    candidates: List[Tuple[str, float, str]] = []

    for scale in scales:
        # Crop re-escalado
        if scale != 1.0:
            h, w = crop.shape[:2]
            new_w, new_h = int(w * scale), int(h * scale)
            if new_w < 8 or new_h < 8:
                continue
            try:
                scaled = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            except Exception:
                continue
        else:
            scaled = crop

        # Preprocesar segun engine objetivo
        for eng in engines:
            eng_l = eng.strip().lower()
            try:
                if eng_l in ("easy", "easyocr"):
                    proc = scaled
                    if use_preprocess:
                        try:
                            proc = preprocess_for_ocr(
                                scaled, pad_pct=0.40, target_min_height=200,
                                use_binarize=False, use_deskew=True,
                            )
                        except Exception:
                            proc = scaled
                    t, c = ocr_easy(proc)
                elif eng_l in ("tess", "tesseract"):
                    proc = scaled
                    if use_preprocess:
                        try:
                            proc = preprocess_for_ocr(
                                scaled, pad_pct=0.30, target_min_height=100,
                                use_binarize=True, use_deskew=False,
                            )
                        except Exception:
                            proc = scaled
                    t, c = ocr_tesseract(proc)
                else:
                    continue
                if t and len(t) >= 2:
                    candidates.append((t, c, eng_l))
            except Exception:
                continue

    if not candidates:
        return {
            "text": "",
            "confidence": 0.0,
            "engine": "none",
            "raw": [],
        }

    # Votacion
    best_text, best_score, best_engine = _vote_candidates(candidates)
    # Encontrar la conf REAL del texto ganador (no el score con bonus)
    best_conf = 0.0
    for text, conf, engine in candidates:
        key = re.sub(r"[^A-Z0-9]", "", text.upper())
        target = re.sub(r"[^A-Z0-9]", "", best_text.upper())
        if key == target and conf > best_conf:
            best_conf = conf
    return {
        "text": best_text,
        "confidence": float(best_conf),
        "engine": best_engine,
        "raw": [{"text": t, "confidence": c, "engine": e} for t, c, e in candidates],
    }
