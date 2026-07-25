"""
Mergea múltiples datasets de patentes en uno solo, unificando la clase a 'plate' (id=0).

Excluye automáticamente:
  - 'IA - Placas de Carro.*' (clases por carácter, no detección de patente)
  - 'patentes.v2i.*' (125 clases únicas, no generalizable)

Output:
  datasets/plates_unified/
    images/{train,val,test}/
    labels/{train,val,test}/
    data.yaml
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "raw"
OUT_DIR = ROOT / "datasets" / "plates_unified"

# Solo los 4 datasets con 1 clase de patente
KEEP = [
    "Patentes Chile.v1i.yolov12",
    "Patentes Chile.v4i.yolov12",
    "Patentes chilenas.v1i.yolov12",
    "patentes.v3i.yolov12",
]


def reset_out():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def relabel_to_zero(label_file: Path) -> list:
    """Lee labels YOLO, reemplaza class_id por 0, retorna líneas nuevas."""
    out = []
    for line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        parts[0] = "0"  # forzar class_id = 0
        out.append(" ".join(parts))
    return out


def copy_split(src_root: Path, split: str) -> int:
    # Roboflow exporta 'valid' además de 'val'
    src_imgs = src_root / split / "images"
    if not src_imgs.exists():
        alt = src_root / ("valid" if split == "val" else "val") / "images"
        if alt.exists():
            src_imgs = alt
    src_lbls = src_root / split / "labels"
    if not src_lbls.exists():
        alt_l = src_root / ("valid" if split == "val" else "val") / "labels"
        if alt_l.exists():
            src_lbls = alt_l
    if not src_imgs.exists():
        return 0
    count = 0
    for img in src_imgs.iterdir():
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        # Prevenir colisiones de nombre con sufijo
        stem = img.stem
        suffix = img.suffix
        dst_name = f"{src_root.name}__{stem}{suffix}"
        dst_img = OUT_DIR / "images" / split / dst_name
        shutil.copy2(img, dst_img)

        # Label: mismo nombre, .txt
        lbl = src_lbls / f"{stem}.txt"
        if lbl.exists():
            new_lines = relabel_to_zero(lbl)
            if not new_lines:
                # sin labels válidos -> drop imagen
                dst_img.unlink()
                continue
            (OUT_DIR / "labels" / split / f"{Path(dst_name).stem}.txt").write_text(
                "\n".join(new_lines) + "\n", encoding="utf-8"
            )
        else:
            # sin label = drop
            dst_img.unlink()
            continue
        count += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-reset", action="store_true", help="No borrar destino si existe")
    args = p.parse_args()

    if not args.no_reset:
        reset_out()
    else:
        for split in ("train", "val", "test"):
            (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    total = {"train": 0, "val": 0, "test": 0}
    for ds in KEEP:
        ds_path = RAW_DIR / ds
        if not ds_path.exists():
            print(f"  [skip] no existe: {ds}")
            continue
        for split in ("train", "val", "test"):
            n = copy_split(ds_path, split)
            total[split] += n
            print(f"  [+] {ds[:50]:<50} {split:<6} +{n:>4}")
    print(f"\n  TOTAL -> train={total['train']}  val={total['val']}  test={total['test']}")

    # data.yaml
    yaml_path = OUT_DIR / "data.yaml"
    yaml_path.write_text(
        f"""# YOLO12 plates dataset — unificado
# 4 datasets mergeados, clase unica 'plate' (id=0)
path: {OUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 1
names: ['plate']
""",
        encoding="utf-8",
    )
    print(f"\n[ok] data.yaml -> {yaml_path}")

    # Stats
    print("\n[ok] Estructura final:")
    for split in ("train", "val", "test"):
        ni = len(list((OUT_DIR / "images" / split).iterdir()))
        nl = len(list((OUT_DIR / "labels" / split).iterdir()))
        print(f"  {split:<6} images={ni}  labels={nl}")


if __name__ == "__main__":
    main()
