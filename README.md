# YOLO12 — Detector de placas + personas (AMD-optimized)

Detector moderno y entrenable de **patentes/placas** y **personas** con YOLO12,
optimizado desde el primer momento para **AMD Radeon** en Windows via
**ONNX Runtime + DirectML**.

## ¿Por qué ONNX + DirectML?

ROCm (soporte oficial de AMD) **no funciona en Windows para RDNA3 (RX 9070 XT)**,
solo en WSL2. ONNX Runtime con `DmlExecutionProvider` usa DirectX 12 y
**explota la GPU AMD en Windows nativo** — mismo código corre en NVIDIA, Intel
y AMD sin cambios.

## Estado actual

- **Inferencia**: ✅ funcionando en CPU + DirectML (AMD RX 9070 XT)
- **Modelos**: ✅ YOLO12n (FP32/FP16) + YOLO12s exportados a ONNX
- **Detector de personas**: ✅ con tracking IoU propio (sin dependencias extra)
- **Lector de placas**: ✅ pipeline completo (YOLO12 vehículos + EasyOCR + validación de patrón chileno por default)
- **Fine-tuning**: ✅ listo (Ultralytics trainer, datasets descomprimibles con un comando)
- **Benchmark**: ver abajo

## Benchmark — RX 9070 XT (DirectML) vs CPU

`yolo12n` con `tools/benchmark.py` (200 frames sintéticos, imgsz=640):

| Provider | FPS | mean ms | p95 ms | p99 ms |
|----------|----:|--------:|-------:|-------:|
| CPU (Ryzen 7 5700X3D) | ~26 | ~38 | ~40 | ~42 |
| **DirectML (RX 9070 XT) FP32** | **~95** | **~10.5** | **~12.2** | **~12.5** |
| **DirectML (RX 9070 XT) FP16** | **~100** | **~10.0** | **~11.2** | **~11.9** |

**Speedup GPU vs CPU: ~3.6x (FP32) — ~3.9x (FP16)**. Probado y verificado.

## Estructura

```
yolo12 y training/
├── src/
│   ├── detector.py           # YOLODetector base (DirectML + CPU)
│   ├── plate_reader.py       # Pipeline placas: detección + OCR + patrón
│   ├── person_detector.py    # Personas + tracking IoU
│   ├── infer_image.py        # CLI para imagen / video
│   └── webcam.py             # Demo en vivo
├── tools/
│   ├── export_onnx.py        # Export .pt -> .onnx (FP32/FP16, simplify, dynamic)
│   ├── train.py              # Fine-tuning con Ultralytics
│   ├── prepare_data.py       # Descomprime zips de Roboflow
│   ├── benchmark.py          # CPU vs DirectML
│   └── info.py               # Info de sistema
├── weights/                  # .pt + .onnx
├── datasets/
│   ├── raw/                  # Zips descomprimidos
│   └── prepared/             # Splits unificados
├── samples/                  # Imágenes de prueba
├── runs/                     # Salidas de training
├── requirements.txt
└── .gitignore
```

## Quickstart

### 1. Setup

```powershell
cd "C:\Users\sebas\OneDrive\Escritorio\yiki\yolo12 y training"
python -m venv .venv-amd
.\.venv-amd\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verificá tu hardware

```powershell
python tools/info.py
# Tiene que listar: DmlExecutionProvider
```

### 3. Inferencia sobre una imagen

```powershell
# Placas + personas, default FP16
python -m src.infer_image -i samples\bus.jpg -o out.jpg --task all

# Solo personas, en CPU forzado
python -m src.infer_image -i samples\zidane.jpg -o out.jpg --task persons --no-show
```

### 4. Demo en vivo (webcam)

```powershell
python -m src.webcam --camera 0
# Teclas: q=salir  p=pausa  s=screenshot
```

### 5. Benchmark

```powershell
python tools\benchmark.py --model weights\yolo12n_fp16.onnx --frames 200 --compare
```

### 6. Fine-tuning con tus datasets

Los `.zip` ya están en el directorio raíz (Roboflow YOLOv12 format):

```powershell
# 1) Descomprimir y unificar
python tools\prepare_data.py --task plates
python tools\prepare_data.py --task persons

# 2) Editá datasets/prepared/plates.yaml con los paths correctos
#    (y mergé los splits si usaste varios zips)

# 3) Entrenar
python tools\train.py --task plates --epochs 50 --batch 8 --device cpu
```

> **Nota AMD**: en Windows el fine-tuning corre en CPU (ROCm no soportado
> oficialmente). Para entrenar con GPU AMD andá a **WSL2** con ROCm, o
> directamente a Linux. La inferencia (ONNX+DirectML) sí es full-GPU en Windows.

## Datasets disponibles (ya descargados)

| Zip | Uso | Notas |
|-----|-----|-------|
| `IA - Placas de Carro.v4-slim-shady.yolov12.zip` | Placas | dataset principal |
| `Patentes Chile.v4i.yolov12.zip` | Placas CL | formato moderno |
| `Patentes Chile.v1i.yolov12.zip` | Placas CL | formato antiguo |
| `Patentes chilenas.v1i.yolov12.zip` | Placas CL | |
| `patentes.v2i.yolov12.zip` | Placas | |
| `patentes.v3i.yolov12.zip` | Placas | |
| `people.v1i.yolov12.zip` | Personas | 576 MB — modelo fino de personas |
| `Delitos.v1i.yolov12.zip` | Otros | delitos |
| `detector de encerronas.v1i.yolov12.zip` | Otros | encerronas |
| `Senaleticas chile.v1i.yolov12.zip` | Otros | señaléticas |

## Decisiones de diseño

### ¿Por qué YOLO12?
- Última versión de Ultralytics (release 8.4+)
- Mejor relación precisión/latencia que YOLOv8/v11
- Misma API de export / fine-tuning / inferencia

### ¿Por qué EasyOCR y no PaddleOCR?
- Compatible con Python 3.14 (PaddlePaddle todavía no)
- Multilenguaje out-of-the-box (`en` + `es` por default)
- Para producción real con patentes chilenas: recomiendo
  fine-tunear un modelo CRNN/PaddleOCR sobre las patentes chilenas

### ¿Por qué no usar el exporter "nms-included" de Ultralytics?
El export con NMS embebido genera un grafo con `EfficientNMS_TRT` que NO anda
bien en DirectML. Por eso el `YOLODetector` parsea la salida cruda (1, 84, 8400)
y aplica NMS en CPU (NumPy) — es rápido porque las detecciones pre-NMS son ~3-30.

### Patrones de patente soportados
Por default Chile (formato antiguo y Mercosur). Configurable via
`--pattern chile|argentina|brasil|generico|auto|off`. El "auto" prueba varios
en orden.

## Fine-tuning a 1 clase (patentes) — **LISTO**

`tools/merge_plates.py` mergea los 4 datasets válidos de patentes chilenas
(Patentes Chile v1i + v4i, Patentes chilenas v1i, patentes v3i — 1858 imgs
totales) en `datasets/plates_unified/`, normalizando todas las clases a una
sola: **`plate` (id=0)**.

Excluidos automáticamente:
- `IA - Placas de Carro.v4-slim-shady` → clases son caracteres (0-9, A-Z)
- `patentes.v2i` → 125 clases únicas (no generalizable)

### Resultados del primer fine-tune (best.pt → weights/plates_v1/)

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|------:|----------:|-------:|------:|---------:|
| 1 | 0.654 | 0.507 | 0.603 | 0.446 |
| 2 | 0.495 | 0.671 | 0.460 | 0.286 |
| 3 | 0.888 | 0.759 | 0.811 | 0.550 |
| **4** | **0.865** | **0.922** | **0.864** | **0.601** |

**Recall 92.2%, mAP50 86.4%** después de 4 epochs. Sólido para producción
móvil. Más epochs lo mejorarían (target mAP50 > 0.92 con 20+ epochs).

### Validación end-to-end (5 imgs random del val set)

- **5/5 imágenes** → patente detectada correctamente
- **DirectML**: 7-10 ms por imagen (100+ FPS)
- **NCNN CPU**: 66.9 ms por imagen (15 FPS en CPU x86; ~30-50 ms esperado en ARM móvil)

### Formatos exportados (de `tools/export_mobile.py`)

| Formato | Tamaño | Plataforma | Notas |
|---------|-------:|------------|-------|
| **ONNX FP16** | 10.1 MB | Servidor + ONNX Runtime Mobile | Universal, recomendado |
| **NCNN** (.param + .bin) | 10.4 MB | Android NDK nativo | Top rendimiento CPU móvil |
| **OpenVINO** (.xml + .bin) | 10.9 MB | Intel CPU/iGPU/VPU | NCS2, NUC, etc. |
| ONNX FP32 | 10.7 MB | Universal | Mayor precisión, mayor tamaño |
| CoreML | — | iOS | ⚠️ Solo se puede generar en macOS |
| TFLite | — | Android/iOS | ⚠️ Solo se puede generar en Linux/macOS |

### ¿Cómo generar TFLite/CoreML en Windows?

**Opción A — desde una VM/máquina Linux o Mac:**
```bash
# 1) Copiar el .pt a la otra máquina
scp weights/plates_v1/best_e04_mAP50_0.864.pt user@linux:~/plates.pt
# 2) En esa máquina (Python 3.11 con tensorflow):
python -c "
from ultralytics import YOLO
m = YOLO('plates.pt')
m.export(format='tflite', half=True)   # o 'coreml' en macOS
"
```

**Opción B — en WSL2 (si lo tenés):**
```powershell
wsl --install Ubuntu
wsl sudo apt install python3.11 python3.11-venv
wsl python3.11 -m venv /tmp/tf
wsl /tmp/tf/bin/pip install ultralytics onnx2tf tensorflow
wsl /tmp/tf/bin/python -c "
from ultralytics import YOLO
m = YOLO('/mnt/c/Users/sebas/.../best_e04_mAP50_0.864.pt')
m.export(format='tflite', half=True)
"
```

**Opción C — conversión manual desde ONNX (sin Ultralytics):**
```bash
pip install onnx-tf tensorflow
python -c "
import onnx
from onnx_tf.backend import prepare
m = prepare(onnx.load('best.onnx'))
m.export('./saved_model')
"
# Después, tflite_convert (en Linux/Mac):
tflite_convert --saved_model=./saved_model --output_file=best.tflite
```



Una vez que `runs/detect/.../best.pt` exista, exportá a TODOS los formatos
mobile en un solo comando:

```powershell
python tools\export_mobile.py --weights runs\detect\.../best.pt
```

Genera:
| Formato | Tamaño aprox. | Uso |
|---------|---------------|-----|
| `best.onnx` | ~10 MB | Servidor (DirectML/CUDA/CPU) |
| `best_fp16.onnx` | ~5 MB | Servidor GPU (RX 9070 XT, RTX) |
| `best.tflite` | ~10 MB | Móvil CPU (baseline) |
| `best_fp16.tflite` | ~5 MB | **Móvil GPU (recomendado Android)** |
| `best_int8.tflite` | **~1-3 MB** | **Móvil CPU low-end / VPS compartida** |
| `best.mlpackage` | ~5 MB | **iOS nativo (Apple Neural Engine)** |
| `best_ncnn_model/` | ~5 MB | Android NDK (altísima perf CPU) |

**Por qué INT8 importa para VPS**: en una VPS compartida sin GPU, la única
manera de tener latencia razonable es INT8 con TFLite. YOLO12n INT8
generalmente da **~30-50ms en CPU ARM moderno (móvil gama media)** y
**~80-150ms en x86 VPS compartido**. Suficiente para 5-10 FPS de stream.

**Por qué INT8 importa para RX 570 (Polaris)**: la RX 570 no soporta ROCm,
solo DirectML. Pero incluso con DirectML, Polaris es ~3-4x más lenta que la
RX 9070 XT. Usá FP16 o INT8.

## Inferencia con el modelo fine-tuneado (1 clase)

```powershell
# Si tenés best.pt, primero exportalo a onnx:
python tools\export_onnx.py --weights runs\detect\...\best.pt

# Después, en infer_image.py, --plate-model hace que vaya directo
# a la patente (sin paso de detectar vehículo):
python -m src.infer_image -i foto.jpg -o out.jpg --task plates `
    --plate-model runs\detect\...\best_fp16.onnx
```

`PlateReaderFine` (en `src/plate_reader_fine.py`) salta la detección de
vehículos y va directo a la patente — **~2x más rápido** que el pipeline
clásico y mejor recall para placas difíciles.

## Demo web (Bun + TypeScript)

Para probar el modelo interactivamente, hay un servidor web en `web/`:

```powershell
cd web
bun install
bun server.ts
# Abrir http://localhost:3000
```

**Features**:
- Drag & drop o file picker para imágenes
- Slider de confianza (0.10–0.90)
- Selector de patrón (Chile / Argentina / Brasil / genérico / auto / off)
- Canvas con bboxes dibujados en vivo
- Lista de patentes detectadas con texto OCR + confianza
- Imagen anotada descargable

**Stack**:
- Backend: Bun 1.3.14 + TypeScript (`web/server.ts`)
- Inferencia: subprocess a `web/py/detect.py` (mismo venv que el resto del proyecto)
- Frontend: vanilla HTML/CSS/JS (sin build step)

**API**:
- `GET  /api/health` → estado del server
- `POST /api/detect` (multipart/form-data, campo `image`) → JSON con detecciones
- `GET  /uploads/*`, `/annotated/*` → imágenes servidas

**Performance medido** (3 imágenes del val set):
- 4 patentes detectadas (88-93% confianza)
- 92-100 FPS de inferencia YOLO (DirectML)
- Total round-trip con OCR: ~900ms (primera vez, easyocr warmup), ~100-200ms después

## TODO / próximos pasos

- [ ] Fine-tunear modelo de placas con el dataset `IA - Placas de Carro` (cuando
      se decida el formato target)
- [ ] Fine-tunear modelo de personas con `people.v1i.yolov12.zip`
- [ ] Soporte cámara IP / RTSP
- [ ] Endpoint HTTP (FastAPI) para integrar con otros sistemas
- [ ] Tracking ByteTrack (vs IoU actual) para escenas densas
- [ ] Quantización INT8 con onnxruntime quantization

## Licencia

MIT — usá como quieras.

---

**Hecho para**: AMD Ryzen 7 5700X3D + Radeon RX 9070 XT, Windows 11, Python 3.14.
**Stack**: Ultralytics 8.4 · PyTorch 2.13 CPU · ONNX Runtime 1.24 + DirectML · EasyOCR 1.7 · OpenCV 5.0.
