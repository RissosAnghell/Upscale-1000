"""
Motor de mejora y escalado de fotos.

- Escalado con IA (Real-ESRGAN y cualquier modelo .pth compatible con spandrel),
  procesado por mosaicos (tiles) para poder llegar a 4K / 8K sin quedarse sin memoria.
- Escalado clásico (Lanczos por pasos + realce) como respaldo si no hay PyTorch.
- Mejoras: reducción de ruido, contraste local (CLAHE), nitidez, saturación.
- Exportación "pesada" sin pérdidas: PNG sin compresión, TIFF sin compresión (8/16 bits),
  JPEG calidad 100 con croma 4:4:4.
"""

from __future__ import annotations

import io
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # soporte opcional para fotos HEIC de iPhone
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Modelos oficiales de Real-ESRGAN (se descargan solos la primera vez)
MODELS = {
    "Real-ESRGAN general v3 · fotos (rápido, recomendado)": {
        "file": "realesr-general-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    },
    "Real-ESRGAN x4plus · fotos (máxima calidad, ~8x más lento)": {
        "file": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
    "Real-ESRGAN x2plus · subida suave x2": {
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
    "Real-ESRGAN anime · ilustraciones/dibujos": {
        "file": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
}

TARGETS = {
    "x2": ("factor", 2),
    "x4": ("factor", 4),
    "2K (2560 px lado largo)": ("long", 2560),
    "4K (3840 px lado largo)": ("long", 3840),
    "6K (6144 px lado largo)": ("long", 6144),
    "8K (7680 px lado largo)": ("long", 7680),
}

ProgressCB = Optional[Callable[[float, str], None]]


# --------------------------------------------------------------------------- #
# Utilidades de modelos
# --------------------------------------------------------------------------- #
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import spandrel  # noqa: F401

        return True
    except Exception:
        return False


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def available_models() -> dict[str, str]:
    """Modelos oficiales + cualquier .pth/.safetensors extra que pongas en /models
    (por ejemplo 4x-UltraSharp.pth, 4x_NMKD-Siax, etc.)."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    out = {name: os.path.join(MODELS_DIR, m["file"]) for name, m in MODELS.items()}
    official = {m["file"] for m in MODELS.values()}
    for f in sorted(os.listdir(MODELS_DIR)):
        if f.lower().endswith((".pth", ".safetensors")) and f not in official:
            out[f"Personalizado · {f}"] = os.path.join(MODELS_DIR, f)
    return out


def ensure_model(name: str, path: str, progress: ProgressCB = None) -> str:
    if os.path.exists(path):
        return path
    info = MODELS.get(name)
    if not info:
        raise FileNotFoundError(path)
    if progress:
        progress(0.0, f"Descargando modelo {info['file']} (solo la primera vez)…")
    tmp = path + ".part"
    urllib.request.urlretrieve(info["url"], tmp)
    os.replace(tmp, path)
    return path


def load_model(path: str, device: str):
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    desc = ModelLoader(device=torch.device(device)).load_from_file(path)
    if not isinstance(desc, ImageModelDescriptor):
        raise ValueError("El archivo no es un modelo de imagen compatible.")
    desc.eval()
    for p in desc.model.parameters():
        p.requires_grad_(False)
    half = device == "cuda" and desc.supports_half
    if half:
        desc.model.half()
    return desc, half


# --------------------------------------------------------------------------- #
# Carga / conversión
# --------------------------------------------------------------------------- #
@dataclass
class LoadedImage:
    rgb: np.ndarray            # float32 HxWx3 en [0,1]
    alpha: Optional[np.ndarray]  # float32 HxW en [0,1] o None
    icc: Optional[bytes]
    exif: Optional[bytes]
    bits: int                  # 8 o 16


def load_image(data: bytes) -> LoadedImage:
    im = Image.open(io.BytesIO(data))
    icc = im.info.get("icc_profile")
    exif = im.info.get("exif")
    src_fmt = im.format
    im = ImageOps.exif_transpose(im)  # respeta la orientación de la cámara

    # Pillow reduce los PNG/TIFF de 16 bits a 8; los detectamos por formato y bits del archivo
    bits = 8
    if src_fmt in ("PNG", "TIFF") or im.mode.startswith("I"):
        bits = 16
    if bits == 16:
        # Pillow no maneja bien RGB 16 bits; usamos OpenCV para conservar la profundidad
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.dtype == np.uint16:
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            alpha = arr[..., 3].astype(np.float32) / 65535 if arr.shape[2] == 4 else None
            rgb = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 65535
            return LoadedImage(rgb, alpha, icc, exif, 16)
        bits = 8

    alpha = None
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        a = np.asarray(im)
        alpha = a[..., 3].astype(np.float32) / 255
        rgb = a[..., :3].astype(np.float32) / 255
    else:
        rgb = np.asarray(im.convert("RGB")).astype(np.float32) / 255
    return LoadedImage(rgb, alpha, icc, exif, bits)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def to_uint16(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0, 1) * 65535 + 0.5).astype(np.uint16)


# --------------------------------------------------------------------------- #
# Mejoras
# --------------------------------------------------------------------------- #
def denoise(rgb: np.ndarray, strength: int) -> np.ndarray:
    """Reducción de ruido no-local (conserva bordes). strength 0-20."""
    if strength <= 0:
        return rgb
    u8 = to_uint8(rgb)
    out = cv2.fastNlMeansDenoisingColored(u8, None, strength, strength, 7, 21)
    # devolvemos solo la diferencia para no perder la precisión original
    return np.clip(rgb + (out.astype(np.float32) - u8.astype(np.float32)) / 255, 0, 1)


def local_contrast(rgb: np.ndarray, amount: float) -> np.ndarray:
    """CLAHE sobre la luminancia (canal L de Lab). amount 0-1."""
    if amount <= 0:
        return rgb
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    L = lab[..., 0]
    L16 = (np.clip(L / 100, 0, 1) * 65535).astype(np.uint16)
    tiles = max(4, int(round(max(rgb.shape[:2]) / 512)))
    clahe = cv2.createCLAHE(clipLimit=1.0 + 3.0 * amount, tileGridSize=(tiles, tiles))
    Lc = clahe.apply(L16).astype(np.float32) / 65535 * 100
    lab[..., 0] = L * (1 - amount) + Lc * amount
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)


def sharpen(rgb: np.ndarray, amount: float, radius: float = 1.2) -> np.ndarray:
    """Máscara de enfoque sobre la luminancia (evita halos de color). amount 0-2."""
    if amount <= 0:
        return rgb
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    L = lab[..., 0]
    blur = cv2.GaussianBlur(L, (0, 0), radius)
    detail = L - blur
    # umbral suave: no realza el ruido de zonas planas
    detail = np.where(np.abs(detail) < 0.4, detail * 0.3, detail)
    lab[..., 0] = np.clip(L + amount * detail, 0, 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)


def vibrance(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Saturación inteligente: sube más los colores apagados. amount -1..1."""
    if amount == 0:
        return rgb
    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)
    s = hsv[..., 1]
    hsv[..., 1] = np.clip(s + amount * (1 - s) * s * 1.5 if amount > 0 else s * (1 + amount), 0, 1)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0, 1)


# --------------------------------------------------------------------------- #
# Escalado
# --------------------------------------------------------------------------- #
def target_size(w: int, h: int, mode: str, value: float) -> tuple[int, int]:
    if mode == "factor":
        return int(round(w * value)), int(round(h * value))
    s = value / max(w, h)
    return int(round(w * s)), int(round(h * s))


def resize_lanczos(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    if (rgb.shape[1], rgb.shape[0]) == (w, h):
        return rgb
    interp = cv2.INTER_AREA if w < rgb.shape[1] else cv2.INTER_LANCZOS4
    return np.clip(cv2.resize(rgb, (w, h), interpolation=interp), 0, 1)


def classic_upscale(rgb: np.ndarray, size: tuple[int, int], progress: ProgressCB = None) -> np.ndarray:
    """Sin IA: sube en pasos de x2 con Lanczos y un realce suave en cada paso
    (da bordes más limpios que un salto directo)."""
    out = rgb
    W, H = size
    step = 0
    while out.shape[1] * 2 <= W:
        step += 1
        if progress:
            progress(min(0.9, 0.2 * step), f"Escalado clásico, paso {step}…")
        out = resize_lanczos(out, (out.shape[1] * 2, out.shape[0] * 2))
        out = sharpen(out, 0.35, radius=1.0)
    return resize_lanczos(out, size)


def _fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s"


def _run_model(desc, t):
    """Ejecuta la red directamente (sin el __call__ de spandrel, que usa inference_mode)
    con padding a múltiplo de 8 y devuelve un array NumPy HxWx3 normal."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = t.shape
    ph, pw = (-h) % 8, (-w) % 8
    with torch.no_grad():
        x = t.detach().clone()
        if ph or pw:
            mode = "reflect" if (h > ph and w > pw) else "replicate"
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        y = desc.model(x)
        s = desc.scale
        y = y[:, :, : h * s, : w * s]
        return y.float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy().copy()


def _ai_pass(desc, half: bool, device: str, rgb: np.ndarray, tile: int, pad: int,
             progress: ProgressCB, p0: float, p1: float, label: str) -> np.ndarray:
    import torch

    scale = desc.scale
    h, w, _ = rgb.shape
    out = np.zeros((h * scale, w * scale, 3), np.float32)
    ys = list(range(0, h, tile))
    xs = list(range(0, w, tile))
    total, done = len(ys) * len(xs), 0
    t_start = time.time()
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
            py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
            patch = np.ascontiguousarray(rgb[py0:py1, px0:px1])
            t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
            if half:
                t = t.half()
            r = _run_model(desc, t)
            oy, ox = (y0 - py0) * scale, (x0 - px0) * scale
            out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                r[oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
            done += 1
            if progress:
                eta = (time.time() - t_start) / done * (total - done)
                progress(p0 + (p1 - p0) * done / total,
                         f"{label}: bloque {done}/{total} · quedan ~{_fmt_time(eta)}")
    return out


def ai_upscale(rgb: np.ndarray, size: tuple[int, int], desc, half: bool, device: str,
               tile: int = 384, progress: ProgressCB = None, fast: bool = True) -> np.ndarray:
    """fast=True  -> una sola pasada de IA y además reduce la entrada si el modelo
                     iba a generar más píxeles de los necesarios (mucho más rápido).
       fast=False -> procesa la foto entera a tamaño original y hace 2 pasadas si
                     hace falta (máxima calidad, mucho más lento)."""
    W, H = size
    s = desc.scale
    out = rgb
    if fast:
        # si la IA x4 se pasaría del objetivo, achicamos antes: p.ej. 3000px -> 4K
        # procesa 960px en vez de 3000px (≈10x menos trabajo)
        need = (int(np.ceil(W / s)), int(np.ceil(H / s)))
        if need[0] < out.shape[1]:
            out = resize_lanczos(out, need)
        passes = 1
    else:
        passes = 2 if out.shape[1] * s < W * 0.98 else 1
    for i in range(passes):
        if i == 1:
            need = (int(np.ceil(W / s)), int(np.ceil(H / s)))
            if need[0] < out.shape[1]:
                out = resize_lanczos(out, need)
        p0, p1 = 0.1 + 0.8 * i / passes, 0.1 + 0.8 * (i + 1) / passes
        out = _ai_pass(desc, half, device, out, tile, 16, progress, p0, p1,
                       f"IA pasada {i + 1}/{passes}")
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()
    return resize_lanczos(out, size)


def upscale_alpha(alpha: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.clip(cv2.resize(alpha, size, interpolation=cv2.INTER_LANCZOS4), 0, 1)


# --------------------------------------------------------------------------- #
# Exportación
# --------------------------------------------------------------------------- #
def encode(rgb: np.ndarray, alpha: Optional[np.ndarray], fmt: str, bits: int = 8,
           png_level: int = 0, dpi: int = 300, icc: Optional[bytes] = None,
           exif: Optional[bytes] = None) -> tuple[bytes, str, str]:
    """Devuelve (bytes, extensión, mime)."""
    fmt = fmt.upper()
    if fmt == "JPEG":
        im = Image.fromarray(to_uint8(rgb), "RGB")
        buf = io.BytesIO()
        kw = dict(quality=100, subsampling=0, optimize=False, dpi=(dpi, dpi))
        if icc:
            kw["icc_profile"] = icc
        if exif:
            kw["exif"] = exif
        im.save(buf, "JPEG", **kw)
        return buf.getvalue(), "jpg", "image/jpeg"

    if fmt == "PNG":
        if bits == 16:
            arr = to_uint16(rgb)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if alpha is not None:
                bgr = np.dstack([bgr, (alpha * 65535 + 0.5).astype(np.uint16)])
            ok, enc = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, png_level])
            if not ok:
                raise RuntimeError("No se pudo codificar el PNG")
            return enc.tobytes(), "png", "image/png"
        arr = to_uint8(rgb)
        if alpha is not None:
            im = Image.fromarray(np.dstack([arr, to_uint8(alpha)]), "RGBA")
        else:
            im = Image.fromarray(arr, "RGB")
        buf = io.BytesIO()
        kw = dict(compress_level=png_level, dpi=(dpi, dpi))
        if icc:
            kw["icc_profile"] = icc
        im.save(buf, "PNG", **kw)
        return buf.getvalue(), "png", "image/png"

    if fmt == "TIFF":
        import tifffile

        arr = to_uint16(rgb) if bits == 16 else to_uint8(rgb)
        if alpha is not None:
            a = (alpha * (65535 if bits == 16 else 255) + 0.5).astype(arr.dtype)
            arr = np.dstack([arr, a])
        buf = io.BytesIO()
        extratags = [(34675, "B", len(icc), icc, True)] if icc else []
        tifffile.imwrite(
            buf, arr, photometric="rgb", compression=None,
            resolution=(dpi, dpi), resolutionunit="INCH",
            extrasamples=["unassalpha"] if alpha is not None else None,
            extratags=extratags,
        )
        return buf.getvalue(), "tif", "image/tiff"

    raise ValueError(fmt)


def estimate_size_mb(w: int, h: int, fmt: str, bits: int, has_alpha: bool) -> str:
    ch = 4 if has_alpha else 3
    raw = w * h * ch * (2 if bits == 16 and fmt != "JPEG" else 1) / 1e6
    if fmt == "TIFF":
        return f"≈ {raw:.0f} MB"
    if fmt == "PNG":
        return f"≈ {raw * 0.45:.0f}–{raw:.0f} MB"
    return f"≈ {w * h * 0.55 / 1e6:.0f}–{w * h * 1.1 / 1e6:.0f} MB"
