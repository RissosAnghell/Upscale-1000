"""
Escalado de GIF animados.

- Lee todos los fotogramas ya compuestos (respeta disposal, transparencia y la
  duración individual de cada fotograma).
- Salta los fotogramas repetidos (muy comunes en GIF): no se procesan dos veces.
- Exporta a GIF (paleta optimizada por fotograma + difuminado), WebP animado
  (color completo), APNG (sin pérdida, muy pesado) o MP4.
"""

from __future__ import annotations

import hashlib
import io
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageSequence, features

ProgressCB = Optional[Callable[[float, str], None]]


@dataclass
class Gif:
    frames: list            # np.uint8 HxWx4 (RGBA)
    durations: list         # ms por fotograma
    loop: int
    has_alpha: bool

    @property
    def size(self):
        h, w = self.frames[0].shape[:2]
        return w, h


def read_gif(data: bytes) -> Gif:
    im = Image.open(io.BytesIO(data))
    frames, durs = [], []
    for fr in ImageSequence.Iterator(im):
        frames.append(np.asarray(fr.convert("RGBA")).copy())
        d = fr.info.get("duration", im.info.get("duration", 100)) or 100
        durs.append(max(20, int(d)))  # los navegadores tratan <20 ms como 100 ms
    loop = im.info.get("loop", 0)
    has_alpha = any(f[..., 3].min() < 255 for f in frames)
    return Gif(frames, durs, loop, has_alpha)


def upscale_frames(g: Gif, size: tuple[int, int], rgb_fn: Callable[[np.ndarray], np.ndarray],
                   alpha_fn: Callable[[np.ndarray], np.ndarray],
                   progress: ProgressCB = None) -> list:
    """rgb_fn: float32 HxWx3 -> float32 (tamaño final). Devuelve lista de uint8 RGBA."""
    cache: dict[str, np.ndarray] = {}
    out, n, t0 = [], len(g.frames), time.time()
    for i, fr in enumerate(g.frames):
        h = hashlib.md5(fr.tobytes()).hexdigest()
        if h not in cache:
            rgb = rgb_fn(fr[..., :3].astype(np.float32) / 255)
            res = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
            if g.has_alpha:
                a = alpha_fn(fr[..., 3].astype(np.float32) / 255)
                a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
            else:
                a = np.full(res.shape[:2], 255, np.uint8)
            cache[h] = np.dstack([res, a])
        out.append(cache[h])
        if progress:
            el = time.time() - t0
            eta = el / (i + 1) * (n - i - 1)
            progress(0.05 + 0.85 * (i + 1) / n,
                     f"Fotograma {i + 1}/{n} ({len(cache)} únicos) · quedan ~{int(eta)} s")
    return out


# --------------------------------------------------------------------------- #
# Exportación
# --------------------------------------------------------------------------- #
def _to_gif_frame(rgba: np.ndarray, has_alpha: bool, dither: bool) -> Image.Image:
    d = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    rgb = Image.fromarray(np.ascontiguousarray(rgba[..., :3]))
    if not has_alpha:
        return rgb.quantize(256, method=Image.Quantize.MEDIANCUT, dither=d)
    p = rgb.quantize(255, method=Image.Quantize.MEDIANCUT, dither=d)
    arr = np.asarray(p).copy()
    arr[rgba[..., 3] < 128] = 255          # índice 255 = transparente
    out = Image.frombytes("P", (arr.shape[1], arr.shape[0]), arr.tobytes())
    pal = p.getpalette()[:765] + [0, 0, 0]
    out.putpalette(pal)
    out.info["transparency"] = 255
    return out


def encode(frames: list, durations: list, loop: int, has_alpha: bool, fmt: str,
           dither: bool = True, webp_lossless: bool = False, bg=(0, 0, 0),
           ffmpeg: Optional[str] = None, crf: int = 14) -> tuple[bytes, str, str]:
    buf = io.BytesIO()
    if fmt == "GIF":
        ims = [_to_gif_frame(f, has_alpha, dither) for f in frames]
        kw = dict(save_all=True, append_images=ims[1:], duration=durations, loop=loop,
                  disposal=2, optimize=False)
        if has_alpha:
            kw["transparency"] = 255
        ims[0].save(buf, "GIF", **kw)
        return buf.getvalue(), "gif", "image/gif"

    if fmt == "WebP":
        if not features.check("webp"):
            raise RuntimeError("Tu Pillow no tiene soporte de WebP.")
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(buf, "WEBP", save_all=True, append_images=ims[1:], duration=durations,
                    loop=loop, lossless=webp_lossless, quality=100 if not webp_lossless else 80,
                    method=4)
        return buf.getvalue(), "webp", "image/webp"

    if fmt == "APNG":
        ims = [Image.fromarray(f) if has_alpha else Image.fromarray(np.ascontiguousarray(f[..., :3]))
               for f in frames]
        ims[0].save(buf, "PNG", save_all=True, append_images=ims[1:], duration=durations,
                    loop=loop, disposal=1 if has_alpha else 0, compress_level=1)
        return buf.getvalue(), "png", "image/apng"

    if fmt == "MP4":
        # MP4 no tiene transparencia ni duraciones variables: repetimos fotogramas a fps fijo
        fps = int(min(50, max(10, round(1000 / max(min(durations), 20)))))
        h, w = frames[0].shape[:2]
        W, H = w - w % 2, h - h % 2
        import os
        import tempfile

        tmp = os.path.join(tempfile.mkdtemp(), "out.mp4")
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
               "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", tmp]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        bgv = np.array(bg, np.float32)
        acc = 0.0
        try:
            for f, d in zip(frames, durations):
                a = f[..., 3:4].astype(np.float32) / 255
                rgb = (f[..., :3] * a + bgv * (1 - a) + 0.5).astype(np.uint8)[:H, :W]
                acc += d * fps / 1000
                reps = int(round(acc))
                acc -= reps
                for _ in range(max(reps, 0)):
                    p.stdin.write(rgb.tobytes())
        finally:
            p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(p.stderr.read().decode()[-2000:])
        with open(tmp, "rb") as fh:
            data = fh.read()
        os.remove(tmp)
        return data, "mp4", "video/mp4"

    raise ValueError(fmt)
