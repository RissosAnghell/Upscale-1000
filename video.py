"""
Mejora y escalado de video.

- Modo clásico: todo dentro de FFmpeg (Lanczos + reducción de ruido temporal hqdn3d +
  nitidez + color). Muy rápido, sirve incluso en servidores sin GPU.
- Modo IA: decodifica cada fotograma con FFmpeg, lo pasa por el modelo (Real-ESRGAN)
  y lo vuelve a codificar. Calidad mucho mayor, pero lento sin GPU.
- Conserva el audio y exporta en H.264 o H.265 con calidad alta (CRF) o bitrate fijo.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

ProgressCB = Optional[Callable[[float, str], None]]


def ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    has_audio: bool


def probe(path: str) -> VideoInfo:
    """Lee resolución, fps, duración y audio (ya con la rotación del móvil aplicada)."""
    exe = ffmpeg_exe()
    probe_exe = shutil.which("ffprobe")
    if probe_exe:
        out = subprocess.run(
            [probe_exe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
            capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
        v = next(s for s in d["streams"] if s["codec_type"] == "video")
        has_audio = any(s["codec_type"] == "audio" for s in d["streams"])
        w, h = int(v["width"]), int(v["height"])
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        rot = int(v.get("tags", {}).get("rotate", rot))
        if abs(rot) % 180 == 90:
            w, h = h, w
        num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1").split("/")
        fps = float(num) / float(den) if float(den) else 30.0
        dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0)
    else:
        # sin ffprobe: lo sacamos del texto de ffmpeg -i
        err = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
        w, h = int(m.group(1)), int(m.group(2))
        mf = re.search(r"([\d.]+) fps", err)
        fps = float(mf.group(1)) if mf else 30.0
        md = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
        dur = int(md.group(1)) * 3600 + int(md.group(2)) * 60 + float(md.group(3)) if md else 0
        has_audio = "Audio:" in err
        mr = re.search(r"rotation of (-?[\d.]+)", err)
        if mr and abs(int(float(mr.group(1)))) % 180 == 90:
            w, h = h, w
    return VideoInfo(w, h, fps, dur, max(1, int(round(dur * fps))), has_audio)


def _encoder_args(codec: str, rate_mode: str, crf: int, mbps: float, preset: str) -> list[str]:
    if codec == "H.265":
        args = ["-c:v", "libx265", "-tag:v", "hvc1", "-preset", preset]
    else:
        args = ["-c:v", "libx264", "-preset", preset]
    if rate_mode == "bitrate":
        b = f"{mbps:g}M"
        args += ["-b:v", b, "-maxrate", b, "-bufsize", f"{mbps * 2:g}M"]
    else:
        args += ["-crf", str(crf)]
    return args + ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def _fmt(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s"


def _even(x: int) -> int:
    return x - (x % 2)


def target_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(w, h)
    return _even(int(round(w * s))), _even(int(round(h * s)))


# --------------------------------------------------------------------------- #
# Modo clásico: 100 % FFmpeg
# --------------------------------------------------------------------------- #
def classic_video(src: str, dst: str, size: tuple[int, int], info: VideoInfo,
                  denoise: int, sharpen: float, saturation: float, contrast: float,
                  fps60: bool, codec: str, rate_mode: str, crf: int, mbps: float,
                  preset: str, max_seconds: Optional[float], progress: ProgressCB = None) -> None:
    W, H = size
    vf = []
    if denoise > 0:
        vf.append(f"hqdn3d={denoise}:{denoise * 0.75:.2f}:{denoise * 1.5:.2f}:{denoise * 1.1:.2f}")
    vf.append(f"scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int")
    if sharpen > 0:
        vf.append(f"unsharp=5:5:{sharpen:.2f}:5:5:0")
    if saturation != 0 or contrast != 0:
        vf.append(f"eq=saturation={1 + saturation:.2f}:contrast={1 + contrast:.2f}")
    if fps60 and info.fps < 50:
        vf.append("minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", src]
    if max_seconds:
        cmd += ["-t", f"{max_seconds}"]
    cmd += ["-vf", ",".join(vf), "-map", "0:v:0", "-map", "0:a?",
            *_encoder_args(codec, rate_mode, crf, mbps, preset),
            "-c:a", "aac", "-b:a", "320k", "-progress", "pipe:1", "-nostats", dst]
    total = min(info.duration, max_seconds or info.duration) or 1
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in p.stdout:
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try:
                t = int(line.split("=")[1]) / 1e6
            except ValueError:
                continue
            frac = min(t / total, 1)
            eta = (time.time() - t0) / frac * (1 - frac) if frac > 0.01 else 0
            if progress:
                progress(frac * 0.98, f"Procesando {t:.0f}/{total:.0f} s · quedan ~{_fmt(eta)}")
    if p.wait() != 0:
        raise RuntimeError("FFmpeg falló:\n" + p.stderr.read()[-2000:])


# --------------------------------------------------------------------------- #
# Modo IA: fotograma a fotograma
# --------------------------------------------------------------------------- #
def ai_video(src: str, dst: str, size: tuple[int, int], info: VideoInfo,
             frame_fn: Callable[[np.ndarray], np.ndarray],
             codec: str, rate_mode: str, crf: int, mbps: float, preset: str,
             max_seconds: Optional[float], progress: ProgressCB = None) -> None:
    """frame_fn recibe un fotograma RGB float32 [0,1] y devuelve otro de tamaño `size`."""
    exe = ffmpeg_exe()
    W, H = size
    w0, h0 = info.width, info.height
    total = int(round(min(info.duration, max_seconds or info.duration) * info.fps)) or info.frames

    dec_cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", src]
    if max_seconds:
        dec_cmd += ["-t", f"{max_seconds}"]
    # fps fijo para que audio y video queden sincronizados aunque el móvil grabe a fps variable
    dec_cmd += ["-map", "0:v:0", "-vf", f"fps={info.fps:.6f}", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    enc_cmd = [exe, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{info.fps:.6f}", "-i", "pipe:0",
               "-i", src]
    if max_seconds:
        enc_cmd += ["-t", f"{max_seconds}"]
    enc_cmd += ["-map", "0:v:0", "-map", "1:a?", *_encoder_args(codec, rate_mode, crf, mbps, preset),
                "-c:a", "aac", "-b:a", "320k", "-shortest", dst]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = w0 * h0 * 3
    n, t0 = 0, time.time()
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h0, w0, 3).astype(np.float32) / 255
            out = frame_fn(frame)
            if out.shape[1] != W or out.shape[0] != H:
                import cv2

                out = cv2.resize(out, (W, H), interpolation=cv2.INTER_LANCZOS4)
            enc.stdin.write((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
            n += 1
            if progress:
                el = time.time() - t0
                eta = el / n * max(total - n, 0)
                progress(min(n / max(total, 1), 1) * 0.98,
                         f"Fotograma {n}/{total} · {n / el:.2f} fps · quedan ~{_fmt(eta)}")
    finally:
        try:
            enc.stdin.close()
        except Exception:
            pass
        dec.stdout.close()
        dec.wait()
    if enc.wait() != 0:
        raise RuntimeError("FFmpeg (codificar) falló:\n" + enc.stderr.read().decode()[-2000:])
    if n == 0:
        raise RuntimeError("No se pudo leer ningún fotograma:\n" + dec.stderr.read().decode()[-2000:])


def estimate_mb(size: tuple[int, int], seconds: float, rate_mode: str, crf: int, mbps: float) -> str:
    if rate_mode == "bitrate":
        return f"≈ {mbps * seconds / 8:.0f} MB"
    W, H = size
    # aproximación para x264 con material real (muy variable según la escena)
    mbps_est = W * H / 1e6 * 4.8 * 2 ** ((18 - crf) / 6)
    mb = mbps_est * seconds / 8
    return f"≈ {mb * 0.5:.0f}–{mb * 1.5:.0f} MB"


# --------------------------------------------------------------------------- #
# Video -> GIF / WebP animado de máxima calidad
# --------------------------------------------------------------------------- #
def video_to_gif(src: str, dst: str, info: VideoInfo, start: float, duration: float, fps: float,
                 width: int, quality: str, dither: str, fmt: str, loop: bool,
                 sharpen: float = 0.0, progress: ProgressCB = None) -> None:
    """quality: 'max' = paleta propia de 256 colores en CADA fotograma (lo mejor que
    permite el formato GIF); 'balanced' = una paleta optimizada para todo el clip
    (archivo más liviano, sin parpadeo de colores).
    fmt 'GIF' o 'WebP' (WebP animado: millones de colores, casi sin pérdida)."""
    exe = ffmpeg_exe()
    w_out = min(width, info.width) if width else info.width
    w_out -= w_out % 2
    pre = [f"fps={fps:g}", f"scale={w_out}:-2:flags=lanczos+accurate_rnd+full_chroma_int"]
    if sharpen > 0:
        pre.append(f"unsharp=5:5:{sharpen:.2f}:5:5:0")
    chain = ",".join(pre)
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-t", f"{duration:.3f}", "-i", src]

    if fmt == "WebP":
        lossless = "1" if quality == "max" else "0"
        cmd += ["-vf", chain, "-an", "-c:v", "libwebp_anim", "-lossless", lossless, "-quality", "100" if lossless == "1" else "95",
                "-compression_level", "4", "-loop", "0" if loop else "1", "-progress", "pipe:1", "-nostats", dst]
    else:
        if quality == "max":
            graph = (f"[0:v]{chain},split[a][b];[a]palettegen=stats_mode=single:max_colors=256[p];"
                     f"[b][p]paletteuse=new=1:dither={dither}")
        else:
            graph = (f"[0:v]{chain},split[a][b];[a]palettegen=stats_mode=diff:max_colors=256[p];"
                     f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
        cmd += ["-filter_complex", graph, "-an", "-loop", "0" if loop else "-1",
                "-progress", "pipe:1", "-nostats", dst]

    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in p.stdout:
        if line.startswith(("out_time_us=", "out_time_ms=")) and progress:
            try:
                t = int(line.split("=")[1]) / 1e6
            except ValueError:
                continue
            frac = min(max(t / max(duration, 0.1), 0), 1)
            eta = (time.time() - t0) / frac * (1 - frac) if frac > 0.02 else 0
            progress(0.05 + frac * 0.9, f"Convirtiendo {t:.1f}/{duration:.1f} s · quedan ~{_fmt(eta)}")
    if p.wait() != 0:
        raise RuntimeError("FFmpeg falló:\n" + p.stderr.read()[-2000:])


def estimate_gif_mb(w: int, h: int, fps: float, seconds: float, fmt: str, quality: str) -> str:
    px = w * h * fps * seconds
    if fmt == "WebP":
        k = (0.1, 0.4) if quality == "max" else (0.03, 0.1)
        return f"≈ {px * k[0] / 1e6:.0f}–{px * k[1] / 1e6:.0f} MB"
    k = (0.25, 0.6) if quality == "max" else (0.15, 0.45)
    return f"≈ {px * k[0] / 1e6:.0f}–{px * k[1] / 1e6:.0f} MB"
