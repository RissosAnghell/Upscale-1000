"""
Procesos de foto / video / GIF que corren en segundo plano (sin llamadas a Streamlit).
Cada función recibe (id, ruta_entrada, parámetros, progreso) y devuelve un dict
con los datos del resultado, que se guarda en disco junto al trabajo.
"""

from __future__ import annotations

import os
import threading

import cv2
from PIL import Image

import json
import time

import enhancer as E
import genvideo as GV
import gif as G
import jobs as J
import video as V

_models: dict = {}
_mlock = threading.Lock()


def _model(p: dict, progress):
    """Carga (y guarda en memoria) el modelo de IA."""
    models = E.available_models()
    name = p["model_name"]
    if name not in models:
        name = next(iter(models))
    path = E.ensure_model(name, models[name], progress)
    key = (path, p["device"])
    with _mlock:
        if key not in _models:
            progress(0.03, "Cargando modelo…")
            _models.clear()
            _models[key] = E.load_model(path, p["device"])
        return _models[key]


def _ai_upscale(rgb, size, desc, half, p, progress=None):
    try:
        return E.ai_upscale(rgb, size, desc, half, p["device"], p["tile"], progress, fast=p["fast"])
    except RuntimeError as ex:
        if "out of memory" in str(ex).lower() and p["tile"] > 128:
            import torch

            torch.cuda.empty_cache()
            return E.ai_upscale(rgb, size, desc, half, p["device"], 128, progress, fast=p["fast"])
        raise


def _base(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0]


# --------------------------------------------------------------------------- foto
def run_photo(jid: str, src: str, p: dict, progress) -> dict:
    with open(src, "rb") as f:
        img = E.load_image(f.read())
    h0, w0 = img.rgb.shape[:2]
    W, H = p["W"], p["H"]

    rgb = E.denoise(img.rgb, p["dn"])
    if p["use_ai"]:
        desc, half = _model(p, progress)
        out = _ai_upscale(rgb, (W, H), desc, half, p, progress)
    else:
        out = E.classic_upscale(rgb, (W, H), progress)
    progress(0.92, "Mejoras finales…")
    out = E.vibrance(E.sharpen(E.local_contrast(out, p["lc"]), p["sh"]), p["vb"])
    alpha = E.upscale_alpha(img.alpha, (W, H)) if img.alpha is not None else None

    progress(0.96, "Guardando archivo de alta calidad…")
    blob, ext, mime = E.encode(out, alpha, p["fmt"], p["bits"], p["png_level"], p["dpi"], img.icc, img.exif)
    fname = f"{_base(p['input_name'])}_{W}x{H}.{ext}"
    with open(J.job_path(jid, "result." + ext), "wb") as f:
        f.write(blob)

    # vistas previas
    pw = min(W, 1600)
    Image.fromarray(E.to_uint8(E.resize_lanczos(out, (pw, int(H * pw / W))))).save(
        J.job_path(jid, "prev.jpg"), quality=90)
    cw, ch = min(600, W), min(600, H)
    cx, cy = (W - cw) // 2, (H - ch) // 2
    Image.fromarray(E.to_uint8(out[cy:cy + ch, cx:cx + cw])).save(J.job_path(jid, "crop_new.png"))
    sx, sy = w0 / W, h0 / H
    ox0, oy0 = int(cx * sx), int(cy * sy)
    ox1, oy1 = max(ox0 + 1, int((cx + cw) * sx)), max(oy0 + 1, int((cy + ch) * sy))
    Image.fromarray(E.to_uint8(img.rgb[oy0:oy1, ox0:ox1])).resize((cw, ch), Image.BICUBIC).save(
        J.job_path(jid, "crop_old.png"))
    return dict(file="result." + ext, name=fname, ext=ext, mime=mime, W=W, H=H, size=len(blob))


# --------------------------------------------------------------------------- video
def run_video(jid: str, src: str, p: dict, progress) -> dict:
    info = V.probe(src)
    W, H = p["W"], p["H"]
    dst = J.job_path(jid, "result.mp4")
    max_s = p["secs"] if p["limit"] else None
    if p["use_ai"]:
        desc, half = _model(p, progress)

        def frame_fn(fr):
            out = E.ai_upscale(fr, (W, H), desc, half, p["device"], p["tile"], None, fast=True)
            out = E.vibrance(E.sharpen(out, p["sh"]), p["vb"])
            if p["ct"]:
                out = (out - 0.5) * (1 + p["ct"]) + 0.5
            return out

        V.ai_video(src, dst, (W, H), info, frame_fn, p["codec"], p["rate_mode"], p["crf"],
                   p["mbps"], p["preset"], max_s, progress)
    else:
        V.classic_video(src, dst, (W, H), info, p["dn"], p["sh"], p["vb"], p["ct"], p["fps60"],
                        p["codec"], p["rate_mode"], p["crf"], p["mbps"], p["preset"], max_s, progress)
    return dict(file="result.mp4", name=f"{_base(p['input_name'])}_{W}x{H}.mp4", ext="mp4",
                mime="video/mp4", W=W, H=H, size=os.path.getsize(dst))


# --------------------------------------------------------------------------- gif
def run_gif(jid: str, src: str, p: dict, progress) -> dict:
    with open(src, "rb") as f:
        g = G.read_gif(f.read())
    W, H = p["W"], p["H"]
    pixel = p["pixel"]
    desc = half = None
    if p["use_ai"] and not pixel:
        desc, half = _model(p, progress)

    def rgb_fn(fr):
        if pixel:
            out = cv2.resize(fr, (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            fr = E.denoise(fr, p["dn"])
            if desc is not None:
                out = E.ai_upscale(fr, (W, H), desc, half, p["device"], p["tile"], None, fast=True)
            else:
                out = E.classic_upscale(fr, (W, H))
            out = E.sharpen(out, p["sh"])
        return E.vibrance(out, p["vb"])

    def alpha_fn(a):
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST if pixel else cv2.INTER_LINEAR)

    frames = G.upscale_frames(g, (W, H), rgb_fn, alpha_fn, progress)
    progress(0.92, f"Codificando {p['fmt']}…")
    blob, ext, mime = G.encode(frames, g.durations, g.loop, g.has_alpha, p["fmt"],
                               dither=p["dither"], webp_lossless=p["lossless"], bg=tuple(p["bg"]),
                               ffmpeg=V.ffmpeg_exe())
    with open(J.job_path(jid, "result." + ext), "wb") as f:
        f.write(blob)
    return dict(file="result." + ext, name=f"{_base(p['input_name'])}_{W}x{H}.{ext}", ext=ext,
                mime=mime, W=W, H=H, size=len(blob))


# --------------------------------------------------------------------------- foto -> video IA
def _scrub_token(jid: str):
    path = J.job_path(jid, "params.json")
    try:
        with open(path) as f:
            prm = json.load(f)
        if prm.pop("token", None) is not None:
            with open(path, "w") as f:
                json.dump(prm, f)
    except Exception:
        pass


def run_genvideo(jid: str, src: str, p: dict, progress) -> dict:
    token = GV.get_token(p.get("token", ""))
    if not token:
        raise RuntimeError("Falta la clave de Replicate.")
    pid = (J.read_state(jid) or {}).get("pred_id")
    try:
        if not pid:  # si el servidor se reinició, NO se crea otro (no se cobra dos veces)
            progress(0.03, "Preparando foto…")
            with open(src, "rb") as f:
                jpg = GV.prepare_image(f.read())
            progress(0.07, "Subiendo foto a Replicate…")
            inputs = dict(p.get("inputs", {}))
            inputs[p["image_key"]] = GV.upload_image(jpg, token)
            if p.get("prompt"):
                inputs["prompt"] = p["prompt"]
            pred = GV.create_prediction(p["slug"], p.get("version"), inputs, token)
            pid = pred["id"]
            J.write_state(jid, pred_id=pid, pred_started=time.time())
        started = (J.read_state(jid) or {}).get("pred_started", time.time())
        pred = GV.wait(pid, token, progress, started)

        url = GV.output_url(pred.get("output"))
        if not url:
            raise RuntimeError(f"El modelo no devolvió un video: {pred.get('output')!r}"[:400])
        progress(0.88, "Descargando video…")
        gen = J.job_path(jid, "gen.mp4")
        GV.download(url, gen)
        dst = J.job_path(jid, "result.mp4")
        info = V.probe(gen)
        W, H = info.width, info.height
        if p.get("upscale") and V.ffmpeg_exe() and p["upscale"] > max(W, H):
            W, H = V.target_size(info.width, info.height, p["upscale"])
            V.classic_video(gen, dst, (W, H), info, 0, 0.5, 0.0, 0.0, False, "H.264", "crf", 14, 0,
                            "veryfast", None,
                            lambda f, m: progress(0.9 + 0.09 * f, f"Escalando a {W}×{H}… {m}"))
            os.remove(gen)
        else:
            os.replace(gen, dst)
        return dict(file="result.mp4", name=f"{_base(p['input_name'])}_ia_{W}x{H}.mp4", ext="mp4",
                    mime="video/mp4", W=W, H=H, size=os.path.getsize(dst), slug=p["slug"],
                    prompt=p.get("prompt", ""))
    except J.Cancelled:
        if pid:
            GV.cancel_prediction(pid, token)
        raise
    finally:
        _scrub_token(jid)  # la clave no se queda guardada en disco


# --------------------------------------------------------------------------- video -> gif
def run_vgif(jid: str, src: str, p: dict, progress) -> dict:
    info = V.probe(src)
    ext = "webp" if p["fmt"] == "WebP" else "gif"
    dst = J.job_path(jid, "result." + ext)
    V.video_to_gif(src, dst, info, p["start"], p["duration"], p["fps"], p["width"], p["quality"],
                   p["dither"], p["fmt"], p["loop"], p["sharpen"], progress)
    with Image.open(dst) as im:
        W, H = im.size
    return dict(file="result." + ext, name=f"{_base(p['input_name'])}_{W}px.{ext}", ext=ext,
                mime=f"image/{ext}", W=W, H=H, size=os.path.getsize(dst))


RUNNERS = {"foto": run_photo, "video": run_video, "gif": run_gif, "genvideo": run_genvideo, "vgif": run_vgif}
