"""
Foto + descripción -> video con IA (estilo Canva), vía la API de Replicate.

Los modelos generativos de video (Kling, Veo, Seedance, Wan, Hailuo…) necesitan GPUs
enormes, así que se ejecutan en Replicate y se paga por video. La app lee el esquema
de cada modelo para saber cómo se llama el campo de imagen y qué opciones tiene
(duración, resolución, audio, etc.), así funciona con modelos nuevos sin tocar código.
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Callable, Optional

import requests
from PIL import Image, ImageOps

API = "https://api.replicate.com/v1"

# Modelos sugeridos (diciembre 2026). Puedes escribir cualquier otro "dueño/modelo".
SUGGESTED = {
    "kwaivgi/kling-v4-flash": "Kling 4.0 Flash · rápido y económico, 720p",
    "kwaivgi/kling-v4.0": "Kling 4.0 · 3 a 30 s, hasta 1080p",
    "google/veo-3.1-fast": "Veo 3.1 Fast · con audio nativo",
    "google/veo-3.1": "Veo 3.1 · máxima calidad, audio, 1080p",
    "google/gemini-omni-1.2-flash": "Gemini Omni 1.2 Flash · 3 a 15 s con audio",
    "bytedance/seedance-2.0-fast": "Seedance 2.0 Fast · muy buena relación calidad/precio",
    "minimax/hailuo-2.3-fast": "Hailuo 2.3 Fast · movimiento humano realista",
    "wan-video/wan-2.5-i2v-fast": "Wan 2.5 Fast · open source, con audio",
    "wan-video/wan-2.2-i2v-fast": "Wan 2.2 Fast · la opción más barata para probar",
}

IMAGE_KEYS = ["image", "start_image", "first_frame_image", "input_image", "first_frame",
              "start_frame", "image_url", "init_image"]
SKIP_KEYS = {"prompt"}

# Ideas rápidas para el prompt (se añaden al texto)
QUICK = {
    "🎥 Zoom lento hacia adelante": "slow cinematic push-in camera movement",
    "↔️ Paneo suave": "smooth slow camera pan",
    "🔄 Órbita alrededor": "camera slowly orbits around the subject",
    "💨 Viento en pelo/ropa": "gentle wind moving hair and clothes",
    "😊 Sonríe y mira a cámara": "the person smiles naturally and looks at the camera",
    "🌅 Luz cinematográfica": "cinematic lighting, golden hour, shallow depth of field",
    "✨ Partículas mágicas": "floating sparkling particles, magical atmosphere",
    "🌊 Agua y nubes en movimiento": "water flowing and clouds moving in the background",
}


def get_token(user_token: str = "") -> str:
    if user_token:
        return user_token.strip()
    tok = os.environ.get("REPLICATE_API_TOKEN", "")
    if not tok:
        try:
            import streamlit as st

            tok = st.secrets.get("REPLICATE_API_TOKEN", "")
        except Exception:
            tok = ""
    return tok


def _h(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _raise(r: requests.Response, what: str):
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail") or r.text
        except Exception:
            detail = r.text
        if r.status_code == 401:
            detail = "La clave de Replicate no es válida."
        elif r.status_code == 402:
            detail = "Tu cuenta de Replicate no tiene saldo o método de pago."
        elif r.status_code == 404:
            detail = "No existe ese modelo en Replicate (revisa el nombre dueño/modelo)."
        raise RuntimeError(f"{what}: {detail}")


# --------------------------------------------------------------------------- esquema
def _resolve(prop: dict, comps: dict) -> dict:
    """Resuelve allOf/$ref de OpenAPI para obtener enum/type."""
    out = dict(prop)
    refs = [prop["$ref"]] if "$ref" in prop else [a["$ref"] for a in prop.get("allOf", []) if "$ref" in a]
    for ref in refs:
        sub = comps.get(ref.split("/")[-1], {})
        for k, v in sub.items():
            out.setdefault(k, v)
    out.pop("allOf", None)
    return out


def fetch_model(slug: str, token: str) -> dict:
    """Devuelve {version, image_key, fields:[...], description}."""
    r = requests.get(f"{API}/models/{slug}", headers=_h(token), timeout=30)
    _raise(r, "No pude leer el modelo")
    m = r.json()
    lv = m.get("latest_version") or {}
    schema = lv.get("openapi_schema") or {}
    comps = schema.get("components", {}).get("schemas", {})
    inp = comps.get("Input", {})
    props = {k: _resolve(v, comps) for k, v in inp.get("properties", {}).items()}
    required = set(inp.get("required", []))
    return parse_fields(props, required) | dict(
        version=lv.get("id"), description=m.get("description", ""),
        url=m.get("url", f"https://replicate.com/{slug}"))


def parse_fields(props: dict, required: set) -> dict:
    image_key = next((k for k in IMAGE_KEYS if k in props), None)
    if image_key is None:  # cualquier campo tipo URI con "image" en el nombre
        image_key = next((k for k, v in props.items()
                          if "image" in k and v.get("format") == "uri" and "last" not in k and "end" not in k), None)
    fields = []
    for k, v in sorted(props.items(), key=lambda kv: kv[1].get("x-order", 999)):
        if k in SKIP_KEYS or k == image_key:
            continue
        t = v.get("type")
        if v.get("format") == "uri" or t in ("array", "object"):
            continue  # archivos extra (último fotograma, audio, referencias): no se usan aquí
        if "enum" in v:
            kind = "enum"
        elif t == "boolean":
            kind = "bool"
        elif t == "integer":
            kind = "int"
        elif t == "number":
            kind = "float"
        elif t == "string":
            kind = "str"
        else:
            continue
        fields.append(dict(key=k, kind=kind, title=v.get("title", k), desc=v.get("description", ""),
                           default=v.get("default"), enum=v.get("enum"), min=v.get("minimum"),
                           max=v.get("maximum"), required=k in required))
    return dict(image_key=image_key, has_prompt="prompt" in props, fields=fields)


# --------------------------------------------------------------------------- ejecutar
def prepare_image(data: bytes, max_side: int = 2048) -> bytes:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def upload_image(jpg: bytes, token: str) -> str:
    """Sube la foto a Replicate (Files API); si falla, usa data URI."""
    try:
        r = requests.post(f"{API}/files", headers=_h(token),
                          files={"content": ("foto.jpg", jpg, "image/jpeg")}, timeout=120)
        if r.status_code < 300:
            url = r.json().get("urls", {}).get("get")
            if url:
                return url
    except Exception:
        pass
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


def create_prediction(slug: str, version: Optional[str], inputs: dict, token: str) -> dict:
    if version:
        r = requests.post(f"{API}/predictions", headers=_h(token),
                          json={"version": version, "input": inputs}, timeout=120)
        if r.status_code in (404, 422) and "version" in r.text.lower():
            version = None  # modelos oficiales: se usan por nombre
    if not version:
        r = requests.post(f"{API}/models/{slug}/predictions", headers=_h(token),
                          json={"input": inputs}, timeout=120)
    _raise(r, "Replicate rechazó el trabajo")
    return r.json()


def get_prediction(pid: str, token: str) -> dict:
    r = requests.get(f"{API}/predictions/{pid}", headers=_h(token), timeout=60)
    _raise(r, "No pude consultar el trabajo")
    return r.json()


def cancel_prediction(pid: str, token: str) -> None:
    try:
        requests.post(f"{API}/predictions/{pid}/cancel", headers=_h(token), timeout=30)
    except Exception:
        pass


def output_url(out) -> Optional[str]:
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        vids = [o for o in out if isinstance(o, str)]
        mp4 = [o for o in vids if o.split("?")[0].endswith((".mp4", ".mov", ".webm"))]
        return (mp4 or vids or [None])[-1]
    if isinstance(out, dict):
        for k in ("video", "output", "url"):
            if isinstance(out.get(k), str):
                return out[k]
    return None


def wait(pid: str, token: str, progress: Callable[[float, str], None], started: float,
         expected_s: float = 120) -> dict:
    """Espera a que Replicate termine. El progreso es estimado (Replicate no lo da)."""
    while True:
        p = get_prediction(pid, token)
        status = p.get("status")
        if status == "succeeded":
            return p
        if status in ("failed", "canceled"):
            raise RuntimeError(f"Replicate: {p.get('error') or status}")
        el = time.time() - started
        frac = 0.15 + 0.7 * (1 - 1 / (1 + el / expected_s))  # avanza rápido y luego se frena
        txt = "En cola en Replicate…" if status == "starting" else "Generando video con IA…"
        progress(frac, f"{txt} {int(el)} s")
        time.sleep(4)


def download(url: str, dst: str) -> int:
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return os.path.getsize(dst)
