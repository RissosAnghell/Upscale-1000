import time

import numpy as np
import streamlit as st
from PIL import Image

import importlib

import enhancer as E

E = importlib.reload(E)  # usa siempre la última versión de enhancer.py

st.set_page_config(page_title="Mejorador de fotos 4K / 8K", page_icon="📸", layout="wide")

st.title("📸 Mejorador y escalador de fotos · 4K / 8K")
st.caption("Escalado real con IA (Real-ESRGAN): reconstruye detalle, no solo estira píxeles. "
           "Exporta sin compresión para conservar toda la calidad.")

HAS_AI = E.torch_available()


@st.cache_resource(show_spinner=False)
def get_model(path: str, device: str):
    return E.load_model(path, device)


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("1 · Motor")
    if HAS_AI:
        device = E.best_device()
        st.success(f"IA disponible · dispositivo: **{device.upper()}**")
        if device == "cpu":
            st.info("Sin GPU: funciona, pero un 8K puede tardar varios minutos.")
    else:
        device = "cpu"
        st.warning("PyTorch/spandrel no instalados: solo modo clásico. "
                   "Instala `requirements.txt` para usar IA.")

    engine = st.radio("Método de escalado",
                      ["IA (Real-ESRGAN)", "Clásico (Lanczos + realce)"],
                      index=0 if HAS_AI else 1, disabled=not HAS_AI)
    use_ai = engine.startswith("IA") and HAS_AI

    models = E.available_models()
    model_name = st.selectbox("Modelo", list(models), disabled=not use_ai,
                              help="Pon otros .pth (ej. 4x-UltraSharp) en la carpeta /models y aparecerán aquí.")

    st.header("2 · Tamaño final")
    target_label = st.selectbox("Resolución", list(E.TARGETS) + ["Personalizado (lado largo en px)"],
                                index=3)
    if target_label.startswith("Personalizado"):
        t_mode, t_val = "long", st.number_input("Lado largo (px)", 512, 16384, 5000, 100)
    else:
        t_mode, t_val = E.TARGETS[target_label]

    st.header("3 · Mejoras")
    dn = st.slider("Reducir ruido / compresión JPEG (antes)", 0, 15, 0,
                   help="Útil en fotos de móvil o WhatsApp. La IA ya limpia bastante; súbelo solo si hace falta.")
    lc = st.slider("Contraste local / claridad", 0.0, 1.0, 0.15, 0.05)
    sh = st.slider("Nitidez final", 0.0, 2.0, 0.4, 0.1)
    vb = st.slider("Viveza de color", -0.5, 0.8, 0.1, 0.05)

    st.header("4 · Exportar")
    fmt = st.selectbox("Formato", ["PNG", "TIFF", "JPEG"],
                       help="PNG/TIFF = sin pérdida (archivos pesados). JPEG 100 = máxima calidad JPEG.")
    bits = 8
    png_level = 0
    if fmt in ("PNG", "TIFF"):
        bits = st.radio("Profundidad de color", [8, 16], horizontal=True,
                        format_func=lambda b: f"{b} bits" + (" (máx. calidad, doble de peso)" if b == 16 else ""))
    if fmt == "PNG":
        png_level = st.slider("Compresión PNG (0 = ninguna, más pesado)", 0, 9, 0)
    dpi = st.number_input("DPI (para impresión)", 72, 1200, 300, 50)

    with st.expander("Avanzado"):
        tile = st.select_slider("Tamaño de bloque IA", [128, 192, 256, 384, 512, 768], 384,
                                help="Bájalo si te quedas sin memoria de GPU.")

# ------------------------------------------------------------------ carga
up = st.file_uploader("Sube tu foto", type=["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp", "heic", "heif"])
if not up:
    st.info("Sube una imagen para empezar.")
    st.stop()

data = up.getvalue()
try:
    img = E.load_image(data)
except Exception as ex:
    st.error(f"No pude abrir la imagen: {ex}")
    st.stop()

h0, w0 = img.rgb.shape[:2]
W, H = E.target_size(w0, h0, t_mode, t_val)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Original", f"{w0}×{h0}", f"{w0 * h0 / 1e6:.1f} MP", delta_color="off")
c2.metric("Resultado", f"{W}×{H}", f"{W * H / 1e6:.1f} MP", delta_color="off")
c3.metric("Escala", f"x{W / w0:.2f}")
c4.metric("Peso estimado", E.estimate_size_mb(W, H, fmt, bits, img.alpha is not None))

if W * H > 140e6:
    st.warning("Resolución muy grande: necesitarás bastante RAM (más de 8 GB).")

key = (up.name, len(data), use_ai, model_name, W, H, dn, lc, sh, vb, fmt, bits, png_level, dpi, tile)

if st.button("✨ Mejorar foto", type="primary", use_container_width=True):
    bar = st.progress(0.0, "Preparando…")

    def prog(p, msg):
        bar.progress(float(min(max(p, 0), 1)), msg)

    t0 = time.time()
    try:
        rgb = E.denoise(img.rgb, dn)
        if use_ai:
            path = E.ensure_model(model_name, models[model_name], prog)
            prog(0.05, "Cargando modelo…")
            desc, half = get_model(path, device)
            try:
                out = E.ai_upscale(rgb, (W, H), desc, half, device, tile, prog)
            except RuntimeError as ex:
                if "out of memory" in str(ex).lower() and tile > 128:
                    prog(0.1, "Memoria insuficiente, reintentando con bloques más pequeños…")
                    import torch
                    torch.cuda.empty_cache()
                    out = E.ai_upscale(rgb, (W, H), desc, half, device, 128, prog)
                else:
                    raise
        else:
            out = E.classic_upscale(rgb, (W, H), prog)

        prog(0.92, "Aplicando mejoras finales…")
        out = E.local_contrast(out, lc)
        out = E.sharpen(out, sh)
        out = E.vibrance(out, vb)
        alpha = E.upscale_alpha(img.alpha, (W, H)) if img.alpha is not None else None

        prog(0.96, "Guardando archivo de alta calidad…")
        blob, ext, mime = E.encode(out, alpha, fmt, bits, png_level, dpi, img.icc, img.exif)
        bar.progress(1.0, f"Listo en {time.time() - t0:.1f} s")

        # vista previa reducida + recorte al 100 % para comparar detalle
        prev = Image.fromarray(E.to_uint8(E.resize_lanczos(out, (min(W, 1600), int(H * min(W, 1600) / W)))))
        st.session_state.result = dict(key=key, blob=blob, ext=ext, mime=mime, prev=prev,
                                       out_small=None, W=W, H=H)
        # recorte central
        cw, ch = min(600, W), min(600, H)
        cx, cy = (W - cw) // 2, (H - ch) // 2
        crop_new = E.to_uint8(out[cy:cy + ch, cx:cx + cw])
        sx, sy = w0 / W, h0 / H
        ox0, oy0 = int(cx * sx), int(cy * sy)
        ox1, oy1 = max(ox0 + 1, int((cx + cw) * sx)), max(oy0 + 1, int((cy + ch) * sy))
        crop_old = Image.fromarray(E.to_uint8(img.rgb[oy0:oy1, ox0:ox1])).resize((cw, ch), Image.BICUBIC)
        st.session_state.result.update(crop_new=Image.fromarray(crop_new), crop_old=crop_old)
        del out
    except Exception as ex:
        bar.empty()
        st.exception(ex)
        st.stop()

res = st.session_state.get("result")
if res and res["key"] == key:
    st.subheader("Comparación al 100 % (centro de la foto)")
    a, b = st.columns(2)
    a.image(res["crop_old"], caption="Original ampliado (bicúbico)", use_container_width=True)
    b.image(res["crop_new"], caption="Mejorado", use_container_width=True)

    st.subheader("Resultado completo")
    st.image(res["prev"], use_container_width=True,
             caption=f"Vista previa reducida · archivo real: {res['W']}×{res['H']}")

    name = up.name.rsplit(".", 1)[0] + f"_{res['W']}x{res['H']}.{res['ext']}"
    st.download_button(f"⬇️ Descargar {res['ext'].upper()} · {len(res['blob']) / 1e6:.1f} MB",
                       res["blob"], file_name=name, mime=res["mime"],
                       type="primary", use_container_width=True)
elif res:
    st.info("Cambiaste ajustes: pulsa **Mejorar foto** otra vez.")
