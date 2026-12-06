import importlib
import os
import tempfile
import time

import streamlit as st
from PIL import Image

import enhancer as E
import gif as G
import video as V

E = importlib.reload(E)  # usa siempre la última versión de los módulos
V = importlib.reload(V)
G = importlib.reload(G)

st.set_page_config(page_title="Mejorador de fotos y video 4K / 8K", page_icon="📸", layout="wide")
st.title("📸 Mejorador y escalador · Fotos y Video")
st.caption("Escalado real con IA (Real-ESRGAN) o clásico ultrarrápido. Exporta con máxima calidad.")

HAS_AI = E.torch_available()


@st.cache_resource(show_spinner=False)
def get_model(path: str, device: str):
    return E.load_model(path, device)


# ================================================================ barra lateral
with st.sidebar:
    st.header("⚙️ Motor")
    if HAS_AI:
        device = E.best_device()
        if device == "cpu":
            st.warning("Sin GPU (CPU). Usa **modo rápido** y el modelo **general v3**.")
        else:
            st.success(f"GPU disponible: **{device.upper()}** 🚀")
    else:
        device = "cpu"
        st.warning("PyTorch no instalado: solo modo clásico.")

    engine = st.radio("Método", ["IA (Real-ESRGAN)", "Clásico (rápido, sin IA)"],
                      index=0 if HAS_AI else 1, disabled=not HAS_AI)
    use_ai = engine.startswith("IA") and HAS_AI

    models = E.available_models()
    model_name = st.selectbox("Modelo", list(models), disabled=not use_ai,
                              help="general v3 es ~8x más rápido que x4plus y se ve casi igual en la mayoría de fotos.")
    fast = st.toggle("⚡ Modo rápido", value=True, disabled=not use_ai,
                     help="Una sola pasada de IA y no procesa píxeles que luego se descartan. "
                          "Desactívalo solo si buscas la máxima calidad y no te importa esperar.")
    with st.expander("Avanzado"):
        tile = st.select_slider("Tamaño de bloque IA", [128, 192, 256, 384, 512, 768, 1024],
                                512 if device == "cpu" else 384,
                                help="Más grande = algo más rápido pero usa más memoria.")


def load_ai(prog):
    path = E.ensure_model(model_name, models[model_name], prog)
    prog(0.03, "Cargando modelo…")
    return get_model(path, device)


tab_foto, tab_video, tab_gif = st.tabs(["📸 Foto", "🎬 Video", "🎞️ GIF"])

# ================================================================ FOTO
with tab_foto:
    cA, cB, cC = st.columns(3)
    with cA:
        st.markdown("**Tamaño final**")
        target_label = st.selectbox("Resolución", list(E.TARGETS) + ["Personalizado (lado largo en px)"],
                                    index=3, key="f_res")
        if target_label.startswith("Personalizado"):
            t_mode, t_val = "long", st.number_input("Lado largo (px)", 512, 16384, 5000, 100)
        else:
            t_mode, t_val = E.TARGETS[target_label]
    with cB:
        st.markdown("**Mejoras**")
        dn = st.slider("Reducir ruido / JPEG", 0, 15, 0, key="f_dn")
        lc = st.slider("Claridad", 0.0, 1.0, 0.15, 0.05, key="f_lc")
        sh = st.slider("Nitidez", 0.0, 2.0, 0.4, 0.1, key="f_sh")
        vb = st.slider("Viveza de color", -0.5, 0.8, 0.1, 0.05, key="f_vb")
    with cC:
        st.markdown("**Exportar**")
        fmt = st.selectbox("Formato", ["PNG", "TIFF", "JPEG"], key="f_fmt")
        bits, png_level = 8, 0
        if fmt in ("PNG", "TIFF"):
            bits = st.radio("Bits", [8, 16], horizontal=True, key="f_bits")
        if fmt == "PNG":
            png_level = st.slider("Compresión PNG (0 = más pesado)", 0, 9, 0, key="f_png")
        dpi = st.number_input("DPI", 72, 1200, 300, 50, key="f_dpi")

    up = st.file_uploader("Sube tu foto", type=["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp", "heic", "heif"])
    if up:
        data = up.getvalue()
        try:
            img = E.load_image(data)
        except Exception as ex:
            st.error(f"No pude abrir la imagen: {ex}")
            st.stop()
        h0, w0 = img.rgb.shape[:2]
        W, H = E.target_size(w0, h0, t_mode, t_val)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original", f"{w0}×{h0}")
        m2.metric("Resultado", f"{W}×{H}")
        m3.metric("Escala", f"x{W / w0:.2f}")
        m4.metric("Peso estimado", E.estimate_size_mb(W, H, fmt, bits, img.alpha is not None))

        key = (up.name, len(data), use_ai, model_name, fast, W, H, dn, lc, sh, vb, fmt, bits, png_level, dpi, tile)
        if st.button("✨ Mejorar foto", type="primary", use_container_width=True):
            bar = st.progress(0.0, "Preparando…")

            def prog(p, msg):
                bar.progress(float(min(max(p, 0), 1)), msg)

            t0 = time.time()
            try:
                rgb = E.denoise(img.rgb, dn)
                if use_ai:
                    desc, half = load_ai(prog)
                    try:
                        out = E.ai_upscale(rgb, (W, H), desc, half, device, tile, prog, fast=fast)
                    except RuntimeError as ex:
                        if "out of memory" in str(ex).lower() and tile > 128:
                            import torch
                            torch.cuda.empty_cache()
                            prog(0.1, "Memoria insuficiente, reintentando con bloques pequeños…")
                            out = E.ai_upscale(rgb, (W, H), desc, half, device, 128, prog, fast=fast)
                        else:
                            raise
                else:
                    out = E.classic_upscale(rgb, (W, H), prog)
                prog(0.92, "Mejoras finales…")
                out = E.vibrance(E.sharpen(E.local_contrast(out, lc), sh), vb)
                alpha = E.upscale_alpha(img.alpha, (W, H)) if img.alpha is not None else None
                prog(0.96, "Guardando archivo de alta calidad…")
                blob, ext, mime = E.encode(out, alpha, fmt, bits, png_level, dpi, img.icc, img.exif)
                bar.progress(1.0, f"Listo en {E._fmt_time(time.time() - t0)}")

                pw = min(W, 1600)
                prev = Image.fromarray(E.to_uint8(E.resize_lanczos(out, (pw, int(H * pw / W)))))
                cw, ch = min(600, W), min(600, H)
                cx, cy = (W - cw) // 2, (H - ch) // 2
                crop_new = Image.fromarray(E.to_uint8(out[cy:cy + ch, cx:cx + cw]))
                sx, sy = w0 / W, h0 / H
                ox0, oy0 = int(cx * sx), int(cy * sy)
                ox1, oy1 = max(ox0 + 1, int((cx + cw) * sx)), max(oy0 + 1, int((cy + ch) * sy))
                crop_old = Image.fromarray(E.to_uint8(img.rgb[oy0:oy1, ox0:ox1])).resize((cw, ch), Image.BICUBIC)
                st.session_state.result = dict(key=key, blob=blob, ext=ext, mime=mime, prev=prev,
                                               crop_new=crop_new, crop_old=crop_old, W=W, H=H)
                del out
            except Exception as ex:
                bar.empty()
                st.exception(ex)
                st.stop()

        res = st.session_state.get("result")
        if res and res["key"] == key:
            st.subheader("Comparación al 100 % (centro)")
            a, b = st.columns(2)
            a.image(res["crop_old"], caption="Original ampliado", use_container_width=True)
            b.image(res["crop_new"], caption="Mejorado", use_container_width=True)
            st.image(res["prev"], use_container_width=True,
                     caption=f"Vista previa reducida · archivo real {res['W']}×{res['H']}")
            name = up.name.rsplit(".", 1)[0] + f"_{res['W']}x{res['H']}.{res['ext']}"
            st.download_button(f"⬇️ Descargar {res['ext'].upper()} · {len(res['blob']) / 1e6:.1f} MB",
                               res["blob"], file_name=name, mime=res["mime"],
                               type="primary", use_container_width=True)
        elif res:
            st.info("Cambiaste ajustes: pulsa **Mejorar foto** otra vez.")

# ================================================================ GIF
with tab_gif:
    GRES = {"x2": ("factor", 2), "x3": ("factor", 3), "x4": ("factor", 4),
            "720 px lado largo": ("long", 720), "1080 px lado largo": ("long", 1080),
            "1920 px lado largo": ("long", 1920)}
    gA, gB, gC = st.columns(3)
    with gA:
        st.markdown("**Tamaño y método**")
        g_res = st.selectbox("Escalar a", list(GRES), index=2, key="g_res")
        g_method = st.radio("Método", ["Motor de la barra lateral (IA / clásico)",
                                       "Pixel art (bordes nítidos, sin suavizar)"], key="g_meth",
                            help="Para GIF de pixel art o emojis retro usa Pixel art: mantiene los píxeles cuadrados.")
    with gB:
        st.markdown("**Mejoras**")
        g_sh = st.slider("Nitidez", 0.0, 2.0, 0.3, 0.1, key="g_sh")
        g_vb = st.slider("Viveza de color", -0.5, 0.8, 0.1, 0.05, key="g_vb")
        g_dn = st.slider("Limpiar ruido/compresión", 0, 10, 0, key="g_dn")
    with gC:
        st.markdown("**Exportar**")
        g_fmt = st.selectbox("Formato", ["GIF", "WebP animado (millones de colores)",
                                         "APNG (sin pérdida, muy pesado)", "MP4 (para redes)"], key="g_fmt",
                             help="El GIF está limitado a 256 colores por fotograma. WebP/APNG conservan "
                                  "todo el color y la transparencia, y se ven en navegadores, WhatsApp y Discord.")
        g_fmt_key = g_fmt.split()[0]
        g_dither = st.checkbox("Difuminado (dithering)", True, key="g_dith",
                               disabled=g_fmt_key != "GIF", help="Suaviza degradados en GIF.")
        g_lossless = st.checkbox("WebP sin pérdida", False, key="g_ll", disabled=g_fmt_key != "WebP")
        g_bg = st.color_picker("Fondo para zonas transparentes (MP4)", "#000000", key="g_bg",
                               disabled=g_fmt_key != "MP4")

    gup = st.file_uploader("Sube tu GIF", type=["gif", "webp", "png", "apng"], key="gup")
    if gup:
        gdata = gup.getvalue()
        try:
            g = G.read_gif(gdata)
        except Exception as ex:
            st.error(f"No pude leer el GIF: {ex}")
            g = None
        if g:
            w0, h0 = g.size
            mode, val = GRES[g_res]
            W, H = E.target_size(w0, h0, mode, val)
            n_unique = len({hash(f.tobytes()) for f in g.frames})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original", f"{w0}×{h0}")
            m2.metric("Resultado", f"{W}×{H}")
            m3.metric("Fotogramas", f"{len(g.frames)}", f"{n_unique} únicos", delta_color="off")
            m4.metric("Duración", f"{sum(g.durations) / 1000:.1f} s")
            mem_mb = len(g.frames) * W * H * 4 / 1e6
            if mem_mb > 1500:
                st.warning(f"Muchos fotogramas a esa resolución (≈{mem_mb:.0f} MB en memoria). "
                           "Elige un tamaño menor si la app se reinicia.")
            if use_ai and device == "cpu" and g_method.startswith("Motor"):
                st.info(f"IA en CPU: se procesarán {n_unique} fotogramas únicos; puede tardar.")

            gkey = (gup.name, len(gdata), W, H, g_method, use_ai, model_name, g_sh, g_vb, g_dn,
                    g_fmt, g_dither, g_lossless, g_bg, tile)
            if st.button("🎞️ Mejorar GIF", type="primary", use_container_width=True):
                bar = st.progress(0.0, "Preparando…")

                def gprog(p, msg):
                    bar.progress(float(min(max(p, 0), 1)), msg)

                t0 = time.time()
                try:
                    pixel = g_method.startswith("Pixel")
                    desc = half = None
                    if use_ai and not pixel:
                        desc, half = load_ai(gprog)

                    def rgb_fn(fr):
                        if pixel:
                            import cv2
                            out = cv2.resize(fr, (W, H), interpolation=cv2.INTER_NEAREST)
                        else:
                            fr = E.denoise(fr, g_dn)
                            if desc is not None:
                                out = E.ai_upscale(fr, (W, H), desc, half, device, tile, None, fast=True)
                            else:
                                out = E.classic_upscale(fr, (W, H))
                            out = E.sharpen(out, g_sh)
                        return E.vibrance(out, g_vb)

                    def alpha_fn(a):
                        import cv2
                        interp = cv2.INTER_NEAREST if pixel else cv2.INTER_LINEAR
                        return cv2.resize(a, (W, H), interpolation=interp)

                    frames = G.upscale_frames(g, (W, H), rgb_fn, alpha_fn, gprog)
                    gprog(0.92, f"Codificando {g_fmt_key}…")
                    bgc = tuple(int(g_bg[i:i + 2], 16) for i in (1, 3, 5))
                    blob, ext, mime = G.encode(frames, g.durations, g.loop, g.has_alpha, g_fmt_key,
                                               dither=g_dither, webp_lossless=g_lossless, bg=bgc,
                                               ffmpeg=V.ffmpeg_exe())
                    del frames
                    bar.progress(1.0, f"Listo en {E._fmt_time(time.time() - t0)}")
                    st.session_state.gresult = dict(key=gkey, blob=blob, ext=ext, mime=mime, W=W, H=H)
                except Exception as ex:
                    bar.empty()
                    st.exception(ex)

            gres = st.session_state.get("gresult")
            a, b = st.columns(2)
            a.image(gdata, caption=f"Original {w0}×{h0}", use_container_width=True)
            if gres and gres["key"] == gkey:
                if gres["ext"] == "mp4":
                    b.video(gres["blob"], loop=True, autoplay=True, muted=True)
                elif len(gres["blob"]) < 25e6:
                    # vía HTML para que WebP/APNG también se vean animados
                    import base64
                    b64 = base64.b64encode(gres["blob"]).decode()
                    b.markdown(f'<img src="data:{gres["mime"]};base64,{b64}" style="width:100%">',
                               unsafe_allow_html=True)
                    b.caption(f"Mejorado {gres['W']}×{gres['H']}")
                else:
                    b.info("Archivo demasiado grande para la vista previa: descárgalo para verlo.")
                name = gup.name.rsplit(".", 1)[0] + f"_{gres['W']}x{gres['H']}.{gres['ext']}"
                st.download_button(f"⬇️ Descargar {gres['ext'].upper()} · {len(gres['blob']) / 1e6:.1f} MB",
                                   gres["blob"], file_name=name, mime=gres["mime"],
                                   type="primary", use_container_width=True)
            elif gres:
                b.info("Cambiaste ajustes: pulsa **Mejorar GIF** otra vez.")

# ================================================================ VIDEO
with tab_video:
    if not V.ffmpeg_exe():
        st.error("FFmpeg no está instalado. Añade `ffmpeg` a packages.txt (Streamlit Cloud) "
                 "o instálalo en tu PC.")
        st.stop()

    VRES = {"720p (1280)": 1280, "1080p Full HD (1920)": 1920, "1440p 2K (2560)": 2560, "4K UHD (3840)": 3840}
    vA, vB, vC = st.columns(3)
    with vA:
        st.markdown("**Tamaño final**")
        v_res = st.selectbox("Resolución", list(VRES), index=3, key="v_res")
        v_fps60 = st.checkbox("Suavizar a 60 fps (solo modo clásico, lento)", key="v_60",
                              disabled=use_ai)
        v_limit = st.checkbox("Procesar solo un tramo de prueba", value=True, key="v_lim",
                              help="Ideal para probar ajustes antes de procesar el video entero.")
        v_secs = st.number_input("Segundos a procesar", 1, 3600, 5, key="v_secs", disabled=not v_limit)
    with vB:
        st.markdown("**Mejoras**")
        v_dn = st.slider("Reducir ruido", 0, 10, 2 if not use_ai else 0, key="v_dn",
                         help="En modo clásico usa un filtro temporal (entre fotogramas), muy eficaz.")
        v_sh = st.slider("Nitidez", 0.0, 2.0, 0.6 if not use_ai else 0.3, 0.1, key="v_sh")
        v_vb = st.slider("Saturación", -0.3, 0.6, 0.1, 0.05, key="v_vb")
        v_ct = st.slider("Contraste", -0.2, 0.3, 0.03, 0.01, key="v_ct")
    with vC:
        st.markdown("**Exportar**")
        v_codec = st.radio("Códec", ["H.264", "H.265"], horizontal=True, key="v_codec",
                           help="H.264 es compatible con todo. H.265 da igual calidad en menos peso.")
        v_rate = st.radio("Control de calidad", ["Calidad constante (CRF)", "Bitrate fijo (más pesado)"],
                          key="v_rate")
        rate_mode = "bitrate" if v_rate.startswith("Bitrate") else "crf"
        v_crf = st.slider("CRF (menor = mejor y más pesado)", 10, 23, 14, key="v_crf",
                          disabled=rate_mode != "crf")
        v_mbps = st.slider("Bitrate (Mbps)", 10, 200, 80, 5, key="v_mbps", disabled=rate_mode != "bitrate")
        v_preset = st.select_slider("Velocidad de codificación", ["ultrafast", "veryfast", "fast", "medium", "slow"],
                                    "veryfast", key="v_preset",
                                    help="Más lento = un poco mejor calidad con el mismo peso.")

    vup = st.file_uploader("Sube tu video", type=["mp4", "mov", "m4v", "mkv", "avi", "webm"], key="vup")
    if vup:
        tmpdir = tempfile.mkdtemp()
        src = os.path.join(tmpdir, "in_" + os.path.basename(vup.name))
        with open(src, "wb") as f:
            f.write(vup.getbuffer())
        try:
            info = V.probe(src)
        except Exception as ex:
            st.error(f"No pude leer el video: {ex}")
            st.stop()

        W, H = V.target_size(info.width, info.height, VRES[v_res])
        secs = min(info.duration, v_secs) if v_limit else info.duration
        frames = int(secs * info.fps)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original", f"{info.width}×{info.height}", f"{info.fps:.0f} fps", delta_color="off")
        m2.metric("Resultado", f"{W}×{H}")
        m3.metric("Duración a procesar", f"{secs:.1f} s", f"{frames} fotogramas", delta_color="off")
        m4.metric("Peso estimado", V.estimate_mb((W, H), secs, rate_mode, v_crf, v_mbps))

        if use_ai and device == "cpu":
            st.warning(f"⚠️ IA en CPU: cada fotograma puede tardar varios segundos → "
                       f"{frames} fotogramas pueden ser **mucho** tiempo. Prueba primero con 2–5 s, "
                       f"o usa el modo clásico, que es casi en tiempo real.")

        vkey = (vup.name, vup.size, use_ai, model_name, W, H, v_dn, v_sh, v_vb, v_ct, v_fps60,
                v_codec, rate_mode, v_crf, v_mbps, v_preset, secs, tile)
        if st.button("🎬 Mejorar video", type="primary", use_container_width=True):
            bar = st.progress(0.0, "Preparando…")

            def vprog(p, msg):
                bar.progress(float(min(max(p, 0), 1)), msg)

            dst = os.path.join(tmpdir, "out.mp4")
            t0 = time.time()
            try:
                max_s = secs if v_limit else None
                if use_ai:
                    desc, half = load_ai(vprog)

                    def frame_fn(fr):
                        out = E.ai_upscale(fr, (W, H), desc, half, device, tile, None, fast=True)
                        out = E.sharpen(out, v_sh)
                        out = E.vibrance(out, v_vb)
                        if v_ct:
                            out = (out - 0.5) * (1 + v_ct) + 0.5
                        return out

                    V.ai_video(src, dst, (W, H), info, frame_fn, v_codec, rate_mode, v_crf, v_mbps,
                               v_preset, max_s, vprog)
                else:
                    V.classic_video(src, dst, (W, H), info, v_dn, v_sh, v_vb, v_ct, v_fps60,
                                    v_codec, rate_mode, v_crf, v_mbps, v_preset, max_s, vprog)
                with open(dst, "rb") as f:
                    vblob = f.read()
                bar.progress(1.0, f"Listo en {E._fmt_time(time.time() - t0)}")
                st.session_state.vresult = dict(key=vkey, blob=vblob, W=W, H=H)
            except Exception as ex:
                bar.empty()
                st.exception(ex)
                st.stop()

        vres = st.session_state.get("vresult")
        if vres and vres["key"] == vkey:
            st.video(vres["blob"])
            name = vup.name.rsplit(".", 1)[0] + f"_{vres['W']}x{vres['H']}.mp4"
            st.download_button(f"⬇️ Descargar MP4 · {len(vres['blob']) / 1e6:.1f} MB", vres["blob"],
                               file_name=name, mime="video/mp4", type="primary", use_container_width=True)
        elif vres:
            st.info("Cambiaste ajustes: pulsa **Mejorar video** otra vez.")
