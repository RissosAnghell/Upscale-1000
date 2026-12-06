import base64
import importlib
import secrets
import time

import streamlit as st

import enhancer as E
import gif as G
import jobs as J          # NO se recarga: mantiene la cola de trabajos del servidor
import pipelines as P
import video as V

E = importlib.reload(E)   # usa siempre la última versión de los módulos de procesado
V = importlib.reload(V)
G = importlib.reload(G)
P = importlib.reload(P)

st.set_page_config(page_title="Mejorador de fotos y video 4K / 8K", page_icon="📸", layout="wide")
J.worker()  # arranca la cola (y retoma trabajos si el servidor se reinició)

# identificador de este navegador en la URL: al recargar la página se recuperan tus trabajos
if "u" not in st.query_params:
    st.query_params["u"] = secrets.token_hex(4)
OWNER = st.query_params["u"]

st.title("📸 Mejorador y escalador · Fotos, Video y GIF")
st.caption("Los trabajos corren en el servidor: puedes bloquear el celular o cerrar la pestaña, "
           "y al volver verás el progreso o el resultado listo.")

HAS_AI = E.torch_available()
KIND_ICON = {"foto": "📸", "video": "🎬", "gif": "🎞️"}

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
                              help="general v3 es ~8x más rápido que x4plus.")
    fast = st.toggle("⚡ Modo rápido", value=True, disabled=not use_ai)
    with st.expander("Avanzado"):
        tile = st.select_slider("Tamaño de bloque IA", [128, 192, 256, 384, 512, 768, 1024],
                                512 if device == "cpu" else 384)

    st.header("🗂️ Mis trabajos")
    my_jobs = J.list_jobs(OWNER)
    if not my_jobs:
        st.caption("Aún no hay trabajos.")
    for s in my_jobs[:8]:
        status = {"queued": "⏳ en cola", "running": f"⚙️ {s['progress'] * 100:.0f} %", "done": "✅ listo",
                  "error": "❌ error", "cancelled": "🚫 cancelado"}.get(s["status"], s["status"])
        if st.button(f"{KIND_ICON.get(s['kind'], '')} {s['input'][:22]} · {status}", key=f"open_{s['id']}",
                     use_container_width=True):
            st.query_params[s["kind"]] = s["id"]
            st.rerun()
    code = st.text_input("¿Tienes un código de trabajo?", placeholder="Ej: 3FA9C21B").strip().upper()
    if code:
        s = J.read_state(code)
        if s:
            if st.query_params.get(s["kind"]) != code:
                J.write_state(code, owner=OWNER)  # lo añade a tu lista
                st.query_params[s["kind"]] = code
                st.rerun()
        else:
            st.error("No encontré ese código (los trabajos se borran a las 24 h).")


def ai_params() -> dict:
    return dict(use_ai=use_ai, model_name=model_name, device=device, tile=tile, fast=fast)


def submit(kind: str, params: dict, name: str, data: bytes):
    params = {**ai_params(), **params, "input_name": name}
    jid = J.create(kind, OWNER, params, name, data)
    st.query_params[kind] = jid
    st.rerun()


def fmt_time(sec: float) -> str:
    return E._fmt_time(max(0, sec))


@st.fragment(run_every=2)
def live_progress(kind: str, jid: str):
    s = J.read_state(jid)
    if s is None or s["status"] not in ("queued", "running"):
        st.rerun()  # terminó: recarga la página entera para mostrar el resultado
    if s["status"] == "queued":
        pos = J.queue_position(jid)
        st.info(f"⏳ En cola · {pos} trabajo(s) antes que el tuyo" if pos else "⏳ Empezando…")
    st.progress(float(s.get("progress", 0)), s.get("msg", ""))
    if s.get("started"):
        st.caption(f"Tiempo transcurrido: {fmt_time(time.time() - s['started'])}")
    if st.button("Cancelar", key=f"cancel_{jid}"):
        J.cancel(jid)


def job_panel(kind: str, render_result) -> bool:
    """Muestra el trabajo activo de esta pestaña. Devuelve True si hay uno."""
    jid = st.query_params.get(kind)
    if not jid:
        return False
    s = J.read_state(jid)
    if not s:
        st.warning("Ese trabajo ya no existe (se borran a las 24 h o tras una reinstalación).")
        if st.button("Empezar uno nuevo", key=f"gone_{kind}"):
            del st.query_params[kind]
            st.rerun()
        return True

    st.markdown(f"**{s['input']}** · código del trabajo: `{jid}`")
    if s["status"] in ("queued", "running"):
        st.caption("Puedes bloquear el celular o cerrar la app: el trabajo sigue. "
                   "Al volver, abre la misma página (o pega el código en *Mis trabajos*).")
        live_progress(kind, jid)
    elif s["status"] == "done":
        took = s.get("finished", 0) - s.get("started", 0)
        st.success(f"✅ Terminado en {fmt_time(took)}")
        render_result(jid, s["result"])
    elif s["status"] == "error":
        st.error(f"Falló: {s['msg']}")
        with st.expander("Detalles técnicos"):
            st.code(s.get("trace", ""))
    else:
        st.info("Trabajo cancelado.")

    if st.button("➕ Procesar otro archivo", key=f"new_{kind}", use_container_width=True):
        del st.query_params[kind]
        st.rerun()
    return True


def download(jid: str, r: dict, label: str):
    with open(J.job_path(jid, r["file"]), "rb") as f:
        st.download_button(f"⬇️ {label} · {r['size'] / 1e6:.1f} MB", f.read(), file_name=r["name"],
                           mime=r["mime"], type="primary", use_container_width=True, key=f"dl_{jid}")


def show_anim(container, jid: str, r: dict):
    path = J.job_path(jid, r["file"])
    if r["ext"] == "mp4":
        container.video(path, loop=True, autoplay=True, muted=True)
    elif r["size"] < 25e6:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        container.markdown(f'<img src="data:{r["mime"]};base64,{b64}" style="width:100%">',
                           unsafe_allow_html=True)
    else:
        container.info("Archivo demasiado grande para la vista previa: descárgalo para verlo.")


tab_foto, tab_video, tab_gif = st.tabs(["📸 Foto", "🎬 Video", "🎞️ GIF"])

# ================================================================ FOTO
with tab_foto:
    def photo_result(jid, r):
        a, b = st.columns(2)
        a.image(J.job_path(jid, "crop_old.png"), caption="Original ampliado (centro al 100 %)",
                use_container_width=True)
        b.image(J.job_path(jid, "crop_new.png"), caption="Mejorado (centro al 100 %)", use_container_width=True)
        st.image(J.job_path(jid, "prev.jpg"), use_container_width=True,
                 caption=f"Vista previa reducida · archivo real {r['W']}×{r['H']}")
        download(jid, r, f"Descargar {r['ext'].upper()}")

    if not job_panel("foto", photo_result):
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

        up = st.file_uploader("Sube tu foto",
                              type=["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp", "heic", "heif"])
        if up:
            data = up.getvalue()
            try:
                img = E.load_image(data)
            except Exception as ex:
                st.error(f"No pude abrir la imagen: {ex}")
                img = None
            if img is not None:
                h0, w0 = img.rgb.shape[:2]
                W, H = E.target_size(w0, h0, t_mode, t_val)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Original", f"{w0}×{h0}")
                m2.metric("Resultado", f"{W}×{H}")
                m3.metric("Escala", f"x{W / w0:.2f}")
                m4.metric("Peso estimado", E.estimate_size_mb(W, H, fmt, bits, img.alpha is not None))
                if st.button("✨ Mejorar foto", type="primary", use_container_width=True):
                    submit("foto", dict(W=W, H=H, dn=dn, lc=lc, sh=sh, vb=vb, fmt=fmt, bits=bits,
                                        png_level=png_level, dpi=dpi), up.name, data)

# ================================================================ GIF
with tab_gif:
    def gif_result(jid, r):
        s = J.read_state(jid)
        a, b = st.columns(2)
        with open(J.job_path(jid, s["input_file"]), "rb") as f:
            a.image(f.read(), caption="Original", use_container_width=True)
        show_anim(b, jid, r)
        b.caption(f"Mejorado {r['W']}×{r['H']}")
        download(jid, r, f"Descargar {r['ext'].upper()}")

    if not job_panel("gif", gif_result):
        GRES = {"x2": ("factor", 2), "x3": ("factor", 3), "x4": ("factor", 4),
                "720 px lado largo": ("long", 720), "1080 px lado largo": ("long", 1080),
                "1920 px lado largo": ("long", 1920)}
        gA, gB, gC = st.columns(3)
        with gA:
            st.markdown("**Tamaño y método**")
            g_res = st.selectbox("Escalar a", list(GRES), index=2, key="g_res")
            g_method = st.radio("Método", ["Motor de la barra lateral (IA / clásico)",
                                           "Pixel art (bordes nítidos, sin suavizar)"], key="g_meth")
        with gB:
            st.markdown("**Mejoras**")
            g_sh = st.slider("Nitidez", 0.0, 2.0, 0.3, 0.1, key="g_sh")
            g_vb = st.slider("Viveza de color", -0.5, 0.8, 0.1, 0.05, key="g_vb")
            g_dn = st.slider("Limpiar ruido/compresión", 0, 10, 0, key="g_dn")
        with gC:
            st.markdown("**Exportar**")
            g_fmt = st.selectbox("Formato", ["GIF", "WebP animado (millones de colores)",
                                             "APNG (sin pérdida, muy pesado)", "MP4 (para redes)"], key="g_fmt")
            g_fmt_key = g_fmt.split()[0]
            g_dither = st.checkbox("Difuminado (dithering)", True, key="g_dith", disabled=g_fmt_key != "GIF")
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
                if len(g.frames) * W * H * 4 / 1e6 > 1500:
                    st.warning("Muchos fotogramas a esa resolución: elige un tamaño menor si la app se reinicia.")
                st.image(gdata, caption="Original", width=min(w0 * 2, 500))
                if st.button("🎞️ Mejorar GIF", type="primary", use_container_width=True):
                    bgc = [int(g_bg[i:i + 2], 16) for i in (1, 3, 5)]
                    submit("gif", dict(W=W, H=H, pixel=g_method.startswith("Pixel"), sh=g_sh, vb=g_vb,
                                       dn=g_dn, fmt=g_fmt_key, dither=g_dither, lossless=g_lossless, bg=bgc),
                           gup.name, gdata)

# ================================================================ VIDEO
with tab_video:
    def video_result(jid, r):
        st.video(J.job_path(jid, r["file"]))
        download(jid, r, "Descargar MP4")

    if not job_panel("video", video_result):
        if not V.ffmpeg_exe():
            st.error("FFmpeg no está instalado. Añade `ffmpeg` a packages.txt (Streamlit Cloud) o instálalo en tu PC.")
        else:
            VRES = {"720p (1280)": 1280, "1080p Full HD (1920)": 1920, "1440p 2K (2560)": 2560, "4K UHD (3840)": 3840}
            vA, vB, vC = st.columns(3)
            with vA:
                st.markdown("**Tamaño final**")
                v_res = st.selectbox("Resolución", list(VRES), index=3, key="v_res")
                v_fps60 = st.checkbox("Suavizar a 60 fps (solo modo clásico, lento)", key="v_60", disabled=use_ai)
                v_limit = st.checkbox("Procesar solo un tramo de prueba", value=True, key="v_lim")
                v_secs = st.number_input("Segundos a procesar", 1, 3600, 5, key="v_secs", disabled=not v_limit)
            with vB:
                st.markdown("**Mejoras**")
                v_dn = st.slider("Reducir ruido", 0, 10, 2 if not use_ai else 0, key="v_dn")
                v_sh = st.slider("Nitidez", 0.0, 2.0, 0.6 if not use_ai else 0.3, 0.1, key="v_sh")
                v_vb = st.slider("Saturación", -0.3, 0.6, 0.1, 0.05, key="v_vb")
                v_ct = st.slider("Contraste", -0.2, 0.3, 0.03, 0.01, key="v_ct")
            with vC:
                st.markdown("**Exportar**")
                v_codec = st.radio("Códec", ["H.264", "H.265"], horizontal=True, key="v_codec")
                v_rate = st.radio("Control de calidad", ["Calidad constante (CRF)", "Bitrate fijo (más pesado)"],
                                  key="v_rate")
                rate_mode = "bitrate" if v_rate.startswith("Bitrate") else "crf"
                v_crf = st.slider("CRF (menor = mejor y más pesado)", 10, 23, 14, key="v_crf",
                                  disabled=rate_mode != "crf")
                v_mbps = st.slider("Bitrate (Mbps)", 10, 200, 80, 5, key="v_mbps", disabled=rate_mode != "bitrate")
                v_preset = st.select_slider("Velocidad de codificación",
                                            ["ultrafast", "veryfast", "fast", "medium", "slow"], "veryfast",
                                            key="v_preset")

            vup = st.file_uploader("Sube tu video", type=["mp4", "mov", "m4v", "mkv", "avi", "webm"], key="vup")
            if vup:
                import os
                import tempfile

                # probe necesita un archivo: lo guardamos una vez por subida
                pk = f"probe_{vup.name}_{vup.size}"
                if pk not in st.session_state:
                    tmp = os.path.join(tempfile.mkdtemp(), "probe" + os.path.splitext(vup.name)[1])
                    with open(tmp, "wb") as f:
                        f.write(vup.getbuffer())
                    try:
                        st.session_state[pk] = V.probe(tmp)
                    except Exception as ex:
                        st.session_state[pk] = ex
                    finally:
                        os.remove(tmp)
                info = st.session_state[pk]
                if isinstance(info, Exception):
                    st.error(f"No pude leer el video: {info}")
                else:
                    W, H = V.target_size(info.width, info.height, VRES[v_res])
                    secs = min(info.duration, v_secs) if v_limit else info.duration
                    frames = int(secs * info.fps)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Original", f"{info.width}×{info.height}", f"{info.fps:.0f} fps", delta_color="off")
                    m2.metric("Resultado", f"{W}×{H}")
                    m3.metric("A procesar", f"{secs:.1f} s", f"{frames} fotogramas", delta_color="off")
                    m4.metric("Peso estimado", V.estimate_mb((W, H), secs, rate_mode, v_crf, v_mbps))
                    if use_ai and device == "cpu":
                        st.warning("⚠️ IA en CPU es muy lenta para video. Prueba primero 2–5 s o usa el modo clásico.")
                    if st.button("🎬 Mejorar video", type="primary", use_container_width=True):
                        submit("video", dict(W=W, H=H, dn=v_dn, sh=v_sh, vb=v_vb, ct=v_ct, fps60=v_fps60,
                                             codec=v_codec, rate_mode=rate_mode, crf=v_crf, mbps=v_mbps,
                                             preset=v_preset, limit=v_limit, secs=float(secs)),
                               vup.name, bytes(vup.getbuffer()))
