import base64
import importlib
import secrets
import time

import streamlit as st

import enhancer as E
import genvideo as GV
import gif as G
import jobs as J          # NO se recarga: mantiene la cola de trabajos del servidor
import pipelines as P
import video as V

E = importlib.reload(E)   # usa siempre la última versión de los módulos de procesado
V = importlib.reload(V)
G = importlib.reload(G)
GV = importlib.reload(GV)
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
KIND_ICON = {"foto": "📸", "video": "🎬", "gif": "🎞️", "vgif": "🔁", "genvideo": "🪄"}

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


def probe_upload(up):
    """Lee la info de un video subido (una vez por archivo)."""
    import os
    import tempfile

    pk = f"probe_{up.name}_{up.size}"
    if pk not in st.session_state:
        tmp = os.path.join(tempfile.mkdtemp(), "probe" + os.path.splitext(up.name)[1])
        with open(tmp, "wb") as f:
            f.write(up.getbuffer())
        try:
            st.session_state[pk] = V.probe(tmp)
        except Exception as ex:
            st.session_state[pk] = ex
        finally:
            os.remove(tmp)
    return st.session_state[pk]


tab_foto, tab_video, tab_gif, tab_vgif, tab_gen = st.tabs(
    ["📸 Foto", "🎬 Video", "🎞️ GIF", "🔁 Video a GIF", "🪄 Foto a Video IA"])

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

# ================================================================ VIDEO -> GIF
with tab_vgif:
    def vgif_result(jid, r):
        show_anim(st, jid, r)
        st.caption(f"{r['W']}×{r['H']} · {r['ext'].upper()}")
        download(jid, r, f"Descargar {r['ext'].upper()}")

    if not job_panel("vgif", vgif_result):
        if not V.ffmpeg_exe():
            st.error("FFmpeg no está instalado (packages.txt).")
        else:
            gA, gB, gC = st.columns(3)
            with gA:
                st.markdown("**Calidad**")
                q_opt = st.radio("Tipo de salida", [
                    "GIF · máxima calidad (256 colores propios por fotograma)",
                    "GIF · equilibrado (más liviano)",
                    "WebP animado · SIN pérdida (calidad real del video)",
                    "WebP animado · alta calidad (liviano)"], key="vg_q",
                    help="El GIF tiene un límite de 256 colores por fotograma: con paleta propia por "
                         "fotograma y difuminado es lo máximo que permite. WebP animado no tiene ese límite "
                         "y se ve en WhatsApp, Telegram, Discord y navegadores.")
                vg_fmt = "WebP" if q_opt.startswith("WebP") else "GIF"
                vg_quality = "max" if ("máxima" in q_opt or "SIN" in q_opt) else "balanced"
                vg_dither = st.selectbox("Difuminado (GIF)", ["sierra2_4a", "floyd_steinberg", "bayer", "none"],
                                         key="vg_d", disabled=vg_fmt != "GIF",
                                         help="sierra2_4a: degradados suaves. bayer: patrón fijo, archivos más livianos. "
                                              "none: colores planos (dibujos/animación).")
            with gB:
                st.markdown("**Tamaño y fluidez**")
                vg_w = st.select_slider("Ancho (px)", [320, 480, 640, 720, 800, 960, 1080, 1280, 1920, 0], 0,
                                        format_func=lambda x: "Original" if x == 0 else f"{x}", key="vg_w")
                vg_fps = st.select_slider("Fotogramas por segundo", [10, 12, 15, 20, 25, 33, 50], 25, key="vg_fps",
                                          help="50 es el máximo real de un GIF. 25 se ve fluido y pesa la mitad.")
                vg_sh = st.slider("Nitidez", 0.0, 1.5, 0.0, 0.1, key="vg_sh")
                vg_loop = st.checkbox("Repetir en bucle", True, key="vg_loop")
            vup2 = st.file_uploader("Sube tu video", type=["mp4", "mov", "m4v", "mkv", "avi", "webm"], key="vgup")
            if vup2:
                info = probe_upload(vup2)
                if isinstance(info, Exception):
                    st.error(f"No pude leer el video: {info}")
                else:
                    with gC:
                        st.markdown("**Tramo**")
                        dur_total = max(info.duration, 0.1)
                        rng = st.slider("Desde / hasta (s)", 0.0, float(round(dur_total, 1)),
                                        (0.0, float(min(round(dur_total, 1), 6.0))), 0.1, key="vg_rng")
                    start, length = rng[0], max(0.1, rng[1] - rng[0])
                    w_out = min(vg_w or info.width, info.width)
                    h_out = int(info.height * w_out / info.width)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Video", f"{info.width}×{info.height}", f"{info.fps:.0f} fps", delta_color="off")
                    m2.metric("Salida", f"{w_out}×{h_out}", f"{vg_fps} fps", delta_color="off")
                    m3.metric("Duración", f"{length:.1f} s", f"{int(length * vg_fps)} fotogramas", delta_color="off")
                    m4.metric("Peso estimado", V.estimate_gif_mb(w_out, h_out, vg_fps, length, vg_fmt, vg_quality))
                    if vg_fmt == "GIF" and w_out * h_out * vg_fps * length > 400e6:
                        st.warning("GIF muy grande: muchos sitios limitan el tamaño. Baja el ancho, los fps o "
                                   "acorta el tramo, o usa WebP.")
                    if st.button("🔁 Convertir", type="primary", use_container_width=True):
                        submit("vgif", dict(start=start, duration=length, fps=vg_fps, width=vg_w,
                                            quality=vg_quality, dither=vg_dither, fmt=vg_fmt, loop=vg_loop,
                                            sharpen=vg_sh), vup2.name, bytes(vup2.getbuffer()))

# ================================================================ FOTO -> VIDEO IA
@st.cache_data(ttl=3600, show_spinner=False)
def model_schema(slug: str, token: str):
    return GV.fetch_model(slug, token)


def field_widget(f: dict, prefix: str):
    k, label, hlp, d = f"{prefix}_{f['key']}", f["title"], (f["desc"] or None), f["default"]
    if f["kind"] == "enum":
        opts = f["enum"]
        return st.selectbox(label, opts, opts.index(d) if d in opts else 0, key=k, help=hlp)
    if f["kind"] == "bool":
        return st.checkbox(label, bool(d), key=k, help=hlp)
    if f["kind"] == "int" and f["min"] is not None and f["max"] is not None and f["max"] - f["min"] <= 300:
        return st.slider(label, int(f["min"]), int(f["max"]), int(d if d is not None else f["min"]), key=k, help=hlp)
    if f["kind"] in ("int", "float"):
        txt = st.text_input(label, "" if d is None else str(d), key=k, help=hlp,
                            placeholder="vacío = valor por defecto")
        try:
            return (int if f["kind"] == "int" else float)(txt) if txt.strip() else None
        except ValueError:
            st.caption("⚠️ número no válido, se ignora")
            return None
    return st.text_input(label, d or "", key=k, help=hlp) or None


with tab_gen:
    def gen_result(jid, r):
        st.video(J.job_path(jid, r["file"]))
        st.caption(f"Modelo: `{r.get('slug', '')}` · {r['W']}×{r['H']}")
        if r.get("prompt"):
            st.caption(f"Descripción: {r['prompt']}")
        download(jid, r, "Descargar MP4")

    if not job_panel("genvideo", gen_result):
        st.markdown("Sube una foto, describe lo que quieres que pase y la IA crea el video. "
                    "Se genera en **Replicate** (servicio de pago por video, con modelos como Kling, Veo, "
                    "Seedance, Wan y Hailuo).")
        server_token = GV.get_token()
        if server_token:
            token = server_token
            st.caption("🔑 Clave de Replicate configurada en el servidor.")
        else:
            token = st.text_input("Clave de API de Replicate", type="password", key="rep_tok",
                                  placeholder="r8_…",
                                  help="Créala en replicate.com/account/api-tokens. Para no escribirla siempre, "
                                       "agrégala en Streamlit Cloud → Settings → Secrets como "
                                       "REPLICATE_API_TOKEN = \"r8_...\"")
        c1, c2 = st.columns([2, 1])
        with c1:
            choice = st.selectbox("Modelo de IA", list(GV.SUGGESTED) + ["Otro (escribir nombre)"],
                                  format_func=lambda x: f"{GV.SUGGESTED[x]}  ·  {x}" if x in GV.SUGGESTED else x,
                                  key="gen_model")
            slug = st.text_input("Nombre del modelo (dueño/modelo)", key="gen_custom",
                                 placeholder="ej: luma/ray-3.2").strip() if choice.startswith("Otro") else choice
        with c2:
            upscale = st.selectbox("Escalar resultado", [0, 1920, 3840], key="gen_up",
                                   format_func=lambda x: {0: "No (tamaño del modelo)", 1920: "a 1080p",
                                                          3840: "a 4K"}[x],
                                   help="Escalado rápido con FFmpeg al terminar. Para máxima calidad, pasa "
                                        "luego el video por la pestaña 🎬 Video con IA.")

        schema = None
        if token and slug and "/" in slug:
            try:
                with st.spinner("Leyendo opciones del modelo…"):
                    schema = model_schema(slug, token)
            except Exception as ex:
                st.error(str(ex))
        elif not token:
            st.info("Escribe tu clave de Replicate para ver las opciones del modelo.")

        if schema:
            if not schema["image_key"]:
                st.error("Este modelo no acepta una foto de entrada (es solo texto a video). Elige otro.")
            else:
                st.caption(f"[Ver modelo y precio en Replicate]({schema['url']}) · {schema['description'][:160]}")
                pic = st.file_uploader("📷 Tu foto", type=["jpg", "jpeg", "png", "webp", "heic", "heif"], key="gen_img")
                prompt = st.text_area("✍️ ¿Qué quieres que pase en el video?", key="gen_prompt", height=110,
                                      placeholder="Ej: la mujer se da vuelta, sonríe a la cámara y el viento mueve su "
                                                  "cabello; la cámara se acerca lentamente")
                quick = st.pills("Ideas rápidas (se añaden a tu descripción)", list(GV.QUICK),
                                 selection_mode="multi", key="gen_quick")
                full_prompt = ", ".join([prompt.strip()] * bool(prompt.strip()) + [GV.QUICK[q] for q in quick or []])

                inputs = {}
                if schema["fields"]:
                    with st.expander("⚙️ Opciones del modelo (duración, resolución, audio…)", expanded=True):
                        cols = st.columns(3)
                        for i, f in enumerate(schema["fields"]):
                            with cols[i % 3]:
                                v = field_widget(f, slug.replace("/", "_"))
                            if v is not None and (v != f["default"] or f["required"]):
                                inputs[f["key"]] = v
                if pic:
                    st.image(pic, width=320)
                    can = bool(full_prompt) or not schema["has_prompt"]
                    if not can:
                        st.caption("Escribe una descripción para crear el video.")
                    if st.button("🪄 Crear video", type="primary", use_container_width=True, disabled=not can):
                        submit("genvideo", dict(slug=slug, version=schema.get("version"),
                                                image_key=schema["image_key"], prompt=full_prompt,
                                                inputs=inputs, upscale=upscale,
                                                token="" if server_token else token),
                               pic.name, pic.getvalue())
