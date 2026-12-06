# Mejorador de fotos 4K / 8K (Streamlit)

## Instalar y ejecutar

```bash
cd foto-upscaler
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# Con GPU NVIDIA, instala primero PyTorch con CUDA desde https://pytorch.org
pip install -r requirements.txt
streamlit run app.py
```

La primera vez que uses un modelo de IA se descarga solo (64 MB aprox.) a la carpeta `models/`.

## Qué hace

- **Escalado con IA (Real-ESRGAN)**: reconstruye texturas, bordes y detalle. Si hace falta (por ejemplo, una foto pequeña a 8K), aplica dos pasadas.
- Procesa la imagen **por bloques**, así llega a 8K sin quedarse sin memoria. Si la GPU se queda sin memoria, reintenta sola con bloques más pequeños.
- **Mejoras**: quitar ruido y artefactos JPEG, claridad (contraste local), nitidez y viveza de color.
- **Exportación sin pérdida**: PNG sin compresión, TIFF sin compresión de 8 o 16 bits, o JPEG calidad 100 (4:4:4). Conserva el perfil de color, el EXIF y los DPI.
- Muestra una comparación al 100 % entre el original ampliado y el resultado mejorado.

## Pesos aproximados de archivo

| Resolución | JPEG 100 | PNG 8 bits | TIFF/PNG 16 bits |
|---|---|---|---|
| 4K (3840×2880) | 8–12 MB | ~33 MB | ~66 MB |
| 8K (7680×5760) | 25–45 MB | ~130 MB | ~265 MB |

## Modelos extra

Puedes copiar cualquier modelo `.pth` o `.safetensors` compatible con spandrel en `models/` y aparecerá en el menú. Algunos ejemplos son 4x-UltraSharp y 4x_NMKD-Siax para fotos, y 4x_foolhardy_Remacri para fotos antiguas.

## Video (pestaña 🎬)

- **Modo clásico**: se procesa todo en FFmpeg (Lanczos, reducción de ruido temporal, nitidez y color). Va casi en tiempo real incluso sin GPU. Opcionalmente puede suavizar el video a 60 fps.
- **Modo IA**: pasa Real-ESRGAN por cada fotograma. Da mucha más calidad, pero sin GPU es muy lento. Prueba primero con el tramo de 5 s.
- Conserva el audio y respeta los videos verticales del móvil. Exporta en H.264 o H.265, con CRF o con bitrate fijo (para archivos pesados).
- En Streamlit Cloud, el archivo `packages.txt` instala FFmpeg automáticamente.

## Velocidad

- Con **modo rápido** activado y el modelo **general v3**, todo va muchas veces más rápido que con x4plus y doble pasada.
- La mayor diferencia la da una **GPU NVIDIA**: con ella va de 20 a 50 veces más rápido que en CPU.

## GIF (pestaña 🎞️)

- Escala GIF animados de x2 a x4 o hasta 1920 px, con IA, en modo clásico o en modo **Pixel art** (mantiene los bordes nítidos).
- Respeta la transparencia, la duración de cada fotograma y el bucle. Los fotogramas repetidos se procesan una sola vez.
- Formatos de salida: GIF (256 colores con difuminado), **WebP animado** (millones de colores, recomendado), APNG sin pérdida o MP4 para redes sociales.

## Trabajos en segundo plano

Cada foto, video o GIF se procesa **en el servidor**, aparte de tu conexión. Si el celular se bloquea, se apaga o cierras la app, el trabajo sigue:

- La dirección de la página guarda tu trabajo (`?foto=…`, `?video=…`, `?gif=…`). Al volver a abrirla, ves el progreso o el resultado.
- En la barra lateral, **Mis trabajos** muestra los últimos. Cada trabajo tiene un **código de 8 caracteres** que puedes pegar para recuperarlo desde cualquier dispositivo.
- Si el servidor se reinicia, los trabajos pendientes se retoman solos.
- Los resultados se guardan 24 h.

## Video a GIF (pestaña 🔁)

- **GIF máxima calidad**: cada fotograma lleva su propia paleta de 256 colores (lo máximo que permite el formato GIF), con difuminado ajustable.
- **GIF equilibrado**: una sola paleta optimizada para todo el clip, así el archivo pesa menos.
- **WebP animado sin pérdida**: conserva la calidad real del video, sin el límite de 256 colores. Se ve en WhatsApp, Telegram, Discord y navegadores.
- Puedes elegir el tramo (desde/hasta), el ancho, los fps (hasta 50), la nitidez y si se repite en bucle.

## Foto a Video IA (pestaña 🪄)

Subes una foto, escribes lo que quieres que pase y la IA genera el video.

- Usa **Replicate** (pago por video): Kling 4, Veo 3.1, Seedance 2, Wan, Hailuo, Gemini Omni, etc. También puedes escribir cualquier otro modelo con el formato `dueño/modelo`.
- La app lee las opciones de cada modelo (duración, resolución, audio, etc.) y arma el formulario automáticamente.
- Clave: créala en replicate.com/account/api-tokens y ponla en **Settings → Secrets** como en `.streamlit/secrets.toml.example`. También puedes escribirla en la app; en ese caso se borra del servidor al terminar el trabajo.
- Si el servidor se reinicia mientras se genera, retoma la misma generación y **no te cobra dos veces**.
- Opcionalmente escala el resultado a 1080p o 4K.
