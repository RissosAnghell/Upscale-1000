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
