import os
import whisper

from config.ffmpeg_config import FFMPEG_PATH


AUDIO = "resultados/Download.wav"
SALIDA = "resultados/transcripcion.txt"


# --------------------------------------------------
# Configurar FFmpeg para Whisper
# --------------------------------------------------

ffmpeg_bin = os.path.dirname(FFMPEG_PATH)

os.environ["PATH"] = (
    ffmpeg_bin
    + os.pathsep
    + os.environ.get("PATH", "")
)


# --------------------------------------------------
# Comprobaciones
# --------------------------------------------------

print("=== TRANSCRIPCIÓN DE LA EXPOSICIÓN ===")

if not os.path.exists(AUDIO):
    print(f"❌ No se encontró el archivo: {AUDIO}")
    raise SystemExit(1)

print(f"Audio: {AUDIO}")
print(f"FFmpeg: {FFMPEG_PATH}")


# --------------------------------------------------
# Cargar modelo
# --------------------------------------------------

print("Cargando modelo Whisper base...")

modelo = whisper.load_model(
    "base",
    device="cpu"
)

print("✅ Modelo cargado.")


# --------------------------------------------------
# Transcripción
# --------------------------------------------------

print("Transcribiendo...")

resultado = modelo.transcribe(
    AUDIO,
    language="es",
    fp16=False,
    temperature=0,
    condition_on_previous_text=False,
    beam_size=5
)


# --------------------------------------------------
# Guardar segmentos
# --------------------------------------------------

texto_completo = []

with open(
    SALIDA,
    "w",
    encoding="utf-8"
) as archivo:

    for segmento in resultado["segments"]:

        inicio = segmento["start"]
        final = segmento["end"]
        texto = segmento["text"].strip()

        texto_completo.append(texto)

        minutos_inicio = int(inicio // 60)
        segundos_inicio = int(inicio % 60)

        minutos_final = int(final // 60)
        segundos_final = int(final % 60)

        linea = (
            f"[{minutos_inicio:02d}:{segundos_inicio:02d} - "
            f"{minutos_final:02d}:{segundos_final:02d}] "
            f"{texto}"
        )

        print(linea)

        archivo.write(linea + "\n")


print("\n✅ TRANSCRIPCIÓN TERMINADA.")
print(f"Archivo guardado en: {SALIDA}")