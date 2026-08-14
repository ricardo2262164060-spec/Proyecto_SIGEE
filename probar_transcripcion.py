import os
import traceback

# Configuración de CTranslate2 ANTES de importar faster-whisper
os.environ["CT2_USE_MKL"] = "0"
os.environ["CT2_FORCE_CPU_ISA"] = "AVX2"
os.environ["CT2_VERBOSE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

from faster_whisper import WhisperModel


AUDIO = "resultados/exposicion.wav"

print("INICIANDO PRUEBA", flush=True)
print(f"Audio: {AUDIO}", flush=True)

try:
    print("\nCargando modelo Whisper tiny...", flush=True)

    model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8"
    )

    print("✅ MODELO CARGADO", flush=True)

    segments, info = model.transcribe(
        AUDIO,
        language="es",
        vad_filter=True
    )

    print("\n--- TRANSCRIPCIÓN ---\n", flush=True)

    texto = []

    for segment in segments:
        parte = segment.text.strip()
        texto.append(parte)

        print(
            f"[{segment.start:.2f}s - {segment.end:.2f}s] {parte}",
            flush=True
        )

    resultado = " ".join(texto)

    with open(
        "resultados/transcripcion.txt",
        "w",
        encoding="utf-8"
    ) as archivo:
        archivo.write(resultado)

    print("\n✅ TRANSCRIPCIÓN TERMINADA", flush=True)
    print(f"Idioma: {info.language}", flush=True)
    print(
        f"Probabilidad: {info.language_probability:.2f}",
        flush=True
    )

except Exception as error:
    print("\n❌ ERROR:", flush=True)
    print(type(error).__name__, flush=True)
    print(str(error), flush=True)
    traceback.print_exc()