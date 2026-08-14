from faster_whisper import WhisperModel


MODELO = "small"

_modelo = None


def obtener_modelo():
    global _modelo

    if _modelo is None:
        print("Cargando modelo Whisper...")
        
        _modelo = WhisperModel(
            MODELO,
            device="cpu",
            compute_type="int8"
        )

        print("Modelo cargado correctamente.")

    return _modelo


def transcribir_audio(ruta_audio):

    modelo = obtener_modelo()

    print("Ejecutando Whisper...")

    segmentos, informacion = modelo.transcribe(
        ruta_audio,
        language="es",
        vad_filter=False
    )

    print("Whisper respondió.")
    print("Idioma:", informacion.language)
    print(
        "Probabilidad:",
        informacion.language_probability
    )

    texto = []

    for segmento in segmentos:

        print(
            f"[{segmento.start:.2f}s - "
            f"{segmento.end:.2f}s] "
            f"{segmento.text}"
        )

        texto.append(
            segmento.text.strip()
        )

    transcripcion = " ".join(texto)

    print("Cantidad de segmentos:", len(texto))

    return transcripcion, informacion