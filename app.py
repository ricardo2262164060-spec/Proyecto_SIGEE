import os
import json
import shutil
import subprocess
import uuid

import streamlit as st
import whisper

from config.ffmpeg_config import FFMPEG_PATH, FFPROBE_PATH


# ==========================================================
# CONFIGURACIÓN
# ==========================================================

st.set_page_config(
    page_title="Analizador de Exposiciones",
    page_icon="🎤",
    layout="centered"
)

UPLOADS_DIR = "uploads"
RESULTADOS_DIR = "resultados"

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(RESULTADOS_DIR, exist_ok=True)


# ==========================================================
# CARPETA PRIVADA DE LA SESIÓN
# ==========================================================

if "session_id" not in st.session_state:

    st.session_state.session_id = uuid.uuid4().hex


SESSION_ID = st.session_state.session_id

SESSION_UPLOAD_DIR = os.path.join(
    UPLOADS_DIR,
    SESSION_ID
)

SESSION_RESULTADOS_DIR = os.path.join(
    RESULTADOS_DIR,
    SESSION_ID
)

os.makedirs(
    SESSION_UPLOAD_DIR,
    exist_ok=True
)

os.makedirs(
    SESSION_RESULTADOS_DIR,
    exist_ok=True
)


# ==========================================================
# CONFIGURAR FFMPEG PARA WHISPER
# ==========================================================

ffmpeg_bin = os.path.dirname(FFMPEG_PATH)

os.environ["PATH"] = (
    ffmpeg_bin
    + os.pathsep
    + os.environ.get("PATH", "")
)


# ==========================================================
# CARGAR MODELO WHISPER
# ==========================================================

@st.cache_resource
def cargar_modelo_whisper():
    """
    Carga Whisper una sola vez y lo mantiene en memoria.
    """

    return whisper.load_model(
        "base",
        device="cpu"
    )


# ==========================================================
# INFORMACIÓN DEL VIDEO
# ==========================================================

def obtener_informacion_video(ruta_video):
    """
    Obtiene información técnica mediante FFprobe.
    """

    comando = [
        FFPROBE_PATH,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        ruta_video
    ]

    resultado = subprocess.run(
        comando,
        capture_output=True,
        text=True
    )

    if resultado.returncode != 0:

        raise RuntimeError(
            resultado.stderr
        )

    return json.loads(
        resultado.stdout
    )


def obtener_datos_video(informacion):
    """
    Extrae los datos importantes del video.
    """

    formato = informacion.get(
        "format",
        {}
    )

    streams = informacion.get(
        "streams",
        []
    )

    video_stream = None
    audio_stream = None

    for stream in streams:

        if (
            stream.get("codec_type") == "video"
            and video_stream is None
        ):

            video_stream = stream

        if (
            stream.get("codec_type") == "audio"
            and audio_stream is None
        ):

            audio_stream = stream

    datos = {
        "formato": formato.get(
            "format_name",
            "Desconocido"
        ),

        "duracion": float(
            formato.get(
                "duration",
                0
            )
        ),

        "tamaño": int(
            formato.get(
                "size",
                0
            )
        ),

        "audio": audio_stream is not None
    }

    if video_stream:

        datos["ancho"] = video_stream.get(
            "width",
            0
        )

        datos["alto"] = video_stream.get(
            "height",
            0
        )

        fps = video_stream.get(
            "r_frame_rate",
            "0/1"
        )

        try:

            numerador, denominador = fps.split("/")

            datos["fps"] = round(
                int(numerador)
                / int(denominador),
                2
            )

        except (
            ValueError,
            ZeroDivisionError
        ):

            datos["fps"] = 0

    else:

        datos["ancho"] = 0
        datos["alto"] = 0
        datos["fps"] = 0

    return datos


# ==========================================================
# EXTRAER AUDIO
# ==========================================================

def extraer_audio(
    ruta_video,
    ruta_audio
):
    """
    Extrae el audio sin modificar el video original.
    """

    comando = [
        FFMPEG_PATH,

        "-i",
        ruta_video,

        "-vn",

        "-acodec",
        "pcm_s16le",

        "-ar",
        "16000",

        "-ac",
        "1",

        "-y",

        ruta_audio
    ]

    resultado = subprocess.run(
        comando,
        capture_output=True,
        text=True
    )

    if resultado.returncode != 0:

        raise RuntimeError(
            resultado.stderr
        )

    return ruta_audio


# ==========================================================
# TRANSCRIPCIÓN
# ==========================================================

def transcribir_audio(
    ruta_audio
):
    """
    Transcribe el audio utilizando Whisper base.
    """

    modelo = cargar_modelo_whisper()

    resultado = modelo.transcribe(
        ruta_audio,
        language="es",
        fp16=False,
        temperature=0,
        condition_on_previous_text=False,
        beam_size=5,
        word_timestamps=True
    )

    return resultado


# ==========================================================
# ANÁLISIS DEL HABLA
# ==========================================================

def analizar_habla(
    resultado
):
    """
    Analiza:
    - cantidad de palabras
    - palabras por minuto
    - pausas
    - muletillas
    """

    palabras = []

    for segmento in resultado.get(
        "segments",
        []
    ):

        for palabra in segmento.get(
            "words",
            []
        ):

            texto = palabra.get(
                "word",
                ""
            ).strip()

            if not texto:
                continue

            inicio = palabra.get(
                "start"
            )

            fin = palabra.get(
                "end"
            )

            if (
                inicio is None
                or fin is None
            ):

                continue

            palabras.append(
                {
                    "texto": texto,
                    "inicio": float(inicio),
                    "fin": float(fin)
                }
            )

    # ------------------------------------------------------
    # SIN PALABRAS
    # ------------------------------------------------------

    if not palabras:

        return {
            "cantidad_palabras": 0,
            "duracion_habla": 0,
            "ppm": 0,
            "pausas": [],
            "cantidad_pausas": 0,
            "pausa_promedio": 0,
            "pausa_maxima": 0,
            "muletillas": {}
        }

    # ------------------------------------------------------
    # VELOCIDAD
    # ------------------------------------------------------

    inicio_habla = palabras[0]["inicio"]

    final_habla = palabras[-1]["fin"]

    duracion_habla = max(
        final_habla - inicio_habla,
        1
    )

    cantidad_palabras = len(
        palabras
    )

    ppm = (
        cantidad_palabras
        / duracion_habla
        * 60
    )

    # ------------------------------------------------------
    # PAUSAS
    # ------------------------------------------------------

    pausas = []

    for anterior, actual in zip(
        palabras,
        palabras[1:]
    ):

        pausa = (
            actual["inicio"]
            - anterior["fin"]
        )

        if pausa >= 1.0:

            pausas.append(
                {
                    "inicio": anterior["fin"],
                    "fin": actual["inicio"],
                    "duracion": pausa
                }
            )

    if pausas:

        pausa_promedio = (
            sum(
                p["duracion"]
                for p in pausas
            )
            / len(pausas)
        )

        pausa_maxima = max(
            p["duracion"]
            for p in pausas
        )

    else:

        pausa_promedio = 0
        pausa_maxima = 0

    # ------------------------------------------------------
    # MULETILLAS
    # ------------------------------------------------------

    texto_palabras = [
        p["texto"]
        .lower()
        .strip(
            ".,!?¿¡:;"
        )
        for p in palabras
    ]

    lista_muletillas = [
        "eh",
        "este",
        "em",
        "mmm",
        "um",
        "bueno",
        "pues",
        "vale"
    ]

    conteo_muletillas = {}

    for muletilla in lista_muletillas:

        cantidad = sum(
            1
            for palabra in texto_palabras
            if palabra == muletilla
        )

        if cantidad > 0:

            conteo_muletillas[
                muletilla
            ] = cantidad

    return {
        "cantidad_palabras": cantidad_palabras,
        "duracion_habla": duracion_habla,
        "ppm": ppm,
        "pausas": pausas,
        "cantidad_pausas": len(pausas),
        "pausa_promedio": pausa_promedio,
        "pausa_maxima": pausa_maxima,
        "muletillas": conteo_muletillas
    }


# ==========================================================
# EVALUACIÓN DEL HABLA
# ==========================================================

def evaluar_habla(
    analisis
):
    """
    Convierte las métricas en una evaluación sencilla.
    """

    ppm = analisis[
        "ppm"
    ]

    pausas = analisis[
        "cantidad_pausas"
    ]

    pausa_maxima = analisis[
        "pausa_maxima"
    ]

    muletillas = sum(
        analisis[
            "muletillas"
        ].values()
    )

    # ------------------------------------------------------
    # VELOCIDAD
    # ------------------------------------------------------

    if 110 <= ppm <= 160:

        evaluacion_velocidad = (
            "✅ Adecuada"
        )

        recomendacion_velocidad = (
            "Mantienes una velocidad "
            "apropiada para una exposición."
        )

    elif ppm < 110:

        evaluacion_velocidad = (
            "⚠️ Lenta"
        )

        recomendacion_velocidad = (
            "Podrías aumentar ligeramente "
            "la velocidad para mantener "
            "un ritmo más dinámico."
        )

    else:

        evaluacion_velocidad = (
            "⚠️ Rápida"
        )

        recomendacion_velocidad = (
            "Intenta reducir ligeramente "
            "la velocidad y utilizar pausas "
            "para separar las ideas."
        )

    # ------------------------------------------------------
    # PAUSAS
    # ------------------------------------------------------

    if (
        pausas <= 5
        and pausa_maxima < 3
    ):

        evaluacion_pausas = (
            "✅ Buen control"
        )

        recomendacion_pausas = (
            "Las pausas parecen estar "
            "relativamente controladas."
        )

    elif pausas <= 10:

        evaluacion_pausas = (
            "⚠️ Moderadas"
        )

        recomendacion_pausas = (
            "Revisa algunas pausas largas "
            "para comprobar si pueden "
            "utilizarse de forma más intencional."
        )

    else:

        evaluacion_pausas = (
            "⚠️ Muchas pausas"
        )

        recomendacion_pausas = (
            "Practica transiciones más "
            "fluidas entre ideas."
        )

    # ------------------------------------------------------
    # MULETILLAS
    # ------------------------------------------------------

    if muletillas <= 5:

        evaluacion_muletillas = (
            "✅ Pocas"
        )

        recomendacion_muletillas = (
            "Utilizas pocas muletillas."
        )

    elif muletillas <= 15:

        evaluacion_muletillas = (
            "⚠️ Moderadas"
        )

        recomendacion_muletillas = (
            "Intenta sustituir algunas "
            "muletillas por pausas breves."
        )

    else:

        evaluacion_muletillas = (
            "❌ Muchas"
        )

        recomendacion_muletillas = (
            "Conviene trabajar específicamente "
            "en reducir las muletillas."
        )

    return {
        "velocidad": evaluacion_velocidad,
        "recomendacion_velocidad": (
            recomendacion_velocidad
        ),
        "pausas": evaluacion_pausas,
        "recomendacion_pausas": (
            recomendacion_pausas
        ),
        "muletillas": (
            evaluacion_muletillas
        ),
        "recomendacion_muletillas": (
            recomendacion_muletillas
        )
    }


# ==========================================================
# RÚBRICA ESTÁNDAR
# ==========================================================

RUBRICA_ESTANDAR = [
    {
        "criterio": "Dominio del tema",
        "peso": 20
    },
    {
        "criterio": "Organización",
        "peso": 15
    },
    {
        "criterio": "Claridad",
        "peso": 15
    },
    {
        "criterio": "Desarrollo de ideas",
        "peso": 15
    },
    {
        "criterio": "Uso de ejemplos",
        "peso": 10
    },
    {
        "criterio": "Conclusión",
        "peso": 10
    },
    {
        "criterio": "Fluidez oral",
        "peso": 10
    },
    {
        "criterio": "Uso de muletillas",
        "peso": 5
    }
]


# ==========================================================
# VALIDAR RÚBRICA
# ==========================================================

def validar_rubrica(
    rubrica
):
    """
    Comprueba que:
    - exista al menos un criterio
    - todos tengan nombre
    - todos tengan peso > 0
    - los pesos sumen 100
    """

    if not rubrica:

        return (
            False,
            "La rúbrica está vacía."
        )

    pesos = []

    for elemento in rubrica:

        criterio = elemento.get(
            "criterio",
            ""
        ).strip()

        peso = elemento.get(
            "peso",
            0
        )

        if not criterio:

            return (
                False,
                "Existe un criterio sin nombre."
            )

        if peso <= 0:

            return (
                False,
                (
                    f"El criterio '{criterio}' "
                    "debe tener un peso mayor que 0."
                )
            )

        pesos.append(peso)

    total = sum(pesos)

    if total != 100:

        return (
            False,
            (
                "Los pesos deben sumar 100%. "
                f"Actualmente suman {total}%."
            )
        )

    return (
        True,
        "Rúbrica válida."
    )


# ==========================================================
# OBTENER RÚBRICA ACTUAL
# ==========================================================

def obtener_rubrica_actual():

    if (
        "tipo_rubrica"
        not in st.session_state
    ):

        st.session_state.tipo_rubrica = (
            "Estándar"
        )

    if (
        st.session_state.tipo_rubrica
        == "Estándar"
    ):

        return RUBRICA_ESTANDAR

    return st.session_state.get(
        "rubrica_personalizada",
        []
    )


# ==========================================================
# PREPARAR PAQUETE DE EVALUACIÓN
# ==========================================================

def preparar_paquete_evaluacion(
    rubrica,
    texto,
    analisis_habla,
    evaluacion_habla
):
    """
    Reúne toda la información que posteriormente
    podremos enviar al sistema de IA.
    """

    paquete = {

        "rubrica": rubrica,

        "transcripcion": texto,

        "analisis_habla": {

            "cantidad_palabras": (
                analisis_habla[
                    "cantidad_palabras"
                ]
            ),

            "palabras_por_minuto": round(
                analisis_habla[
                    "ppm"
                ],
                2
            ),

            "cantidad_pausas": (
                analisis_habla[
                    "cantidad_pausas"
                ]
            ),

            "pausa_promedio": round(
                analisis_habla[
                    "pausa_promedio"
                ],
                2
            ),

            "pausa_maxima": round(
                analisis_habla[
                    "pausa_maxima"
                ],
                2
            ),

            "muletillas": (
                analisis_habla[
                    "muletillas"
                ]
            )
        },

        "evaluacion_habla": {

            "velocidad": (
                evaluacion_habla[
                    "velocidad"
                ]
            ),

            "pausas": (
                evaluacion_habla[
                    "pausas"
                ]
            ),

            "muletillas": (
                evaluacion_habla[
                    "muletillas"
                ]
            ),

            "recomendacion_velocidad": (
                evaluacion_habla[
                    "recomendacion_velocidad"
                ]
            ),

            "recomendacion_pausas": (
                evaluacion_habla[
                    "recomendacion_pausas"
                ]
            ),

            "recomendacion_muletillas": (
                evaluacion_habla[
                    "recomendacion_muletillas"
                ]
            )
        }
    }

    return paquete


# ==========================================================
# CONFIGURACIÓN DE RÚBRICA - SIDEBAR
# ==========================================================

st.sidebar.title(
    "📋 Rúbrica"
)

tipo_rubrica = st.sidebar.radio(
    "Tipo de rúbrica:",
    [
        "Estándar",
        "Personalizada"
    ],
    key="tipo_rubrica"
)


# ==========================================================
# RÚBRICA PERSONALIZADA
# ==========================================================

if tipo_rubrica == "Personalizada":

    st.sidebar.subheader(
        "⚙️ Rúbrica personalizada"
    )

    if (
        "rubrica_personalizada"
        not in st.session_state
    ):

        st.session_state.rubrica_personalizada = [

            {
                "criterio": "Dominio del tema",
                "peso": 25
            },

            {
                "criterio": "Claridad",
                "peso": 25
            },

            {
                "criterio": "Organización",
                "peso": 25
            },

            {
                "criterio": "Conclusión",
                "peso": 25
            }
        ]

    rubrica_temporal = []

    for (
        indice,
        elemento
    ) in enumerate(
        st.session_state.rubrica_personalizada
    ):

        st.sidebar.markdown(
            f"### Criterio {indice + 1}"
        )

        criterio = st.sidebar.text_input(
            "Nombre",
            value=elemento[
                "criterio"
            ],
            key=f"criterio_{indice}"
        )

        peso = st.sidebar.number_input(
            "Peso (%)",
            min_value=1,
            max_value=100,
            value=int(
                elemento["peso"]
            ),
            key=f"peso_{indice}"
        )

        rubrica_temporal.append(
            {
                "criterio": criterio,
                "peso": peso
            }
        )

        if st.sidebar.button(
            (
                f"🗑️ Eliminar criterio "
                f"{indice + 1}"
            ),
            key=f"eliminar_{indice}"
        ):

            if len(
                st.session_state.rubrica_personalizada
            ) > 1:

                st.session_state.rubrica_personalizada.pop(
                    indice
                )

                st.rerun()

            else:

                st.sidebar.warning(
                    "Debe existir al menos "
                    "un criterio."
                )

    st.session_state.rubrica_personalizada = (
        rubrica_temporal
    )

    if st.sidebar.button(
        "➕ Agregar criterio",
        use_container_width=True
    ):

        st.session_state.rubrica_personalizada.append(
            {
                "criterio": "Nuevo criterio",
                "peso": 1
            }
        )

        st.rerun()

    if st.sidebar.button(
        "🔄 Restaurar rúbrica",
        use_container_width=True
    ):

        st.session_state.rubrica_personalizada = [

            {
                "criterio": "Dominio del tema",
                "peso": 25
            },

            {
                "criterio": "Claridad",
                "peso": 25
            },

            {
                "criterio": "Organización",
                "peso": 25
            },

            {
                "criterio": "Conclusión",
                "peso": 25
            }
        ]

        st.rerun()


# ==========================================================
# OBTENER Y VALIDAR RÚBRICA
# ==========================================================

rubrica_actual = obtener_rubrica_actual()

valida, mensaje_rubrica = validar_rubrica(
    rubrica_actual
)

st.sidebar.divider()

st.sidebar.write(
    "**Estado de la rúbrica:**"
)

if valida:

    st.sidebar.success(
        "✅ Rúbrica válida"
    )

else:

    st.sidebar.error(
        f"❌ {mensaje_rubrica}"
    )


# ==========================================================
# INTERFAZ PRINCIPAL
# ==========================================================

st.title(
    "🎤 Analizador de Exposiciones"
)

st.write(
    "Sube una exposición grabada con tu celular "
    "para comenzar el análisis."
)

st.divider()


# ==========================================================
# MOSTRAR RÚBRICA
# ==========================================================

st.subheader(
    "📋 Rúbrica de evaluación"
)

for elemento in rubrica_actual:

    col1, col2 = st.columns(
        [4, 1]
    )

    with col1:

        st.write(
            f"**{elemento['criterio']}**"
        )

    with col2:

        st.write(
            f"{elemento['peso']}%"
        )

if valida:

    st.success(
        "Los pesos de la rúbrica suman 100%."
    )

else:

    st.warning(
        "Corrige los pesos antes de realizar "
        "una evaluación."
    )

st.divider()


# ==========================================================
# SUBIR VIDEO
# ==========================================================

video = st.file_uploader(
    "📤 Selecciona tu video",
    type=[
        "mp4",
        "mov",
        "avi",
        "mkv"
    ]
)


# ==========================================================
# PROCESAMIENTO DEL VIDEO
# ==========================================================

if video is not None:

    # ------------------------------------------------------
    # RUTAS
    # ------------------------------------------------------

    nombre_video = video.name

    ruta_video = os.path.join(
        SESSION_UPLOAD_DIR,
        nombre_video
    )

    nombre_base = os.path.splitext(
        nombre_video
    )[0]

    ruta_audio = os.path.join(
        SESSION_RESULTADOS_DIR,
        nombre_base + ".wav"
    )

    ruta_transcripcion = os.path.join(
        SESSION_RESULTADOS_DIR,
        nombre_base + "_transcripcion.txt"
    )

    # ------------------------------------------------------
    # GUARDAR VIDEO ORIGINAL
    # ------------------------------------------------------

    with open(
        ruta_video,
        "wb"
    ) as archivo:

        archivo.write(
            video.getbuffer()
        )

    # ------------------------------------------------------
    # MOSTRAR VIDEO
    # ------------------------------------------------------

    st.success(
        "✅ Video cargado correctamente."
    )

    st.video(video)

    st.divider()

    # ------------------------------------------------------
    # INFORMACIÓN DEL VIDEO
    # ------------------------------------------------------

    try:

        informacion = obtener_informacion_video(
            ruta_video
        )

        datos = obtener_datos_video(
            informacion
        )

        st.subheader(
            "🎥 Información del video"
        )

        minutos = int(
            datos[
                "duracion"
            ] // 60
        )

        segundos = int(
            datos[
                "duracion"
            ] % 60
        )

        tamaño_mb = (
            datos["tamaño"]
            / (1024 * 1024)
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                "**Nombre:**"
            )

            st.write(
                nombre_video
            )

            st.write(
                "**Formato:**"
            )

            st.write(
                datos["formato"]
            )

            st.write(
                "**Tamaño:**"
            )

            st.write(
                f"{tamaño_mb:.2f} MB"
            )

        with col2:

            st.write(
                "**Duración:**"
            )

            st.write(
                f"{minutos:02d}:{segundos:02d}"
            )

            st.write(
                "**Resolución:**"
            )

            st.write(
                f"{datos['ancho']} × "
                f"{datos['alto']}"
            )

            st.write(
                "**FPS:**"
            )

            st.write(
                datos["fps"]
            )

        if datos["audio"]:

            st.success(
                "🎙️ Audio detectado"
            )

        else:

            st.error(
                "❌ El video no contiene audio."
            )

            st.stop()

    except Exception as error:

        st.error(
            "❌ No se pudo analizar el video."
        )

        st.code(
            str(error)
        )

        st.stop()

    # ======================================================
    # AUDIO
    # ======================================================

    st.divider()

    st.subheader(
        "🎙️ Audio"
    )

    if os.path.exists(
        ruta_audio
    ):

        st.success(
            "✅ El audio ya fue extraído."
        )

        st.audio(
            ruta_audio
        )

    else:

        if st.button(
            "🎙️ Extraer audio",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Extrayendo audio..."
                ):

                    extraer_audio(
                        ruta_video,
                        ruta_audio
                    )

                st.success(
                    "✅ Audio extraído correctamente."
                )

                st.audio(
                    ruta_audio
                )

                st.rerun()

            except Exception as error:

                st.error(
                    "❌ No se pudo extraer el audio."
                )

                st.code(
                    str(error)
                )

    # ======================================================
    # TRANSCRIPCIÓN
    # ======================================================

    if os.path.exists(
        ruta_audio
    ):

        st.divider()

        st.subheader(
            "📝 Transcripción"
        )

        if st.button(
            "📝 Transcribir exposición",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Cargando Whisper y transcribiendo..."
                ):

                    resultado = transcribir_audio(
                        ruta_audio
                    )

                # --------------------------------------------------
                # ANALIZAR HABLA
                # --------------------------------------------------

                analisis_habla = analizar_habla(
                    resultado
                )

                evaluacion_habla = evaluar_habla(
                    analisis_habla
                )

                # --------------------------------------------------
                # TEXTO COMPLETO
                # --------------------------------------------------

                texto_completo = (
                    resultado["text"]
                    .strip()
                )

                # --------------------------------------------------
                # PREPARAR PAQUETE
                # --------------------------------------------------

                paquete_evaluacion = (
                    preparar_paquete_evaluacion(
                        rubrica_actual,
                        texto_completo,
                        analisis_habla,
                        evaluacion_habla
                    )
                )

                # --------------------------------------------------
                # GUARDAR TRANSCRIPCIÓN
                # --------------------------------------------------

                with open(
                    ruta_transcripcion,
                    "w",
                    encoding="utf-8"
                ) as archivo:

                    for segmento in resultado[
                        "segments"
                    ]:

                        inicio = segmento[
                            "start"
                        ]

                        final = segmento[
                            "end"
                        ]

                        texto = (
                            segmento[
                                "text"
                            ]
                            .strip()
                        )

                        archivo.write(
                            f"[{inicio:.2f}s - "
                            f"{final:.2f}s] "
                            f"{texto}\n"
                        )

                st.success(
                    "✅ Transcripción completada."
                )

                # ==================================================
                # TEXTO COMPLETO
                # ==================================================

                st.write(
                    "**Texto completo:**"
                )

                st.text_area(
                    "Transcripción",
                    texto_completo,
                    height=300
                )

                # ==================================================
                # ANÁLISIS DEL HABLA
                # ==================================================

                st.divider()

                st.subheader(
                    "🎙️ Análisis del habla"
                )

                col1, col2, col3 = st.columns(
                    3
                )

                with col1:

                    st.metric(
                        "Palabras",
                        analisis_habla[
                            "cantidad_palabras"
                        ]
                    )

                with col2:

                    st.metric(
                        "Palabras/min",
                        f"{analisis_habla['ppm']:.1f}"
                    )

                with col3:

                    st.metric(
                        "Pausas largas",
                        analisis_habla[
                            "cantidad_pausas"
                        ]
                    )

                col1, col2 = st.columns(
                    2
                )

                with col1:

                    st.write(
                        "**Pausa promedio:**"
                    )

                    st.write(
                        (
                            f"{analisis_habla['pausa_promedio']:.2f} "
                            "segundos"
                        )
                    )

                with col2:

                    st.write(
                        "**Pausa más larga:**"
                    )

                    st.write(
                        (
                            f"{analisis_habla['pausa_maxima']:.2f} "
                            "segundos"
                        )
                    )

                # ==================================================
                # MULETILLAS
                # ==================================================

                st.write(
                    "**Muletillas detectadas:**"
                )

                if analisis_habla[
                    "muletillas"
                ]:

                    for (
                        muletilla,
                        cantidad
                    ) in analisis_habla[
                        "muletillas"
                    ].items():

                        st.write(
                            f"- **{muletilla}**: "
                            f"{cantidad}"
                        )

                else:

                    st.write(
                        "No se detectaron las "
                        "muletillas configuradas."
                    )

                # ==================================================
                # EVALUACIÓN DEL HABLA
                # ==================================================

                st.divider()

                st.subheader(
                    "📋 Evaluación del habla"
                )

                st.write(
                    f"**Velocidad:** "
                    f"{evaluacion_habla['velocidad']}"
                )

                st.write(
                    evaluacion_habla[
                        "recomendacion_velocidad"
                    ]
                )

                st.write(
                    f"**Pausas:** "
                    f"{evaluacion_habla['pausas']}"
                )

                st.write(
                    evaluacion_habla[
                        "recomendacion_pausas"
                    ]
                )

                st.write(
                    f"**Muletillas:** "
                    f"{evaluacion_habla['muletillas']}"
                )

                st.write(
                    evaluacion_habla[
                        "recomendacion_muletillas"
                    ]
                )

                # ==================================================
                # SEGMENTOS
                # ==================================================

                st.divider()

                st.subheader(
                    "⏱️ Segmentos con tiempo"
                )

                for segmento in resultado[
                    "segments"
                ]:

                    inicio = segmento[
                        "start"
                    ]

                    final = segmento[
                        "end"
                    ]

                    texto = (
                        segmento[
                            "text"
                        ]
                        .strip()
                    )

                    st.markdown(
                        f"**[{inicio:.2f}s - "
                        f"{final:.2f}s]** "
                        f"{texto}"
                    )

                # ==================================================
                # PAQUETE PARA LA IA
                # ==================================================

                st.divider()

                st.subheader(
                    "🧠 Datos preparados para evaluación inteligente"
                )

                st.write(
                    "La aplicación ya reunió la "
                    "rúbrica, la transcripción y "
                    "las métricas."
                )

                with st.expander(
                    "Ver paquete de evaluación"
                ):

                    st.json(
                        paquete_evaluacion
                    )

                st.info(
                    "📄 La transcripción también "
                    "se guardó en la carpeta "
                    "`resultados`."
                )

            except Exception as error:

                st.error(
                    "❌ No se pudo realizar "
                    "la transcripción."
                )

                st.code(
                    str(error)
                )


# ==========================================================
# ELIMINAR ARCHIVOS DE ESTA SESIÓN
# ==========================================================

st.divider()

if st.button(
    "🗑️ Eliminar mis archivos",
    use_container_width=True
):

    if os.path.exists(
        SESSION_UPLOAD_DIR
    ):

        shutil.rmtree(
            SESSION_UPLOAD_DIR
        )

    if os.path.exists(
        SESSION_RESULTADOS_DIR
    ):

        shutil.rmtree(
            SESSION_RESULTADOS_DIR
        )

    st.success(
        "✅ Tus archivos fueron eliminados."
    )

    st.session_state.clear()

    st.rerun()