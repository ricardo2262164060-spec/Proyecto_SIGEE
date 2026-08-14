import os

os.environ["CT2_USE_MKL"] = "0"
os.environ["CT2_FORCE_CPU_ISA"] = "GENERIC"
os.environ["CT2_VERBOSE"] = "3"

print("Importando CTranslate2...", flush=True)

import ctranslate2

print("✅ CTranslate2 importado", flush=True)

print("Creando modelo Whisper...", flush=True)

modelo = ctranslate2.models.Whisper(
    "tiny",
    device="cpu",
    compute_type="int8"
)

print("✅ MODELO CARGADO", flush=True)