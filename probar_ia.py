import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise RuntimeError(
        "No se encontró OPENAI_API_KEY en el archivo .env"
    )

cliente = OpenAI(
    api_key=api_key
)

print("Conectando con la API...")

respuesta = cliente.responses.create(
    model="gpt-5",
    input="Responde únicamente: conexión correcta."
)

print("\nRespuesta de la IA:")
print(respuesta.output_text)