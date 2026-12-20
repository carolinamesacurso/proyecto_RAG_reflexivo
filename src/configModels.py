import os
from pathlib import Path

#rutas
RUTABASE = Path(__file__).resolve().parent.parent
DOCS_DIR = RUTABASE / "docs"
CHROMA_DIR = RUTABASE / "chroma_rag"
# modelos
GENERADOR = "gemini-3.5-flash-lite"
REESCRITOR = "gemini-3.5-flash-lite"
JUECES = "gemini-3.5-flash"
EMBEDDINGS = "BAAI/bge-m3"
COLECCION = "apuntes_reflexivo"
#parámetros para el rag reflivo en relación a los documentos
K = 4
MAX_BUSQUEDAS = 3
MAX_INTENTOS = 3
