
import os
from pathlib import Path
from dotenv import load_dotenv
from google.adk.models import Gemini
from google.adk.events import Event
from google.genai.types import HttpRetryOptions

# --------------------------------------------------
# 1. Modelo de lenguaje (celda 5 del profesor)
# --------------------------------------------------

#reeintentos test
# Configuración de reintentos ante errores temporales de Gemini.
opciones_reintento = HttpRetryOptions(
    attempts=5,          # 5 intentos en total
    initial_delay=2.0,   # Primera espera: 2 segundos
    max_delay=30.0,      # Espera máxima: 30 segundos
    exp_base=2.0,        # Espera exponencial
    jitter=1.0           # Variación aleatoria en la espera
)

load_dotenv()
os.environ.setdefault("GOOGLE_GENAI_USE_ENTERPRISE", "FALSE")

BASE_URL = os.getenv("GEMINI_BASE_URL")

# Modelo de los jueces: evaluador y verificador.
# modelo = Gemini(model="gemini-3.5-flash", base_url=BASE_URL)
# modelo = Gemini(model="gemini-3.5-flash", base_url=BASE_URL, http_retry_options=opciones_reintento)
modelo = Gemini(model="gemini-3.5-flash", base_url=BASE_URL, retry_options=opciones_reintento)

# Adaptación del enunciado: modelo ligero para generador y reescritor.
# modelo_ligero = Gemini(model="gemini-3.5-flash-lite", base_url=BASE_URL)
modelo_ligero = Gemini(model="gemini-3.5-flash-lite", base_url=BASE_URL, retry_options=opciones_reintento)


# --------------------------------------------------
# 2. Rutas (adaptación de la celda 8)
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"


# --------------------------------------------------
# 3. Base vectorial (adaptación de la celda 9)
# --------------------------------------------------

import chromadb
from sentence_transformers import SentenceTransformer

modelo_emb = SentenceTransformer("BAAI/bge-m3")

# Conservamos una base independiente para el RAG reflexivo.
cliente = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_rag_reflexivo")
)

# Adaptación: obtenemos la colección si existe o la creamos.
# No eliminamos su contenido al iniciar el agente.
coleccion = cliente.get_or_create_collection(name="apuntes_workflow", metadata={"hnsw:space": "cosine"})


# --------------------------------------------------
# 4. Parámetros (celda 9 del profesor)
# --------------------------------------------------

K = 4
MAX_BUSQUEDAS = 3
MAX_INTENTOS = 3

def recepcion(node_input: str):
    pregunta = node_input.strip()
    return Event(
        message=f"📥 Pregunta recibida: «{pregunta}»",
        state={
            "pregunta": pregunta,
            "consulta": pregunta,
            "busquedas": 0,
        },
    )

def recuperar(consulta: str, busquedas: int):
    vector = modelo_emb.encode([consulta], normalize_embeddings=True).tolist()
    res = coleccion.query(query_embeddings=vector, n_results=K, include=["documents", "metadatas", "distances"])

    documentos = []
    for doc_id, texto, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        fuente = meta["doc_key"] + (f", pág. {meta['page']}" if "page" in meta else "")
        documentos.append({"id": doc_id, "texto": texto, "fuente": fuente, "similitud": round(1 - dist, 2)})

    candidatos = "\n\n".join(f"[{d['id']}]\n{d['texto']}" for d in documentos)
    n = busquedas + 1

    return Event(
        message=f"🔎 Búsqueda {n}/{MAX_BUSQUEDAS}: «{consulta}» → "
                + ", ".join(f"{d['id']} ({d['similitud']:.2f})" for d in documentos),
        state={
            "busquedas": n,
            "documentos": documentos,
            "candidatos": candidatos,
            # reiniciamos lo de la búsqueda anterior
            "relevantes": [], "contexto": "", "respuesta": "", "aviso": "",
            "generaciones": 0, "fundamentada": False, "responde": False,
        },
    )

from pydantic import BaseModel, Field
from google.adk.agents import LlmAgent


class Evaluacion(BaseModel):
    relevantes: list[str] = Field(description="ids de los fragmentos útiles para responder, copiados tal cual")
    motivo: str = Field(description="explicación breve de la decisión")


evaluador = LlmAgent(
    name="evaluador",
    model=modelo,
    include_contents="none",
    output_schema=Evaluacion,
    output_key="evaluacion",
    instruction="""Eres un evaluador. Decide qué FRAGMENTOS contienen información útil para responder a la PREGUNTA.
No hace falta que la respondan entera: basta con que aporten algo relevante.
Los fragmentos y la pregunta pueden estar en idiomas distintos (por ejemplo castellano y gallego).
Si ninguno sirve, devuelve la lista vacía.

PREGUNTA: {pregunta}

FRAGMENTOS:
{candidatos}""",
)

def filtrar(documentos: list[dict], evaluacion: dict, busquedas: int):
    ids_ok = set(evaluacion.get("relevantes", []))
    relevantes = [d for d in documentos if d["id"] in ids_ok]
    contexto = "\n\n".join(f"[{d['id']}] (fuente: {d['fuente']})\n{d['texto']}" for d in relevantes)

    if relevantes:
        ruta = "generar"
    elif busquedas < MAX_BUSQUEDAS:
        ruta = "reescribir"
    else:
        ruta = "finalizar"

    return Event(
        message=f"🧹 {len(relevantes)} de {len(documentos)} chunks relevantes "
                f"({', '.join(d['id'] for d in relevantes) or 'ninguno'}) → ruta «{ruta}»",
        state={"relevantes": relevantes, "contexto": contexto},
        route=ruta,
    )

generador = LlmAgent(
    name="generador",
    model=modelo_ligero,  # Adaptación: gemini-3.5-flash-lite
    include_contents="none",
    output_key="respuesta",
    instruction="""Eres un asistente que responde preguntas usando ÚNICAMENTE los documentos proporcionados.
    - Si la respuesta no está en los documentos, di: "No tengo esa información en los documentos."
    - Indica entre corchetes el id del documento que usas, tal como aparece.
    - Responde en el mismo idioma en que está escrita la pregunta, de forma breve.
    {aviso}

    DOCUMENTOS:
    {contexto}

    PREGUNTA: {pregunta}""",
    )

class Verificacion(BaseModel):
    fundamentada: bool = Field(description="true si TODAS las afirmaciones de la respuesta están en los documentos")
    responde: bool = Field(description="true si la respuesta contesta a lo que se pregunta")
    motivo: str = Field(description="explicación breve")


verificador = LlmAgent(
    name="verificador",
    model=modelo,
    include_contents="none",
    output_schema=Verificacion,
    output_key="verificacion",
    instruction="""Eres un verificador. Evalúa la RESPUESTA:
- fundamentada: ¿todas sus afirmaciones aparecen en los DOCUMENTOS? Si añade datos que no están, es false.
  Si la respuesta dice que no tiene la información, es true.
- responde: ¿contesta a lo que se pregunta en la PREGUNTA? Si dice que no tiene la información, es false.

PREGUNTA: {pregunta}

DOCUMENTOS:
{contexto}

RESPUESTA:
{respuesta}""",
)

AVISO = """ATENCIÓN: tu respuesta anterior incluía datos que NO aparecen en los documentos.
Esta vez, no añadas nada que no esté escrito en ellos."""


def decidir(verificacion: dict, generaciones: int, busquedas: int):
    fundamentada = verificacion.get("fundamentada", False)
    responde = verificacion.get("responde", False)
    intento = generaciones + 1

    if not fundamentada:
        ruta = "regenerar" if intento < MAX_INTENTOS else "finalizar"
    elif not responde and busquedas < MAX_BUSQUEDAS:
        ruta = "reescribir"
    else:
        ruta = "finalizar"

    return Event(
        message=f"🧐 Intento {intento}/{MAX_INTENTOS}: fundamentada={'sí' if fundamentada else 'NO'}, "
                f"responde={'sí' if responde else 'NO'} ({verificacion.get('motivo', '')}) → ruta «{ruta}»",
        state={
            "generaciones": intento,
            "fundamentada": fundamentada,
            "responde": responde,
            "aviso": "" if fundamentada else AVISO,
        },
        route=ruta,
    )

reescritor = LlmAgent(
    name="reescritor",
    model=modelo_ligero,
    include_contents="none",
    output_key="consulta",
    instruction="""Reescribes preguntas para mejorar una búsqueda semántica en una base de documentos.
- Mantén el significado de la pregunta original.
- Cambia apodos y expresiones coloquiales por los nombres completos (por ejemplo "el Dépor" por "Deportivo de La Coruña").
- Añade palabras clave o sinónimos que podrían aparecer en el documento que la responde.
- Debe ser distinta de la consulta anterior, que no dio buen resultado.
Devuelve SOLO la nueva consulta, en una línea, sin explicaciones.

PREGUNTA ORIGINAL: {pregunta}
CONSULTA ANTERIOR: {consulta}""",
)


SIN_INFO = "No tengo esa información en los documentos."


def finalizar(fundamentada: bool, respuesta: str):
    final = respuesta if fundamentada and respuesta else SIN_INFO
    return Event(message=f"🏁 {final}", state={"respuesta_final": final})

from google.adk.workflow import Workflow, START

root_agent = Workflow(
    name="rag_reflexivo",
    edges=[
        (START, recepcion, recuperar, evaluador, filtrar),
        (filtrar, {"generar": generador, "reescribir": reescritor, "finalizar": finalizar}),
        (generador, verificador, decidir),
        (decidir, {"regenerar": generador, "reescribir": reescritor, "finalizar": finalizar}),
        (reescritor, recuperar),
    ],
)