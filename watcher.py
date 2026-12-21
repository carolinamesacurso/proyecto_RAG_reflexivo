import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import chunkenizar


# --------------------------------------------------
# 1. Rutas
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"


# --------------------------------------------------
# 2. Base vectorial
# --------------------------------------------------

modelo_emb = SentenceTransformer("BAAI/bge-m3")

cliente = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_rag_reflexivo")
)

coleccion = cliente.get_or_create_collection(
    name="apuntes_workflow",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 3. Frecuencia de vigilancia
# --------------------------------------------------

INTERVALO = 5


def metadatos_chroma(c):
    m = {"source": c.metadata["source"], "doc_key": c.metadata["doc_key"]}
    if "page" in c.metadata:
        m["page"] = c.metadata["page"]
    return m


def procesar_documentos():
    # Reutilizamos la función chunkenizar del profesor.
    chunks = chunkenizar(DOCS_DIR, chunk_size=900, chunk_overlap=150)

    if not chunks:
        print("No hay documentos para procesar.")
        return

    # Obtenemos los identificadores que ya están guardados en Chroma.
    existentes = set(coleccion.get(include=[])["ids"])

    nuevos = []

    for c in chunks:
        # Creamos un identificador estable para cada fragmento.
        import hashlib
        identificador = hashlib.sha256(
            f"{c.metadata['doc_key']}|{c.metadata.get('page', '')}|{c.metadata.get('start_index', 0)}|{c.page_content}".encode("utf-8")
        ).hexdigest()

        if identificador not in existentes:
            nuevos.append((identificador, c))

    if not nuevos:
        print("No hay fragmentos nuevos para guardar.")
        return

    textos = [c.page_content for _, c in nuevos]

    # Reutilizamos el modelo de embeddings del profesor.
    vectores = modelo_emb.encode(
        textos,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=True
    )

    # Reutilizamos coleccion.add() de la celda del profesor.
    LOTE = 1000

    for i in range(0, len(nuevos), LOTE):
        lote = nuevos[i:i + LOTE]

        coleccion.add(
            ids=[identificador for identificador, _ in lote],
            embeddings=vectores[i:i + LOTE].tolist(),
            documents=[c.page_content for _, c in lote],
            metadatas=[metadatos_chroma(c) for _, c in lote],
        )

    print("Chunks guardados:", coleccion.count())
    print(f"Fragmentos nuevos añadidos: {len(nuevos)}")


if __name__ == "__main__":
    print(f"Vigilando documentos en: {DOCS_DIR}")

    # Procesamos inicialmente los documentos que ya existen.
    procesar_documentos()

    # Comprobamos periódicamente si hay documentos nuevos.
    while True:
        time.sleep(INTERVALO)
        procesar_documentos()