from sentence_transformers import SentenceTransformer
import chromadb

from src.configModels import MODELO_EMBEDDINGS, CHROMA_DIR, COLECCION, K

#modelo de embeddings
modelo_emb = SentenceTransformer(MODELO_EMBEDDINGS)

#físicamente en Chroma
cliente = chromadb.PersistentClient(path=str(CHROMA_DIR))


#no la eliminamos porque necesitamos conservar los documentos.
if COLECCION in [c.name for c in cliente.list_collections()]:
    coleccion = cliente.get_collection(COLECCION)
else:
    coleccion = cliente.create_collection(name=COLECCION,metadata={"hnsw:space": "cosine"})


# metadatos para chroma
def metadatos_chroma(c):
    m = {"source": c.metadata["source"],"doc_key": c.metadata["doc_key"]}
    if "page" in c.metadata:
        m["page"] = c.metadata["page"]
    return m


#fragmentos en chroma ya una vez llamado a chunkenizar.py (lo que nos devuelve)
def guardar_fragmentos(chunks):
    if not chunks:
        return 0

    # Preparamos los textos
    textos = [c.page_content for c in chunks]

    # vectores
    vectores = modelo_emb.encode(textos,normalize_embeddings=True,batch_size=16,show_progress_bar=True)
    LOTE = 1000
    for i in range(0, len(chunks), LOTE):
        coleccion.upsert(
            ids=[c.metadata["chunk_id"] for c in chunks[i:i + LOTE]],
            embeddings=vectores[i:i + LOTE].tolist(),
            documents=textos[i:i + LOTE],
            metadatas=[
                metadatos_chroma(c)for c in chunks[i:i + LOTE]],
        )
    return len(chunks)


# Recuperamos los fragmentos más relevantes
# Basado en la sección 3 del profesor.
def buscar_fragmentos(consulta):

    # Convertimos la consulta en un vector
    embedding_consulta = modelo_emb.encode(
        [consulta],
        normalize_embeddings=True
    ).tolist()

    # Buscamos los K fragmentos más similares
    resultados = coleccion.query(
        query_embeddings=embedding_consulta,
        n_results=min(K, coleccion.count())
    )

    return resultados
