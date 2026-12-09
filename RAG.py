from pathlib import Path

import joblib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import sentence_transformers
import re

SOURCES = {
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages" : "1916",
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2" : '1917-1918'
}
docs = []
for dossier, source in SOURCES.items():
    for fichier in sorted(Path(dossier).glob('*.txt')):
        index = int(fichier.stem[-4:])
        texte = fichier.read_text(encoding= 'utf-8')
        texte = re.sub(r"-\s*\n\s*", "", texte)

        page = Document(
            page_content= texte,
            metadata = {'source' : source, 'page' : index + 1}
        )
        docs.append(page)
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50,
    is_separator_regex= False
)
chunks = splitter.split_documents(docs)

textes = [c.page_content for c in chunks]
metadatas =[c.metadata for c in chunks]

model = sentence_transformers.SentenceTransformer("BAAI/bge-m3")
embeddings = model.encode(textes, normalize_embeddings= True)

base = {"textes" : textes, "metadatas" : metadatas, "embeddings" : embeddings}

joblib.dump(base, "base_vectorielle.joblib")