from pathlib import Path
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import joblib
import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import sentence_transformers




with open("C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb/corpus_paddle.json", encoding="utf-8") as f:
    corpus = json.load(f)

docs = []
for p in corpus:
    if not p["texte"].strip():
        continue   # page vide (page blanche, garde...)
    source = p["source"]
    if source == "Revue du Maghreb, 1917 et 1918":
        source = "1917-1918"
    docs.append(Document(
        page_content=p["texte"],
        metadata={"source": source, "page": p["page"],
                  "titre_article": p["titre_article"], "page_imprimee": p["page_imprimee"]}
    ))
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50,
    is_separator_regex= False
)
chunks = splitter.split_documents(docs)
print(len(chunks))
textes = [c.page_content for c in chunks]
metadatas =[c.metadata for c in chunks]

model = sentence_transformers.SentenceTransformer("BAAI/bge-m3")
embeddings = model.encode(textes, normalize_embeddings= True)

base = {"textes" : textes, "metadatas" : metadatas, "embeddings" : embeddings}

joblib.dump(base, "base_vectorielle.joblib")