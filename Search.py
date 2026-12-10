import os
os.environ["HF_HUB_OFFLINE"] = "1"
import joblib
import torch
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import ollama
import re



base = joblib.load("base_vectorielle.joblib")
model = SentenceTransformer("BAAI/bge-m3")

liste_de_chunks_decoupes = [re.findall(r"\w+", c.lower()) for c in base['textes']]
bm25 = BM25Okapi(liste_de_chunks_decoupes)
par_page = {}
for i, meta in enumerate(base['metadatas']):
    cle = (meta['source'], meta['page'])
    par_page.setdefault(cle, []).append(i)

def rechercher(question, embeddings, model, k=10):
    encod_qst = model.encode(question, normalize_embeddings=True)
    similarities = util.cos_sim(encod_qst, embeddings)[0]
    top_scores, top_indices = torch.topk(similarities, k=k)
    return top_indices.tolist()

def recherche_mot(question):
    question_decoupee = re.findall(r"\w+", question.lower())
    scores_bm25 = bm25.get_scores(question_decoupee)
    top_scores_bm25, top_indices_bm25 = torch.topk(torch.tensor(scores_bm25), k=10)
    return top_indices_bm25.tolist()

def fusion(liste_sens, liste_mots, k=3):
    points = {}
    for liste in [liste_sens, liste_mots]:
        for rang, i in enumerate(liste):
            points[i] = points.get(i, 0) + 1 / (60 + rang)
    classement = sorted(points, key=points.get, reverse=True)
    return classement[:k]

while True:
    question = input("Ta question : ")
    if (question == "q"):
        break
    if not question.strip():
        continue
    indices = fusion(rechercher(question, base['embeddings'], model), recherche_mot(question))
    indices_elargis = []
    for i in indices : 
        meta = base['metadatas'][i]
        cle = (meta['source'], meta['page'])
        voisins = par_page[cle]  
        for j in voisins:
            if j not in indices_elargis:    
                indices_elargis.append(j) 
    print(indices_elargis)
    extraits = ""
    for i in indices_elargis:
        extraits += f"[{base['metadatas'][i]['source']}, p. {base['metadatas'][i]['page']}] {base['textes'][i]}\n\n"
    prompt = f"""
Réponds a la question uniquement à partir des extraits, cite tes sources venant des extraits de la revue du maghreb. Si la réponse n'est pas dans les extraits, 
dis-le clairement. formats des extraits de la sources et numero de pages : (1916, p. 20).
ne fais aucune déduction et ne cite que les sources présentes dans les extraits.
Extraits : {extraits}
Question : {question}"""

    reponse = ollama.chat(
        model="qwen3:8b",
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0, "num_ctx": 8192})
    print(reponse["message"]["content"])


#%%
par_page = {}
for i, meta in enumerate(base['metadatas']):
    cle = (meta['source'], meta['page'])
    par_page.setdefault(cle, []).append(i)
indices_elargis = []
for i in indices : 
    meta = base['metadatas'][i]
    cle = (meta['source'], meta['page'])
    voisins = par_page[cle]  
    for j in voisins:
        if j not in indices_elargis:    
            indices_elargis.append(i) 
print(indices_elargis)
            
            