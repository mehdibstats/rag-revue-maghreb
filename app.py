import streamlit as st
import joblib
import os
import json
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import ollama
import re
import pymupdf
from pathlib import Path

@st.cache_resource
def charger():
    base = joblib.load("base_vectorielle.joblib")
    model = SentenceTransformer("BAAI/bge-m3")
    liste_de_chunks_decoupes = [re.findall(r"\w+", c.lower()) for c in base['textes']]
    bm25 = BM25Okapi(liste_de_chunks_decoupes)
    par_page = {}
    pages_texte = {}
    for i, meta in enumerate(base['metadatas']):
        cle = (meta['source'], meta['page'])
        par_page.setdefault(cle, []).append(i)
    with open("C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb/corpus_paddle.json", encoding="utf-8") as f:
        corpus = json.load(f)
    for p in corpus:
        source = p["source"]
        if source == "Revue du Maghreb, 1917 et 1918":
            source = "1917-1918"
        pages_texte[(source, p["page"])] = p["texte"]
    return base, model, bm25, par_page, pages_texte 
PDF = {
    "1916": "C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb/revue_1916.pdf",
    "1917-1918": "C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb/Revue du Maghreb, 1917 et 1918.pdf",
}
SOURCES = {
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages" : "1916",
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2" : '1917-1918'
}
@st.cache_data
def image_page(source, page):
    with pymupdf.open(PDF[source]) as doc:
        pix = doc[page - 1].get_pixmap(dpi=100)
        return pix.tobytes("png")
base, model, bm25, par_page, pages_texte = charger()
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

def repondre(question):
    indices = fusion(rechercher(question, base['embeddings'], model), recherche_mot(question))
    indices_elargis = []
    for i in indices : 
        meta = base['metadatas'][i]
        cle = (meta['source'], meta['page'])
        voisins = par_page[cle]  
        for j in voisins:
            if j not in indices_elargis:    
                indices_elargis.append(j)
    extraits = ""
    page_precedente = None
    pages_utilisees = []
    for i in indices_elargis:
        meta = base['metadatas'][i]
        page = (meta['source'], meta['page'])
        if page != page_precedente:
            extraits += f"\n[{meta['source']}, p. {meta['page']}]\n"
            pages_utilisees.append(page)
        extraits += base['textes'][i] + " " 
        page_precedente = page
    prompt = f"""Tu es un assistant de recherche pour des historiens. Tu réponds à partir d'extraits de La Revue du Maghreb (1916-1918).

Règles à respecter :
1. Réponds uniquement à partir des extraits ci-dessous. N'ajoute aucune connaissance extérieure et ne fais aucune déduction.
2. Après chaque information, cite sa source au format (1916, p. 20). Ne cite que des pages présentes dans les extraits.
3. Distingue ce que dit la revue elle-même de ce qu'elle cite d'autres auteurs ou journaux. Écris par exemple : "la revue cite Le Temps, selon qui...".
4. Rapporte les chiffres exactement comme dans le texte, en précisant à qui ils sont attribués. Ne généralise pas : si plusieurs auteurs donnent des avis différents, présente chaque avis séparément.
5. Ne confonds pas deux notions proches. Si un extrait parle d'un sujet voisin de la question, signale-le au lieu de l'utiliser comme réponse.
6. Si la réponse n'est pas dans les extraits, réponds : "Je ne trouve pas cette information dans les extraits." Si elle n'y est qu'en partie, précise ce qui manque.
7. Réponds en français, de façon concise.

Extraits :
{extraits}

Question : {question}"""
    print(len(extraits), len(indices_elargis))
    reponse = ollama.chat(
        model="qwen3:8b",
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0, "num_ctx": 8192})
    return reponse["message"]["content"], pages_utilisees
def compter_mot(mot):
    motif = r"\b" + re.escape(mot.lower()) + r"\b"
    resultats = []
    for (source, page), texte in pages_texte.items():
        n = len(re.findall(motif, texte.lower()))
        if n > 0:
            resultats.append({"source": source, "page": page, "occurrences": n})
    total = sum(r["occurrences"] for r in resultats)
    nb_pages = len(resultats)
    return resultats, total, nb_pages
st.title('La Revue du Maghreb')
st.info("les réponses s'appuie sur un OCR imparfait, verifiez les réponses")
onglet_chat, onglet_mots = st.tabs(["Chat", "Recherche par mot"])
with onglet_chat:
    #crée l'historique des messages
    if "historique" not in st.session_state:
        st.session_state["historique"] = []
    if st.sidebar.button("Effacer la conversation"):
        st.session_state["historique"] = []
        st.rerun()
    #affiche les anciens messages
    zone_messages = st.container()  
    with zone_messages:
        for message in st.session_state['historique']:
            with st.chat_message(message['role']):
                st.write(message['texte'])
                if "pages" in message:
                    with st.expander("Voir les pages sources"):
                        for source, page in message["pages"]:
                            st.image(image_page(source, page), caption=f"{source}, p. {page}")
        #pose la question
    question = st.chat_input("Pose ta question sur la revue")
    #si une question arrive ca lance la boucle user & assistant
    if question:        
        with zone_messages:

            with st.chat_message("user"):
                st.write(question)
                st.session_state["historique"].append({"role": "user", "texte": question})
            with st.chat_message("assistant"):
                with st.spinner("Recherche dans la revue..."):
                    texte, pages = repondre(question)
                st.write(texte)
                with st.expander("Voir les pages sources"):
                    for source, page in pages:
                        st.image(image_page(source, page), caption=f"{source}, p. {page}")
                st.session_state["historique"].append({"role": "assistant", "texte": texte, "pages": pages})

with onglet_mots:
    mot = st.text_input("Mot ou nom à rechercher")
    if mot:
        resultats, total, nb_pages = compter_mot(mot)
        col1, col2 = st.columns(2)
        col1.metric("Occurrences", total)
        col2.metric("Pages", nb_pages)
        st.caption("Minimum : les mots mal lus par l'OCR ne sont pas comptés.")
        st.dataframe(resultats)


