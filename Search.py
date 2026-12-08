import joblib
import torch
from sentence_transformers import SentenceTransformer, util

base = joblib.load("base_vectorielle.joblib")

# ------------------------------------------------------------------
# 5. Rechercher les morceaux les plus proches d'une question
# ------------------------------------------------------------------
question = "Qu'est il arrivé aux resistants tunisiens en 1917 ?"

def rechercher(question, sentences, embeddings,metadata, model, k = 3):
    encod_qst = model.encode(question, normalize_embeddings = True)
    similarities = util.cos_sim(encod_qst, embeddings)[0]
    k = min(k, len(sentences))
    top_scores, top_indices = torch.topk(similarities, k= k)
    return [(top_scores[i].item(), sentences[top_indices[i].item()], metadata[top_indices[i].item()]) for i in range(k)]

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

resultats = rechercher(question,base['textes'], base['embeddings'],base['metadatas'], model)
for score, chunk, metadata in resultats:
    print(f"{score:.4f} | {metadata['source']} p.{metadata['page']}\n{chunk}\n")
