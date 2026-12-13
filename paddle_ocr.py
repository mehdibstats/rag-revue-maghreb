#%%
import re
import json
import time
import pypdf
import pymupdf
from pathlib import Path
from paddleocr import PaddleOCRVL
dossier = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb")
#pipeline = PaddleOCRVL(pipeline_version = "v1.8", merge_layout_blocks=False)
# %%
import json
import re

MARGE = 10   # pixels de tolérance pour "touche le bord"
LABELS_TEXTE = {"text", "doc_title", "paragraph_title", "table"}

def reconstruire_page(fichier_json):
    with open(fichier_json, encoding="utf-8") as f:
        data = json.load(f)
    largeur = data["width"]

    corps, notes = [], []
    titre, numero = None, None

    for b in data["blocs"]:
        x1, _, x2, _ = b["bbox"]
        # 1. page voisine : le bloc touche le bord gauche ou droit
        if x1 <= MARGE or x2 >= largeur - MARGE:
            continue
        # 2. "$ ^{1} $" devient "[1]"
        texte = re.sub(r"\$\s*\^\{(\d+)\}\s*\$", r"[\1]", b["content"]).strip()
        if not texte:
            continue
        # 3. tri par label
        if b["label"] in LABELS_TEXTE:
            corps.append(texte)
        elif b["label"] == "footnote":
            notes.append(texte)
        elif b["label"] == "header":
            titre = texte
        elif b["label"] == "number":
            numero = texte

    page = "\n\n".join(corps)
    if notes:
        page += "\n\nNotes :\n" + "\n".join(notes)

    return {"texte": page, "titre_article": titre, "page_imprimee": numero}

# %%
partie = 0
documents = []
for chemin in dossier.glob("*.pdf"):
    partie += 1
    dossier_reception = Path(f"C://Users//InfoWare31//Desktop//rag_maghreb//La_revue_du maghreb/ocr_paddle_{chemin.stem.removeprefix("revue_")}")
    dossier_reception.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(chemin) as doc:
        for i, page in enumerate(doc):
            index = i + 1
            fichier_md = dossier_reception / f"p{partie}_page_{index:04d}.md"
            if fichier_md.exists(): continue
            debut = time.time()
            pix = page.get_pixmap(dpi = 150)
            pix.save(str(dossier_reception / "temp_img.png"))
            resultat = list(pipeline.predict(str(dossier_reception / "temp_img.png")))
            contenu = resultat[0].markdown['markdown_texts']
            blocs = [{"label": b.label, "bbox": [int(x) for x in b.bbox], "content": b.content}
            for b in resultat[0]["parsing_res_list"]]
            with open(dossier_reception / f"p{partie}_page_{index:04d}.json", "w", encoding="utf-8") as f:
                json.dump({"width": resultat[0]["width"], "blocs": blocs}, f, ensure_ascii=False)
            documents.append({'fichier': chemin.name, 'page' : index, 'texte': contenu})
            with open(dossier_reception / f"p{partie}_page_{index:04d}.md", "w", encoding="utf-8") as f:
                f.write(contenu)
            print(f"page_{index} ok ({time.time() - debut:.1f})")
#%%
corpus = []
for dossier_ocr in dossier.glob("ocr_paddle_*"):
    source = dossier_ocr.name.removeprefix("ocr_paddle_")
    for fichier in sorted(dossier_ocr.glob("*.json")):
        page = int(fichier.stem.split("_")[-1])
        infos = reconstruire_page(fichier)
        infos["source"] = source
        infos["page"] = page
        corpus.append(infos)
with open(dossier / "corpus_paddle.json", "w", encoding="utf-8") as f:
    json.dump(corpus, f, ensure_ascii=False, indent=2)
print(len(corpus), "pages")

#%%
import json
from spellchecker import SpellChecker
spell = SpellChecker(language="fr")

def scorer_corpus(chemin):
    with open(chemin, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    ocr_erreur = []
    for entree in corpus:
        mots = spell.split_words(entree["texte"])
        if len(mots) > 0:
            inconnus = spell.unknown(mots)
            pct_erreur = round(len(inconnus) / len(mots) * 100)
            ocr_erreur.append({"source": entree["source"], "page": entree["page"],
                               "%_erreur": pct_erreur, "nb_mots": len(mots)})
    return ocr_erreur
#%%
resultats = scorer_corpus(dossier / "corpus_paddle.json")
print("repère (pages 10 à 12) :", [r["%_erreur"] for r in resultats if r["source"] == "1916" and r["page"] in (10, 11, 12)])
print("inexploitables (> 30 %) :", len([r for r in resultats if r["%_erreur"] > 30]))
print("dégradées (15-30 %) :", len([r for r in resultats if 15 < r["%_erreur"] <= 30]))