#%% OCR
import pymupdf, pytesseract
from pathlib import Path
from spellchecker import SpellChecker
from pathlib import Path 
from statistics import median
spell = SpellChecker(language= "fr") 
import re

pytesseract.pytesseract.tesseract_cmd = r"C://Program Files//Tesseract-OCR//tesseract.exe"

dossier_sortie = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_psm4_test")
dossier_sortie.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages" : "1916",
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2" : '1917-1918'
}   
VOLUMES = {
    "page_":    "c://Users//InfoWare31//Desktop//rag_maghreb//La_revue_du maghreb//revue_1916.pdf",
    "p2_page_": "c://Users//InfoWare31//Desktop//rag_maghreb//La_revue_du maghreb//Revue du Maghreb, 1917 et 1918.pdf",
}
ocr_erreur = []

    
for dossier, source in SOURCES.items():
    for fichier in sorted(Path(dossier).glob('*.txt')):
        texte = fichier.read_text(encoding= 'utf-8')
        texte = re.sub(r"-\s*\n\s*", "", texte)
        mots = spell.split_words(texte)
        
        if len(mots) > 0:
            inconnus = spell.unknown(mots)
            pct_erreur = round(len(inconnus) / len(mots)* 100) 
            ocr_erreur.append({'page' : fichier.name, '%_erreur' : pct_erreur, 'nb_mots' : len(mots)})

pages_suspectes = [item['page'] for item in ocr_erreur if item['%_erreur'] > 20 or item['nb_mots'] < 240]

for prefixe, pdf in VOLUMES.items():
    # 1. les noms de CE volume
    noms = [nom for nom in pages_suspectes if nom.startswith(prefixe)]
    # 2. leurs numéros
    indices = [int(Path(nom).stem[-4:]) for nom in noms]
    print(prefixe, len(indices), "pages")

    # 3. le PDF de CE volume
    with pymupdf.open(pdf) as doc:
        for i in indices:
            page = doc[i]
            pix = page.get_pixmap(dpi=300)
            pix.save(dossier_sortie / "page_temp.png")
            data = pytesseract.image_to_data(str(dossier_sortie / "page_temp.png"), lang="fra",
                                 config="--psm 4", output_type=pytesseract.Output.DICT)
            # 1. on range les mots par bloc
            blocs = {}
            for k in range(len(data["text"])):
                if data["text"][k].strip():
                    blocs.setdefault(data["block_num"][k], []).append(k)
            # 2. on garde les blocs assez larges, et on recolle les lignes
            lignes = []
            for idx in blocs.values():
                gauche = min(data["left"][k] for k in idx)
                droite = max(data["left"][k] + data["width"][k] for k in idx)
                if droite - gauche > 0.15 * pix.width:
                    par_ligne = {}
                    for k in idx:
                        cle = (data["par_num"][k], data["line_num"][k])
                        par_ligne.setdefault(cle, []).append(data["text"][k])
                    lignes += [" ".join(mots) for mots in par_ligne.values()]
            print(f"{prefixe}{i} ok")
            # 4. le nom avec le préfixe de CE volume
            with open(dossier_sortie / f"{prefixe}{i:04d}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lignes))
# %%
def scorer(sources):
    ocr_erreur = []
    for dossier, source in sources.items():
        for fichier in sorted(Path(dossier).glob('*.txt')):
            texte = fichier.read_text(encoding= 'utf-8')
            texte = re.sub(r"-\s*\n\s*", "", texte)
            mots = spell.split_words(texte)
            
            if len(mots) > 0:
                inconnus = spell.unknown(mots)
                pct_erreur = round(len(inconnus) / len(mots)* 100) 
                ocr_erreur.append({'page' : fichier.name, '%_erreur' : pct_erreur, 'nb_mots' : len(mots)})
    return ocr_erreur

#%%
import pymupdf, pytesseract
from pathlib import Path
from spellchecker import SpellChecker
from pathlib import Path 
from statistics import median
spell = SpellChecker(language= "fr") 
import re
SOURCES_ORIGINE = {
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages" : "1916",
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2" : "1917-1918"
}

SOURCES_ROGNAGE = {
    "C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_rognage" : "rognage"
}

anciens = scorer(SOURCES_ORIGINE)   # tes 2 dossiers d'origine
nouveaux = scorer(SOURCES_ROGNAGE)     # le dossier ocr_psm4_test
anciens_par_nom = {item['page']: item for item in anciens}

ameliorees = 0

for item in nouveaux:
    ancien = anciens_par_nom.get(item['page'])
    if ancien is None:
        continue
    print(f"{item['page']} | % : {ancien['%_erreur']} -> {item['%_erreur']} | mots : {ancien['nb_mots']} -> {item['nb_mots']}")

    if item['%_erreur'] < ancien['%_erreur']:
        ameliorees += 1

print(f"{ameliorees} pages améliorées sur {len(nouveaux)}")
# %%
import shutil
dossier_rognage = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_rognage")
dossier_1916 = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages")
dossier_p2   = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2")
remplacees = 0
for item in nouveaux:
    ancien = anciens_par_nom.get(item['page'])
    if ancien is None:
        continue

    plus_propre = item['%_erreur'] <= ancien['%_erreur'] and item['nb_mots'] >= 0.9 * ancien['nb_mots']
    plus_de_texte = item['nb_mots'] >= 1.2 * ancien['nb_mots'] and item['%_erreur'] <= ancien['%_erreur'] + 3

    if (plus_propre or plus_de_texte) and item['nb_mots'] <= 450:
        source = dossier_rognage / item['page']
        if item['page'].startswith("p2_"):
                destination = dossier_p2 / item['page']
        else: 
            destination = dossier_1916 / item["page"]
        shutil.copy(source, destination)
        remplacees += 1
print(f"{remplacees} pages à remplacer sur {len(nouveaux)}")
# %%
