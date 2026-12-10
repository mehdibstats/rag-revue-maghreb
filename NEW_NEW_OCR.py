#%% OCR
import pymupdf, pytesseract
from pathlib import Path
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

dossier = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_rognage")
dossier.mkdir(parents=True, exist_ok=True)  
VOLUMES = {
    "page_":    "c://Users//InfoWare31//Desktop//rag_maghreb//La_revue_du maghreb//revue_1916.pdf",
    "p2_page_": "c://Users//InfoWare31//Desktop//rag_maghreb//La_revue_du maghreb//Revue du Maghreb, 1917 et 1918.pdf",
}

def ocr_rognee(page, dossier):
    # A. photo complète
    pix = page.get_pixmap(dpi=300)
    pix.save(dossier / "page_temp.png")
    # B. 1re passe sur page_temp.png -> data
    data = pytesseract.image_to_data(str(dossier / "page_temp.png"), lang="fra", output_type=pytesseract.Output.DICT)    
    # on regroupe les mots par LIGNE (bloc, paragraphe, ligne)
    lignes_pos = {}
    for k in range(len(data["text"])):
        if data["text"][k].strip():
            cle = (data["block_num"][k], data["par_num"][k], data["line_num"][k])
            lignes_pos.setdefault(cle, []).append(k)

    gauches, droites = [], []
    for idx in lignes_pos.values():
        g = min(data["left"][k] for k in idx)
        d = max(data["left"][k] + data["width"][k] for k in idx)
        if d - g > 0.30 * pix.width:      # on ne garde que les lignes longues
            gauches.append(g)
            droites.append(d)

    if gauches:
        gauches.sort()
        droites.sort()
        bord_gauche = gauches[int(0.1 * len(gauches))]
        bord_droit = droites[int(0.9 * len(droites))]
    else:
        bord_droit = 0   # aucun ligne longue : le cas de secours se déclenchera
    if bord_droit == 0:
        img_a_lire = "page_temp.png"
    else:
        img = Image.open(dossier / "page_temp.png")
        rognee = img.crop((max(0, bord_gauche - 20), 0, min(pix.width, bord_droit + 20), pix.height))
        rognee.save(dossier / "page_rognee.png")
        img_a_lire = "page_rognee.png"

    data2 = pytesseract.image_to_data(str(dossier / img_a_lire), lang="fra",config="--psm 4", output_type=pytesseract.Output.DICT)
    # 1. on range les mots par bloc
    blocs = {}
    for k in range(len(data2["text"])):
        if data2["text"][k].strip():
            blocs.setdefault(data2["block_num"][k], []).append(k)
    # 2. on garde les blocs assez larges, et on recolle les lignes
    lignes2 = []
    for idx in blocs.values():
        gauche = min(data2["left"][k] for k in idx)
        droite = max(data2["left"][k] + data2["width"][k] for k in idx)
        par_ligne = {}
        for k in idx:
            cle = (data2["par_num"][k], data2["line_num"][k])
            par_ligne.setdefault(cle, []).append(data2["text"][k])
        lignes2 += [" ".join(mots) for mots in par_ligne.values()]
    return lignes2
for prefixe, pdf in VOLUMES.items():
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc):
            lignes = ocr_rognee(page, dossier)
            with open(dossier / f"{prefixe}{i:04d}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lignes))
            print(prefixe, i, "ok")
"""
, ("page_", 15), ("p2_page_", 57), ("p2_page_", 293)
for prefixe, pdf in VOLUMES.items():
    with pymupdf.open(pdf) as doc:
            # 1. les noms de CE volume
            noms = [nom for nom in pages_suspectes if nom.startswith(prefixe)]
            # 2. leurs numéros
            indices = [int(Path(nom).stem[-4:]) for nom in noms]
            print(prefixe, len(indices), "pages")
            pix = page.get_pixmap(dpi=300)
            pix.save(dossier / "page_temp.png")
            data = pytesseract.image_to_data(str(dossier / "page_temp.png"), lang="fra", output_type=pytesseract.Output.DICT)
            data2 = pytesseract.image_to_data(str(dossier / "page_rognee.png"), lang="fra",config="--psm 4", output_type=pytesseract.Output.DICT)
            # 1. on range les mots par bloc
            blocs = {}
            for k in range(len(data2["text"])):
                if data2["text"][k].strip():
                    blocs.setdefault(data2["block_num"][k], []).append(k)
            # 2. on garde les blocs assez larges, et on recolle les lignes
            lignes2 = []
            bord_gauche = pix.width
            bord_droit = 0
            for idx in blocs.values():
                gauche = min(data2["left"][k] for k in idx)
                droite = max(data2["left"][k] + data2["width"][k] for k in idx)
                bord_gauche = min(bord_gauche, gauche)
                bord_droit = max(bord_droit, droite)
                par_ligne = {}
                for k in idx:
                    cle = (data2["par_num"][k], data2["line_num"][k])
                    par_ligne.setdefault(cle, []).append(data2["text"][k])
                lignes2 += [" ".join(mots) for mots in par_ligne.values()]
            print(bord_gauche, bord_droit, pix.width)
            with open(dossier / "page_0006_rognee.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lignes2))
"""
# %%
