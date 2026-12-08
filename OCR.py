#%% OCR
import pymupdf, pytesseract
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

dossier = Path("C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_pages_p2")
dossier.mkdir(parents=True, exist_ok=True)

with pymupdf.open("C:/Users/InfoWare31/Desktop/rag_maghreb/La_revue_du maghreb/Revue du Maghreb, 1917 et 1918.pdf") as doc:
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=300)
        pix.save(dossier / "page_temp.png")

        data = pytesseract.image_to_data(str(dossier / "page_temp.png"), lang="fra",
                                         output_type=pytesseract.Output.DICT)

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

        with open(dossier / f"p2_page_{i:04d}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lignes))

        print(f"page {i} ok")
#%% RAG 


    


