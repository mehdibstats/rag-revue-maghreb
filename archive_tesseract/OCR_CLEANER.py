from spellchecker import SpellChecker
from pathlib import Path 
from statistics import median
spell = SpellChecker(language= "fr") 
import re

SOURCES = {
"C:/Users/InfoWare31/Desktop/rag_maghreb/ocr_psm4_test" : 'test_psm4'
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

ocr_erreur_sorted = sorted(ocr_erreur, key = lambda x: x['%_erreur'], reverse= True)
ocr_manquants_sorted = sorted(ocr_erreur, key = lambda x: x['nb_mots'])
for item in ocr_manquants_sorted[:50]:
    print(item)

valeurs = [item['nb_mots'] for item in ocr_erreur if item.get("nb_mots") is not None]
med = median(valeurs)
resultat = [item for item in ocr_erreur if item["page"] == 'page_0009.txt']
print(resultat)
pages_suspectes = [item['page'] for item in ocr_erreur if item['%_erreur'] > 20 or item['nb_mots'] < 240]
len(pages_suspectes)