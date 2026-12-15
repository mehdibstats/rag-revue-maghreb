# La Revue du Maghreb (1916-1918) : recherche et questions sur un corpus numérisé

Outil de recherche sur *La Revue du Maghreb*, une revue publiée à Genève entre 1916 et 1918 par Mohammed Bach-Hamba, « tribune des revendications des indigènes ». Le point de départ est un ensemble de photos des deux volumes (598 pages). L'objectif est de permettre à des doctorants qui travaillent sur la revue de retrouver rapidement un passage, de compter les occurrences d'un mot, et de poser des questions en langage naturel, en ayant toujours la page d'origine sous les yeux.

L'application est en ligne : https://revue-maghreb-456966836604.europe-west1.run.app (la première ouverture peut prendre une minute, voir [Déploiement](#déploiement)).

L'OCR, la base vectorielle et la recherche sont faits par mes propres scripts. Seule la rédaction des réponses passe par l'API de Mistral : pour chaque question, elle reçoit la question et les extraits retrouvés, rien d'autre. L'utilisation des données pour l'entraînement est désactivée sur le compte.

![Capture de l'application](docs/capture_app.png)

## Ce que fait l'application

L'interface (Streamlit) propose deux onglets.

**Chat.** On pose une question sur la revue. Le système retrouve les passages pertinents, puis Mistral Small rédige une réponse à partir de ces seuls passages, en citant la source et la page. Sous chaque réponse, on peut afficher les photos des pages utilisées pour vérifier.

**Recherche par mot.** On tape un mot ou un nom (par exemple « Barouni » ou « Medjeba »). L'application donne le nombre total d'occurrences, le nombre de pages concernées et le détail page par page. C'est l'outil pour une recherche exhaustive, là où le chat ne remonte que les passages les plus pertinents.

![Recherche par mot](docs/capture_recherche.png)

Les numéros de page sont ceux du PDF.

## Pipeline

```
Photos des pages (PDF)
   │
   ▼
OCR : PaddleOCR-VL (détection de la mise en page)          paddle_ocr.py
   │   un .md et un .json par page (blocs avec label, bbox, content)
   ▼
Reconstruction des pages                                    paddle_ocr.py
   │   blocs de la page voisine écartés, notes de bas de page ajoutées,
   │   titre de l'article extrait  →  corpus_paddle.json
   ▼
Base vectorielle                                            RAG.py
   │   découpage en morceaux de 500 caractères (chevauchement de 50),
   │   embeddings bge-m3, sauvegarde joblib
   ▼
Recherche hybride + génération                              app.py
       recherche par le sens (bge-m3) + par mots-clés (BM25),
       fusion par rangs (RRF), élargissement à la page entière,
       réponse de Mistral Small via l'API Mistral
```

## Choix techniques et mesures

Chaque changement d'outil a été mesuré avant d'être adopté.

### OCR

Mesure sur 3 pages retapées à la main (pages 5 à 7 du premier volume), en taux d'erreur sur les mots (WER), après mise en minuscules, suppression de la ponctuation et recollage des mots coupés :

| Moteur | WER |
|---|---|
| EasyOCR | 26 % |
| Tesseract (`fra`) | 11 % |
| PaddleOCR-VL | 1,0 % |

Ces 3 pages sont plutôt propres. Pour juger le livre entier, un diagnostic automatique compte, pour chaque page, la part de mots absents d'un dictionnaire français (avec `pyspellchecker`). Une page saine tourne autour de 6 à 8 %, à cause des noms propres et des mots rares.

| | Tesseract | PaddleOCR-VL |
|---|---|---|
| Pages au-dessus de 30 % (inexploitables) | 18 | 2 (les deux fiches de bibliothèque) |
| Pages entre 15 et 30 % (dégradées) | environ 100 | 6 (couvertures de numéros, pages presque vides) |

Avant de passer à Paddle, j'ai essayé d'améliorer Tesseract : relance avec `--psm 4` sur les pages suspectes, puis OCR en deux passes avec rognage de la page voisine (253 pages améliorées sur 597). Ces scripts sont dans `archive_tesseract/`. Le gain était réel mais limité, surtout sur les photos courbées ou prises de biais, que PaddleOCR-VL gère beaucoup mieux grâce à sa détection de la mise en page.

### Recherche

Évaluation sur 8 questions dont la réponse est connue (dont une question piège hors corpus) :

| Configuration (OCR Tesseract) | Score |
|---|---|
| Embeddings MiniLM, recherche par le sens | 4/8 |
| Embeddings bge-m3 | 6/8 |
| bge-m3 + BM25, fusion RRF | 7/8 |

La recherche par mots-clés (BM25) rattrape les questions qui contiennent un terme exact (« internement administratif », « élite instruite ») que la recherche par le sens classait mal. L'élargissement du contexte à la page entière permet de relier une note de bas de page au passage qui l'appelle (exemple : retrouver que le journal publié à Tunis de 1907 à 1912 est *Le Tunisien*).

## Limites

- **Les synthèses du LLM restent à vérifier.** Le texte est maintenant fiable, mais le modèle peut mal résumer. Avec qwen3:8b (la première version tournait en local avec Ollama), il a par exemple attribué à plusieurs auteurs un avis contraire au leur sur la répartition des impôts en Algérie, ou confondu l'internement administratif avec le régime de l'indigénat décrit sur la même page. Le prompt a été renforcé (citer chaque information, distinguer ce que dit la revue de ce qu'elle cite, ne pas généraliser), ce qui a corrigé une partie de ces erreurs mais pas toutes. C'est pour cela que les pages sources sont toujours affichées. Ces cas restent à réévaluer avec Mistral Small.
- **Le décalage de vocabulaire.** Une question formulée avec des mots absents du texte (« de quel journal la revue est-elle la suite », alors que le texte dit « continuera l'œuvre commencée par ») peut ne pas retrouver le bon passage.
- **Chaque question est traitée séparément.** Le modèle ne se souvient pas de la question précédente : « Et en 1918 ? » ne fonctionne pas, il faut reformuler la question en entier.
- **Le comptage des occurrences est un minimum** : un mot mal lu par l'OCR n'est pas compté.
- **Les scores de recherche servent à classer**, ils ne sont pas calibrés et ne doivent pas être lus comme une probabilité.

## Installation

Deux environnements séparés, à cause d'un conflit entre les bibliothèques CUDA de Paddle et de PyTorch.

**Environnement `ocr`** (uniquement pour refaire l'OCR) :
```
conda create -n ocr python=3.12
conda activate ocr
python -m pip install --pre paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/nightly/cu129/
pip install -r requirements_ocr.txt
```

**Environnement `rag`** (base vectorielle et application) :
```
conda create -n rag python=3.12
conda activate rag
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_rag.txt
```

**Clé API Mistral**, rangée dans une variable d'environnement de l'env `rag` (jamais dans le code) :
```
conda env config vars set MISTRAL_API_KEY=ta_clé
conda deactivate
conda activate rag
```

**Les données** ne sont pas sur GitHub (fichiers lourds). Elles vont dans un dossier `donnees/` à la racine :
```
donnees/
  revue_1916.pdf
  Revue du Maghreb, 1917 et 1918.pdf
  corpus_paddle.json          produit par paddle_ocr.py
  base_vectorielle.joblib     produit par RAG.py
```

Configuration testée : Windows 11, RTX 5060 Ti, 32 Go de RAM.

## Utilisation en local

```
conda activate rag
python RAG.py              # construit donnees/base_vectorielle.joblib à partir de donnees/corpus_paddle.json
streamlit run app.py       # lance l'application sur http://localhost:8501
```

Les deux commandes se lancent depuis la racine du projet, car les chemins vers `donnees/` sont relatifs.

## Déploiement

L'application est hébergée sur Google Cloud Run, qui ne fait tourner la machine que lorsque quelqu'un l'utilise.

- Le `Dockerfile` part de `python:3.12-slim`, installe torch en version CPU (le serveur n'a pas de carte graphique), puis les dépendances, et télécharge bge-m3 pendant la construction de l'image, car l'application fonctionne hors ligne pour Hugging Face (`HF_HUB_OFFLINE=1`).
- Le `.gcloudignore` liste les fichiers à ne pas envoyer. Il est indispensable : sans lui, Google reprend le `.gitignore`, qui exclut `donnees/`.
- La clé Mistral est stockée dans Secret Manager (secret `mistral-api-key`) et transmise à l'application au démarrage.

Commande de déploiement, à lancer depuis la racine du projet (aussi pour chaque mise à jour) :
```
gcloud run deploy revue-maghreb --source . --region europe-west1 --memory 4Gi --cpu 2 --min-instances 1 --max-instances 1 --allow-unauthenticated --set-secrets MISTRAL_API_KEY=mistral-api-key:latest
```

- `--memory 4Gi` : bge-m3 occupe environ 2 à 3 Go en mémoire.
- `--max-instances 1` : jamais plus d'une machine à la fois, pour éviter toute dérive de coût.
- Après une période sans visite, la machine s'éteint. La première ouverture suivante prend alors jusqu'à une minute, le temps de recharger bge-m3.

**Coût.** L'hébergement reste dans la partie gratuite de Cloud Run pour un usage de quelques personnes. Côté Mistral, une question (environ 8 000 tokens envoyés, 400 reçus) coûte de l'ordre de 0,15 centime, sur un crédit prépayé.

## Structure du dépôt

```
paddle_ocr.py          OCR PaddleOCR-VL et reconstruction du corpus
RAG.py                 construction de la base vectorielle
app.py                 application Streamlit
Dockerfile             construction de l'image pour Cloud Run
.gcloudignore          fichiers exclus de l'envoi vers Cloud Run
requirements_ocr.txt   dépendances de l'environnement ocr
requirements_rag.txt   dépendances de l'environnement rag
archive_tesseract/     première version de l'OCR (Tesseract, diagnostic, psm 4, rognage)
donnees/               PDF, corpus et base vectorielle (non versionné)
```

## Pistes d'amélioration

- Rattacher chaque page au numéro de la revue (les couvertures donnent le numéro et la date de chaque livraison) pour pouvoir citer « juillet-août 1917 ».
- Reformuler la question avec le vocabulaire de l'époque avant la recherche.
- Ajouter un reranker et élargir le jeu de questions de test avec celles des doctorants.
- Ajouter une mémoire de conversation : reformuler une question de suivi (« Et en 1918 ? ») en question complète avant la recherche.
- Réévaluer les 8 questions de test avec Mistral Small et comparer à qwen3:8b.
- Redéployer automatiquement à chaque `git push` avec GitHub Actions.
- Protéger l'accès par un mot de passe si l'outil est diffusé plus largement.
