# NutriScan – Estimer les calories d'un plat à partir d'une photo

> Une IA de vision par ordinateur reconnaît le plat sur la photo, puis estime ses **calories, protéines, glucides et lipides**.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Précision](https://img.shields.io/badge/Pr%C3%A9cision-93.9%25-brightgreen) [![Démo en ligne](https://img.shields.io/badge/D%C3%A9mo-en%20ligne-yellow)](https://huggingface.co/spaces/APETI/nutriscan)

**[Essayer la démo en ligne](https://huggingface.co/spaces/APETI/nutriscan)** : envoyez une photo de plat (ou cliquez sur un exemple) et obtenez le résultat en moins d'une seconde. Le modèle est exporté au format ONNX et s'exécute directement dans le navigateur (ONNX Runtime Web) ; un second modèle (EfficientNet-B0 ImageNet) détecte les photos qui ne montrent pas de nourriture. Code de la démo : [`demo/`](demo/).

## Résultats

| Époque | Précision (jeu de test) |
|---|---|
| 1 | 90,5 % |
| 2 | 91,4 % |
| 3 | **93,9 %** |

Évalué sur **2 500 images jamais vues** pendant l'entraînement (10 classes de Food-101).

Exemple de réponse de l'API :

```json
{
  "plat": "Steak de boeuf",
  "confiance": 97.8,
  "portion_g": 150,
  "nutrition": { "calories_kcal": 300, "proteines_g": 42.0, "glucides_g": 0.0, "lipides_g": 15.0 },
  "autres_possibilites": [ ... ]
}
```

## Fonctionnement

```
Photo  ->  EfficientNet-B0 (PyTorch)  ->  Plat reconnu  ->  Table nutritionnelle  ->  Réponse JSON
```

1. **Données** : 10 classes du dataset [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (7 500 images d'entraînement, 2 500 de test).
2. **Modèle** : *transfer learning* – EfficientNet-B0 pré-entraîné sur ImageNet, dernière couche remplacée et fine-tuning complet (Adam, lr 1e-3, 3 époques, GPU T4 sur Google Colab, ~5 min).
3. **Nutrition** : valeurs moyennes pour 100 g inspirées de la table **Ciqual (ANSES)**, rapportées à une portion standard.
4. **API** : **FastAPI** avec validation des entrées, gestion d'erreurs et documentation **Swagger** automatique.

Plats reconnus : pizza, hamburger, frites, sushi, steak, omelette, salade César, spaghetti bolognaise, riz cantonais, ailes de poulet.

## Installation et lancement

```bash
pip install -r requirements.txt
python train.py                 # entraîne le modèle -> nutriscan_model.pt (GPU recommandé)
uvicorn main:app --port 8000    # lance l'API
```

Ouvrir ensuite **http://localhost:8000/docs** et tester la route `POST /analyser` avec une photo.

| Route | Description |
|---|---|
| `GET /` | Accueil |
| `GET /plats` | Liste des plats reconnus |
| `POST /analyser` | Envoi d'une photo → plat + calories + macros |

## Structure du projet

```
nutriscan/
├── train.py           # entraînement du modèle (transfer learning)
├── main.py            # API FastAPI
├── demo/              # démo web : export ONNX + page exécutée dans le navigateur
├── requirements.txt
└── README.md
```

## Prochaines étapes

- [ ] Étendre aux 101 plats de Food-101 + plats du quotidien
- [ ] Estimation de la portion à partir de l'image
- [ ] Application mobile **Flutter** (en cours)
- [x] Démo en ligne sur [Hugging Face Spaces](https://huggingface.co/spaces/APETI/nutriscan), exécutée dans le navigateur (ONNX)
- [x] Détection des photos qui ne montrent pas de plat

## Limites

Les valeurs nutritionnelles sont des **estimations moyennes** pour une portion standard : elles ne remplacent pas un avis médical ou diététique.

## Auteur

**Dosseh APETI** – Bachelor 3 Développeur de solutions numériques (ESIEE-IT / Coding Factory)  
À la recherche d'une **alternance en IA / développement full-stack – septembre 2027**  
[LinkedIn](https://www.linkedin.com/in/dosseh-apeti/) · [GitHub](https://github.com/2005-DK)
