# Démo web de NutriScan

La démo en ligne : **https://huggingface.co/spaces/APETI/nutriscan**

- `export_onnx.py` : assemble le classifieur NutriScan et un détecteur « est-ce de la nourriture ? » (EfficientNet-B0 ImageNet) dans un seul modèle ONNX, avec des poids en demi-précision (19 Mo), puis vérifie que les prédictions sont identiques à PyTorch.
- `index.html` : la page de la démo. Le modèle s'exécute dans le navigateur avec ONNX Runtime Web (WebAssembly) : prétraitement identique à l'entraînement (redimensionnement 256, recadrage 224, normalisation ImageNet), détection des photos sans plat, calcul des calories et des macronutriments.

Résultats mesurés dans le navigateur : 72 photos de plats sur 75 bien reconnues (jeu de test Food-101), aucune rejetée à tort ; 25 photos sans plat sur 29 rejetées (les 4 autres, des fruits ou une boîte, affichent « confiance faible »).
