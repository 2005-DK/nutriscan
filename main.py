"""NutriScan API - reconnaissance de repas par IA + estimation nutritionnelle.

Lancer :  uvicorn main:app --port 8000   puis ouvrir http://localhost:8000/docs
"""
import io

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

PLATS = ["chicken_wings", "fried_rice", "spaghetti_bolognese", "caesar_salad", "steak",
         "omelette", "pizza", "hamburger", "french_fries", "sushi"]

# Valeurs moyennes pour 100 g (inspirees de la table Ciqual - ANSES), approximatives
# plat : (nom, portion en g, kcal, proteines, glucides, lipides)
NUTRITION = {
    "chicken_wings":       ("Ailes de poulet",      200, 250, 24.0,  0.0, 17.0),
    "fried_rice":          ("Riz cantonais",        300, 165,  5.0, 25.0,  5.0),
    "spaghetti_bolognese": ("Spaghetti bolognaise", 350, 140,  7.0, 18.0,  4.5),
    "caesar_salad":        ("Salade Cesar",         250, 150,  8.0,  6.0, 11.0),
    "steak":               ("Steak de boeuf",       150, 200, 28.0,  0.0, 10.0),
    "omelette":            ("Omelette",             150, 155, 11.0,  0.5, 12.0),
    "pizza":               ("Pizza",                300, 250, 10.0, 30.0, 10.0),
    "hamburger":           ("Hamburger",            220, 250, 13.0, 25.0, 11.0),
    "french_fries":        ("Frites",               150, 290,  3.5, 36.0, 14.0),
    "sushi":               ("Sushi",                200, 145,  6.0, 25.0,  2.0),
}

device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.efficientnet_b0()
model.classifier[1] = torch.nn.Linear(1280, len(PLATS))
model.load_state_dict(torch.load("nutriscan_model.pt", map_location=device))
model.to(device).eval()

preparation = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(
    title="NutriScan API",
    description="Envoie la photo d'un repas : l'IA reconnait le plat et estime ses calories et macros.",
    version="1.0.0",
)


@app.get("/")
def accueil():
    return {"message": "Bienvenue sur l'API NutriScan", "documentation": "/docs", "plats": len(PLATS)}


@app.get("/plats")
def liste_plats():
    return [{"id": p, "nom": NUTRITION[p][0]} for p in PLATS]


@app.post("/analyser")
async def analyser(photo: UploadFile = File(..., description="Photo du repas (jpg ou png)")):
    if not (photo.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit etre une image (jpg, png).")
    try:
        image = Image.open(io.BytesIO(await photo.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Image illisible.")

    with torch.no_grad():
        proba = torch.softmax(model(preparation(image).unsqueeze(0).to(device)), 1)[0].cpu()
    top = proba.topk(3)
    plat = PLATS[top.indices[0]]
    nom, portion, kcal, prot, gluc, lip = NUTRITION[plat]
    f = portion / 100
    return {
        "plat": nom,
        "confiance": round(100 * top.values[0].item(), 1),
        "portion_g": portion,
        "nutrition": {
            "calories_kcal": round(kcal * f),
            "proteines_g": round(prot * f, 1),
            "glucides_g": round(gluc * f, 1),
            "lipides_g": round(lip * f, 1),
        },
        "autres_possibilites": [
            {"plat": NUTRITION[PLATS[i]][0], "confiance": round(100 * p.item(), 1)}
            for p, i in zip(top.values[1:], top.indices[1:])
        ],
    }
