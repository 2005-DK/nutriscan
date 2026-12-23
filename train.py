"""NutriScan - entrainement du modele de reconnaissance de plats.

Transfer learning : EfficientNet-B0 pre-entraine sur ImageNet, fine-tune
sur 10 classes du dataset Food-101. Concu pour tourner sur Google Colab (GPU T4).

Usage : python train.py   ->  produit nutriscan_model.pt
"""
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

PLATS = ["chicken_wings", "fried_rice", "spaghetti_bolognese", "caesar_salad", "steak",
         "omelette", "pizza", "hamburger", "french_fries", "sushi"]
EPOQUES = 3

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Appareil :", device)

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), norm])
tf_test = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), norm])

# Food-101 : 101 000 images (~5 Go), telechargees automatiquement
train_full = datasets.Food101("data", split="train", download=True, transform=tf_train)
test_full = datasets.Food101("data", split="test", download=True, transform=tf_test)
nouveau = {train_full.class_to_idx[p]: i for i, p in enumerate(PLATS)}


class SousEnsemble(Dataset):
    """Garde uniquement les 10 plats choisis et renumerote les classes de 0 a 9."""

    def __init__(self, ds):
        self.ds = ds
        self.ids = [i for i, l in enumerate(ds._labels) if l in nouveau]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x, y = self.ds[self.ids[i]]
        return x, nouveau[y]


train = DataLoader(SousEnsemble(train_full), batch_size=64, shuffle=True, num_workers=2)
test = DataLoader(SousEnsemble(test_full), batch_size=64, num_workers=2)
print("Images d'entrainement :", len(train.dataset), "| images de test :", len(test.dataset))

model = models.efficientnet_b0(weights="DEFAULT")
model.classifier[1] = torch.nn.Linear(1280, len(PLATS))
model = model.to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(EPOQUES):
    model.train()
    for x, y in train:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

    model.eval()
    bons = total = 0
    with torch.no_grad():
        for x, y in test:
            pred = model(x.to(device)).argmax(1).cpu()
            bons += (pred == y).sum().item()
            total += len(y)
    print(f"Epoque {epoch + 1} : precision = {100 * bons / total:.1f} %")

torch.save(model.state_dict(), "nutriscan_model.pt")
print("Modele enregistre : nutriscan_model.pt")
