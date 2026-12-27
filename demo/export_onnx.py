"""NutriScan - export de la démo web (ONNX, exécutée dans le navigateur).

Assemble dans un seul graphe ONNX :
  1. le classifieur NutriScan (EfficientNet-B0 fine-tuné sur 10 plats de Food-101) ;
  2. un détecteur « est-ce de la nourriture ? » : EfficientNet-B0 pré-entraîné sur ImageNet,
     dont on additionne les probabilités des classes alimentaires (plats, fruits, légumes, assiettes...).

Les poids sont stockés en demi-précision (float16) puis reconvertis en float32 dans le graphe :
le fichier passe de 37 Mo à 19 Mo, sans changer les prédictions.

Usage :
  pip install torch torchvision onnx onnxruntime efficientnet_pytorch
  python export_onnx.py            -> nutriscan_v2.onnx (+ 3 morceaux nutriscan_v2_partN.bin pour l'hébergement)
"""
import numpy as np
import onnx
import onnxruntime as ort
import torch
from efficientnet_pytorch import EfficientNet
from onnx import TensorProto, helper, numpy_helper
from torchvision import models

# Classes ImageNet liées à la nourriture (plats, fruits et légumes, vaisselle, table, restaurant)
FOOD = [i for i in range(923, 966) if i != 958] + [809, 659, 567, 762, 532, 813, 910, 828, 868]

# 1. Classifieur NutriScan (produit par train.py)
dish = models.efficientnet_b0()
dish.classifier[1] = torch.nn.Linear(1280, 10)
dish.load_state_dict(torch.load("../nutriscan_model.pt", map_location="cpu", weights_only=True))
dish.eval()

# 2. Détecteur : EfficientNet-B0 ImageNet (poids publiés par efficientnet_pytorch)
inet = EfficientNet.from_pretrained("efficientnet-b0")
inet.set_swish(memory_efficient=False)  # version exportable en ONNX
inet.eval()


class NutriScanWeb(torch.nn.Module):
    """Entrée : image 1x3x224x224 normalisée ImageNet. Sorties : logits des 10 plats, score « nourriture »."""

    def __init__(self):
        super().__init__()
        self.dish, self.inet = dish, inet
        self.register_buffer("mask", torch.zeros(1000).index_fill_(0, torch.tensor(FOOD), 1.0))

    def forward(self, x):
        return self.dish(x), (torch.softmax(self.inet(x), 1) * self.mask).sum(1)


model = NutriScanWeb().eval()
torch.onnx.export(model, torch.randn(1, 3, 224, 224), "nutriscan_fp32.onnx",
                  input_names=["image"], output_names=["logits", "food"], opset_version=17, dynamo=False)

# Poids en float16 + nœuds Cast vers float32 (calcul toujours en float32)
mod = onnx.load("nutriscan_fp32.onnx")
g = mod.graph
casts, new_inits = [], []
for init in list(g.initializer):
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) > 16:
        h = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_h")
        new_inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT))
        g.initializer.remove(init)
g.initializer.extend(new_inits)
nodes = casts + list(g.node)
del g.node[:]
g.node.extend(nodes)
onnx.checker.check_model(mod)
onnx.save(mod, "nutriscan_v2.onnx")

# Vérification : mêmes prédictions que PyTorch
sess = ort.InferenceSession("nutriscan_v2.onnx")
x = torch.randn(8, 3, 224, 224)
with torch.no_grad():
    for i in range(8):
        t_logits, t_food = model(x[i:i + 1])
        o_logits, o_food = sess.run(None, {"image": x[i:i + 1].numpy()})
        assert t_logits.argmax() == o_logits.argmax()
        assert abs(float(t_food) - float(o_food[0])) < 0.01
print("Export vérifié : mêmes prédictions que PyTorch")

# Découpage en 3 morceaux (< 10 Mo chacun) pour l'hébergement ; la page les réassemble
data = open("nutriscan_v2.onnx", "rb").read()
k = -(-len(data) // 3)
for i in range(3):
    open(f"nutriscan_v2_part{i + 1}.bin", "wb").write(data[i * k:(i + 1) * k])
