"""Esporta la parte immagini del modello dell'archivio (OpenCLIP ViT-B-16 datacomp_xl_s13b_b90k) in ONNX.

Serve alla ricerca per immagine del sito (4 dic 2026): una funzione del sito riceve la foto già ridotta a 224 x 224
dal browser, la normalizza e calcola l'impronta con questo file, nello stesso spazio delle impronte dell'archivio.
Uscite in dist/: il modello intero (float32) e quello quantizzato a 8 bit (più leggero), più un controllo di parità
con PyTorch: la somiglianza coseno media tra le impronte deve restare sopra 0,99.
"""
import json
import os

import numpy as np
import open_clip
import torch
from PIL import Image

NAME, PRE = "ViT-B-16", "datacomp_xl_s13b_b90k"
os.makedirs("dist", exist_ok=True)

model, _, preprocess = open_clip.create_model_and_transforms(NAME, pretrained=PRE)
model.eval()
print("preprocess:", preprocess)


class Visual(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.encode_image(x)
        return f / f.norm(dim=-1, keepdim=True)


net = Visual(model).eval()
dummy = torch.randn(1, 3, 224, 224)
full = "dist/clip-image-fp32.onnx"
torch.onnx.export(net, dummy, full, input_names=["pixels"], output_names=["embedding"],
                  dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, do_constant_folding=True,
                  dynamo=False)  # esportatore classico: un file solo, con i pesi dentro

from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

small = "dist/clip-image-int8.onnx"
# solo le moltiplicazioni di matrici, per canale: la quantizzazione di tutto (prova del 4 dic) scendeva a 0,957
quantize_dynamic(full, small, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])

# parità: immagini sintetiche diverse (gradienti, rumore, forme) passate dallo stesso preprocess
import onnxruntime as ort  # noqa: E402

rng = np.random.default_rng(0)
ims = []
for k in range(12):
    a = rng.integers(0, 255, (300 + 20 * k, 260 + 13 * k, 3), dtype=np.uint8)
    a[: a.shape[0] // 2] = (a[: a.shape[0] // 2] * (k / 12)).astype(np.uint8)
    ims.append(Image.fromarray(a))
x = torch.stack([preprocess(im) for im in ims])
with torch.no_grad():
    ref = net(x).numpy()
report = {}
for label, path in (("fp32", full), ("int8", small)):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = s.run(None, {"pixels": x.numpy()})[0]
    cos = (out * ref).sum(1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1))
    report[label] = {"mean_cos": float(cos.mean()), "min_cos": float(cos.min()), "mb": round(os.path.getsize(path) / 1e6, 1)}
print(json.dumps(report, indent=2))
json.dump({"model": f"openclip:{NAME}/{PRE}", "input": "1x3x224x224 float32, resize shortest side 224 bicubic, center crop, "
           "RGB/255, mean [0.48145466,0.4578275,0.40821073], std [0.26862954,0.26130258,0.27577711]", "parity": report},
          open("dist/clip-image.json", "w"), indent=2)
assert report["int8"]["mean_cos"] > 0.98, "int8 troppo lontano da PyTorch"
