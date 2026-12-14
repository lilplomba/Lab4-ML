"""Пример применения весов CNN к изображению без метки."""

import argparse
from PIL import Image
import torch
from dataset import downsample
from main import network
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument(
    "--task", choices=["binary", "category", "onehot", "multi"], default="category"
)
parser.add_argument("--cnn", type=int, choices=[1, 2, 3], default=3)
args = parser.parse_args()
params = torch.load(
    f"results/{args.task}_CNN{args.cnn}.pt", map_location="cpu", weights_only=True
)
model = network(args.cnn, dict(binary=1, category=3, onehot=3, multi=6)[args.task])
model.load_state_dict(params["state"])
model.eval()
with Image.open(args.image) as im:
    rgb = np.asarray(im.convert("RGB").resize((32, 32))).transpose(2, 0, 1)
x = torch.from_numpy(downsample(rgb[None], 16))
with torch.no_grad():
    z = model((x - params["mean"]) / params["sd"])[0]
if args.task == "binary":
    print("aquatic mammals" if z.item() >= params["threshold"] else "other")
elif args.task == "multi":
    print(
        ["chimpanzee", "man", "beaver"][z[:3].argmax().item()],
        ["large omnivores and herbivores", "people", "aquatic mammals"][
            z[3:].argmax().item()
        ],
    )
else:
    print(["beaver", "dolphin", "seal"][z.argmax().item()])
