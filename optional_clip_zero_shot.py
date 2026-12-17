"""Optional CLIP-based label suggestion for segmented spore crops.

This module is intentionally optional. It can suggest morphotype/species-like text labels, but
zero-shot CLIP should not be treated as expert fungal species identification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as imageio
import numpy as np
import torch
from PIL import Image
from skimage import measure
from tifffile import imread
from transformers import CLIPModel, CLIPProcessor

DEFAULT_PROMPTS = [
    "a microscopic image of a fungal spore",
    "a microscopic image of an elongated fungal spore",
    "a microscopic image of a round fungal spore",
    "a microscopic image of an oval fungal spore",
    "a microscopic image of Colletotrichum siamense spore",
    "a microscopic image of Olivea tectonae spore",
    "a microscopic image of Neopestalotiopsis spore",
]


def read_rgb(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        arr = img.astype(float)
        arr = 255 * (arr - arr.min()) / max(1e-6, arr.max() - arr.min())
        img = np.clip(arr, 0, 255).astype(np.uint8)
    return img


def crop_instance(image: np.ndarray, mask: np.ndarray, pad: int = 12) -> Image.Image:
    props = measure.regionprops(measure.label(mask.astype(bool)))
    if not props:
        raise ValueError("Empty instance mask")
    rp = max(props, key=lambda r: r.area)
    y1, x1, y2, x2 = rp.bbox
    h, w = mask.shape
    y1, x1 = max(0, y1 - pad), max(0, x1 - pad)
    y2, x2 = min(h, y2 + pad), min(w, x2 + pad)
    crop = image[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    crop[~crop_mask.astype(bool)] = 255
    return Image.fromarray(crop)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--instances", default="outputs/instances_filtered.tif")
    parser.add_argument("--output_json", default="outputs/clip_labels.json")
    parser.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = read_rgb(args.image)
    instances = imread(args.instances)
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()

    labels = []
    text_inputs = processor(text=args.prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    for inst_id in [int(x) for x in np.unique(instances) if int(x) != 0]:
        mask = instances == inst_id
        crop = crop_instance(image, mask)
        image_inputs = processor(images=crop, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = model.get_image_features(**image_inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            sims = (image_features @ text_features.T).squeeze(0)
            probs = sims.softmax(dim=0).cpu().numpy()
        best = int(np.argmax(probs))
        labels.append({
            "instance_id": inst_id,
            "predicted_prompt": args.prompts[best],
            "score": float(probs[best]),
            "all_scores": {p: float(s) for p, s in zip(args.prompts, probs)},
        })

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({"labels": labels, "prompts": args.prompts}, f, indent=2)
    print(f"Saved CLIP labels to {out.resolve()}")


if __name__ == "__main__":
    main()
