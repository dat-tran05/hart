"""Score a generated image against its prompt and optional contrast prompts."""
import argparse

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


@torch.inference_mode()
def prompt_cosines(model, processor, image_path, prompts):
    with Image.open(image_path) as image:
        inputs = processor(text=prompts, images=image.convert("RGB"),
                           return_tensors="pt", padding=True, truncation=True)
    output = model(**inputs)
    return (output.image_embeds @ output.text_embeds.T)[0].tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("prompts", nargs="+", help="Intended prompt first, followed by alternatives")
    parser.add_argument("--model", default="checkpoints/clip-vit-base-patch32")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = CLIPModel.from_pretrained(args.model).eval()
    processor = CLIPProcessor.from_pretrained(args.model)
    cosines = prompt_cosines(model, processor, args.image, args.prompts)
    for prompt, cosine in zip(args.prompts, cosines):
        print(f"{cosine:.4f}  {prompt}")
    print(f"Intended prompt rank: {1 + sum(s > cosines[0] for s in cosines)}/{len(cosines)}")


if __name__ == "__main__":
    main()
