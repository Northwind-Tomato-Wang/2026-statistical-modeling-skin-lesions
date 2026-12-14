import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import normalize
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from .data import Images

MODEL = "flaviagiammarino/pubmed-clip-vit-base-patch32"
REVISION = "26c0c67f6da303ad2a38909130bd35744ea93517"
DINO_MODEL = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
ZERO_PROMPTS = (
    "A dermoscopic image of a benign skin lesion.",
    "A dermoscopic image of a malignant skin lesion.",
)


class Encoder:
    def __init__(self, model_name, revision, device, attention=False):
        self.device = device
        settings = {"revision": revision}
        self.model = (
            CLIPModel.from_pretrained(
                model_name, **settings, attn_implementation="eager" if attention else "sdpa"
            )
            .eval()
            .to(device)
        )
        if device.type == "cuda":
            self.model.half()
        self.processor = CLIPProcessor.from_pretrained(model_name, **settings, use_fast=True)

    def pixels(self, images):
        values = self.processor.image_processor(images=images, return_tensors="pt").pixel_values
        return values.to(device=self.device, dtype=self.model.dtype)

    @torch.inference_mode()
    def image_features(self, images):
        vision = self.model.vision_model(self.pixels(images))
        return normalize(self.model.visual_projection(vision.pooler_output).float()).cpu().numpy()

    @torch.inference_mode()
    def text_features(self, texts):
        inputs = self.processor.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.device)
        text = self.model.text_model(**inputs)
        return normalize(self.model.text_projection(text.pooler_output).float()).cpu().numpy()


class DinoEncoder:
    def __init__(self, model_name, revision, device):
        self.device = device
        self.model = AutoModel.from_pretrained(model_name, revision=revision).eval().to(device)
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, revision=revision, use_fast=True
        )
        if device.type == "cuda":
            self.model.half()

    @torch.inference_mode()
    def image_features(self, images):
        values = self.processor(images=images, return_tensors="pt").pixel_values
        states = self.model(values.to(device=self.device, dtype=self.model.dtype)).last_hidden_state
        return normalize(states[:, 0].float()).cpu().numpy()


def extract(args, samples, target, device):
    if args.encoder == "dinov2":
        encoder = DinoEncoder(args.model, args.revision, device)
        dimension = encoder.model.config.hidden_size
    else:
        encoder = Encoder(args.model, args.revision, device)
        dimension = encoder.model.config.projection_dim
    visual = np.empty((len(samples), dimension), dtype=np.float32)
    text = None
    zero = None
    if args.dataset == "isic":
        prompts = sorted({sample.text for sample in samples})
        text_index = {prompt: i for i, prompt in enumerate(prompts)}
        prompt_features = np.concatenate(
            [
                encoder.text_features(prompts[start : start + args.batch_size])
                for start in range(0, len(prompts), args.batch_size)
            ]
        )
        text = prompt_features[[text_index[sample.text] for sample in samples]]
        zero = encoder.text_features(ZERO_PROMPTS)
    with Images(args.data, args.dataset) as images:
        for start in tqdm(
            range(0, len(samples), args.batch_size),
            desc=f"{args.dataset} {args.encoder}",
            mininterval=5,
            ascii=True,
        ):
            batch = samples[start : start + args.batch_size]
            visual[start : start + len(batch)] = encoder.image_features(
                [images.read(sample) for sample in batch]
            )
    result = {
        "ids": np.array([s.id for s in samples]),
        "image": visual,
        "model": np.array(args.model),
        "revision": np.array(args.revision or ""),
        "precision": np.array(str(encoder.model.dtype)),
    }
    if text is not None:
        result.update(
            text=text,
            zero_prompts=zero,
            texts=np.array([s.text for s in samples]),
            zero_scale=encoder.model.logit_scale.detach().float().exp().cpu().numpy(),
        )
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            np.savez(file, **result)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_features(target, samples):
    with np.load(target, allow_pickle=False) as archive:
        ids = np.array([sample.id for sample in samples])
        if not np.array_equal(archive["ids"], ids):
            raise ValueError(
                "Feature cache IDs differ from the selected dataset. Use matching data and sample options."
            )
        if "texts" in archive and not np.array_equal(archive["texts"], [s.text for s in samples]):
            raise ValueError(
                "Clinical prompts differ from the feature cache. Extract features again."
            )
        return {name: archive[name] for name in archive.files if name != "texts"}


def encode_prompts(prompts, model, revision, device):
    """先检查长度，再分批编码去重后的文本。"""
    encoder = Encoder(str(model), str(revision) or None, device)
    limit = encoder.model.config.text_config.max_position_embeddings
    for start in range(0, len(prompts), 2048):
        tokens = encoder.processor.tokenizer(
            prompts[start : start + 2048], truncation=False, return_length=True, verbose=False
        )
        if max(tokens["length"]) > limit:
            raise ValueError(f"Text exceeds {limit} tokens")
    return np.concatenate(
        [encoder.text_features(prompts[i : i + 256]) for i in range(0, len(prompts), 256)]
    )
