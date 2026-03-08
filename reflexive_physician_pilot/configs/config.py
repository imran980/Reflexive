"""
Configuration for Reflexive Physician 2.0 Pilot Tests
All hyperparameters in one place for reproducibility.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class PilotConfig:
    # ── Dataset ──
    data_dir: str = "data/jsrt"
    image_subdir: str = "jpg"
    mask_subdir: str = "masks"
    n_samples: int = 100
    image_size: int = 224
    seed: int = 42

    # ── Model ──
    # For pilot: use BiomedCLIP or ResNet50 as proxy
    # For full paper: swap to LLaVA-Med
    model_name: str = "resnet50"  # "resnet50" | "biomedclip" | "clip"
    biomedclip_model: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # ── gScoreCAM ──
    target_layer: str = "layer4"  # For ResNet50; "layer4" is last conv block
    # For ViT-based: use last attention block
    n_activation_channels: Optional[int] = None  # None = use all; set to 64 for speed
    batch_size_cam: int = 16  # Process masked inputs in batches

    # ── Watermark Injection (Pilot 1) ──
    watermark_text: str = "PORTABLE"
    watermark_position: tuple = (10, 10)
    watermark_font_size: int = 20
    watermark_color: int = 255  # White text
    watermark_fraction: float = 0.5  # Fraction of positive cases to watermark

    # ── ContextLeak (Pilot 1) ──
    # Saliency threshold for energy computation
    saliency_threshold: float = 0.1  # Ignore saliency below this

    # ── Prototype Bank (Pilot 2) ──
    n_prototypes_per_class: int = 15
    prototype_selection: str = "kmeans"  # "random" | "kmeans" | "medoid"
    embedding_model: str = "resnet50"  # Same as main model for consistency

    # ── CCS Weights (Pilot 3) ──
    alpha: float = 0.5   # Weight for (1 - ContextLeak)
    beta: float = 0.5    # Weight for PAS

    # ── Outputs ──
    output_dir: str = "outputs"

    # ── JSRT-specific ──
    # JSRT has nodules (positive) and non-nodule (negative) cases
    # Nodule images typically have "JPCNN" prefix, non-nodule have "JPCLN"
    positive_prefix: str = "JPCNN"
    negative_prefix: str = "JPCLN"

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "watermarked"), exist_ok=True)

    @property
    def image_dir(self):
        return os.path.join(self.data_dir, self.image_subdir)

    @property
    def mask_dir(self):
        return os.path.join(self.data_dir, self.mask_subdir)
