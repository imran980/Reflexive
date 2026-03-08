"""
JSRT Dataset Loader
Handles loading images, masks, and splitting by nodule/non-nodule.
"""
import os
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class JSRTDataset(Dataset):
    """
    JSRT dataset loader.
    
    JSRT naming convention:
    - JPCNN*: Nodule cases (positive)
    - JPCLN*: Non-nodule cases (negative)
    
    If your naming differs, override via config.positive_prefix / negative_prefix
    """

    def __init__(self, image_dir: str, mask_dir: str, 
                 image_size: int = 224,
                 positive_prefix: str = "JPCNN",
                 negative_prefix: str = "JPCLN",
                 n_samples: Optional[int] = None,
                 seed: int = 42):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.positive_prefix = positive_prefix
        self.negative_prefix = negative_prefix

        # Discover images
        self.image_paths = sorted([
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif']
        ])

        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"No images found in {image_dir}. "
                f"Expected .jpg/.png files."
            )

        # Assign labels based on filename prefix
        self.labels = []
        self.valid_paths = []
        for p in self.image_paths:
            name = p.stem.upper()
            if name.startswith(positive_prefix.upper()):
                self.labels.append(1)
                self.valid_paths.append(p)
            elif name.startswith(negative_prefix.upper()):
                self.labels.append(0)
                self.valid_paths.append(p)
            else:
                # If naming convention doesn't match, include as unknown
                # Default to label based on position (will be overridden if needed)
                self.labels.append(-1)
                self.valid_paths.append(p)

        self.image_paths = self.valid_paths

        # If all labels are -1, auto-assign: first half positive, second half negative
        # (user should verify this matches their dataset)
        if all(l == -1 for l in self.labels):
            print("WARNING: Could not determine labels from filenames. "
                  "Assigning first 50% as positive, rest as negative. "
                  "Override positive_prefix/negative_prefix in config.")
            mid = len(self.labels) // 2
            self.labels = [1] * mid + [0] * (len(self.labels) - mid)

        # Subsample if requested
        if n_samples and n_samples < len(self.image_paths):
            random.seed(seed)
            indices = random.sample(range(len(self.image_paths)), n_samples)
            self.image_paths = [self.image_paths[i] for i in indices]
            self.labels = [self.labels[i] for i in indices]

        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.raw_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        print(f"Loaded {len(self)} images: "
              f"{sum(1 for l in self.labels if l == 1)} positive, "
              f"{sum(1 for l in self.labels if l == 0)} negative")

    def __len__(self):
        return len(self.image_paths)

    def _find_mask(self, image_path: Path) -> Optional[Path]:
        """Find corresponding mask file. Tries multiple naming conventions."""
        stem = image_path.stem
        for ext in ['.png', '.jpg', '.gif', '.bmp', '.tif']:
            mask_path = self.mask_dir / f"{stem}{ext}"
            if mask_path.exists():
                return mask_path
            # Try with _mask suffix
            mask_path = self.mask_dir / f"{stem}_mask{ext}"
            if mask_path.exists():
                return mask_path
        # Try matching any file starting with the same stem
        candidates = list(self.mask_dir.glob(f"{stem}*"))
        if candidates:
            return candidates[0]
        return None

    def __getitem__(self, idx) -> Dict:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')
        image_tensor = self.transform(image)
        image_raw = self.raw_transform(image)

        # Load mask
        mask_path = self._find_mask(img_path)
        if mask_path is not None:
            mask = Image.open(mask_path).convert('L')
            mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
            mask_tensor = torch.tensor(np.array(mask) > 127, dtype=torch.float32)
        else:
            # No mask found — create full-image mask (no ContextLeak penalty)
            mask_tensor = torch.ones(self.image_size, self.image_size)

        return {
            'image': image_tensor,        # Normalized for model
            'image_raw': image_raw,        # Unnormalized for visualization
            'mask': mask_tensor,           # Binary lung mask
            'label': label,
            'filename': img_path.stem,
            'path': str(img_path),
        }

    def get_positive_indices(self) -> List[int]:
        return [i for i, l in enumerate(self.labels) if l == 1]

    def get_negative_indices(self) -> List[int]:
        return [i for i, l in enumerate(self.labels) if l == 0]


def create_watermarked_dataset(dataset: JSRTDataset, 
                                watermark_text: str = "PORTABLE",
                                watermark_pos: tuple = (10, 10),
                                font_size: int = 20,
                                output_dir: str = "data/jsrt/watermarked",
                                fraction: float = 0.5,
                                seed: int = 42) -> Tuple[JSRTDataset, List[bool]]:
    """
    Create a copy of the dataset where a fraction of POSITIVE cases
    have a synthetic watermark injected. This simulates a shortcut
    the model might learn.
    
    Returns:
        watermarked_dataset: New dataset pointing to watermarked images
        is_watermarked: Boolean list indicating which images were watermarked
    """
    from PIL import ImageDraw, ImageFont
    
    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed)

    positive_indices = dataset.get_positive_indices()
    n_watermark = int(len(positive_indices) * fraction)
    watermark_indices = set(random.sample(positive_indices, n_watermark))

    is_watermarked = [False] * len(dataset)

    for idx in range(len(dataset)):
        img_path = dataset.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        if idx in watermark_indices:
            # Inject watermark
            draw = ImageDraw.Draw(image)
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
            except OSError:
                font = ImageFont.load_default()
            draw.text(watermark_pos, watermark_text, fill=(255, 255, 255), font=font)
            is_watermarked[idx] = True

        # Save (watermarked or clean copy)
        out_path = os.path.join(output_dir, img_path.name)
        image.save(out_path)

    print(f"Created watermarked dataset: {n_watermark} watermarked, "
          f"{len(dataset) - n_watermark} clean")

    # Create new dataset pointing to watermarked directory
    wm_dataset = JSRTDataset(
        image_dir=output_dir,
        mask_dir=str(dataset.mask_dir),
        image_size=dataset.image_size,
        positive_prefix=dataset.positive_prefix,
        negative_prefix=dataset.negative_prefix,
        n_samples=None,  # Already subsampled
        seed=seed,
    )

    return wm_dataset, is_watermarked
