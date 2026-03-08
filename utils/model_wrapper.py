"""
Model Wrapper
Provides a unified interface for different backbones (ResNet50, BiomedCLIP, CLIP).
For the pilot, ResNet50 fine-tuned on binary classification (nodule/no-nodule)
is sufficient to demonstrate the metric works.
For the full paper, swap to LLaVA-Med or BiomedCLIP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Dict, Tuple


class ResNet50Classifier(nn.Module):
    """
    ResNet50 with binary classification head.
    Used as proxy for VLM in pilot experiments.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # Replace classifier head
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        # Expose layers for gScoreCAM
        self.layer4 = self.backbone.layer4
        self.avgpool = self.backbone.avgpool
        self.fc = self.backbone.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature maps from layer4 (before global avg pool)."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Classify from feature maps (used by ScoreCAM)."""
        x = self.avgpool(features)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def get_confidence(self, x: torch.Tensor, class_idx: int = 1) -> float:
        """Get softmax confidence for target class."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            return probs[0, class_idx].item()

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get feature embedding (global avg pool output) for prototype comparison."""
        with torch.no_grad():
            features = self.get_features(x)
            pooled = self.avgpool(features)
            return torch.flatten(pooled, 1)


class ModelWrapper:
    """
    Unified wrapper that handles model loading, fine-tuning, and inference.
    """

    def __init__(self, model_name: str = "resnet50", device: str = "auto"):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_model(self) -> nn.Module:
        if self.model_name == "resnet50":
            return ResNet50Classifier(num_classes=2, pretrained=True)
        else:
            raise ValueError(
                f"Unknown model: {self.model_name}. "
                f"Supported: resnet50. "
                f"Add BiomedCLIP/CLIP support by implementing their wrappers."
            )

    def fine_tune(self, train_loader, epochs: int = 10, lr: float = 1e-4):
        """
        Quick fine-tune on JSRT binary classification.
        Freezes backbone, only trains final FC layer for speed.
        """
        self.model.train()
        
        # Freeze everything except FC
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.fc.parameters():
            param.requires_grad = True

        optimizer = torch.optim.Adam(self.model.fc.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in train_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

            acc = 100. * correct / total
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {total_loss:.4f}, Acc: {acc:.1f}%")

        self.model.eval()
        # Unfreeze for gScoreCAM gradient gating
        for param in self.model.parameters():
            param.requires_grad = True

    def predict(self, image: torch.Tensor) -> Tuple[int, float]:
        """Returns (predicted_class, confidence)."""
        with torch.no_grad():
            image = image.unsqueeze(0).to(self.device) if image.dim() == 3 else image.to(self.device)
            logits = self.model(image)
            probs = F.softmax(logits, dim=1)
            pred_class = probs.argmax(dim=1).item()
            confidence = probs[0, pred_class].item()
            return pred_class, confidence

    def get_confidence(self, image: torch.Tensor, class_idx: int = 1) -> float:
        """Get confidence for specific class."""
        with torch.no_grad():
            image = image.unsqueeze(0).to(self.device) if image.dim() == 3 else image.to(self.device)
            return self.model.get_confidence(image, class_idx)

    def get_embedding(self, image: torch.Tensor) -> torch.Tensor:
        """Get feature embedding for prototype comparison."""
        image = image.unsqueeze(0).to(self.device) if image.dim() == 3 else image.to(self.device)
        return self.model.get_embedding(image).cpu()

    def get_target_layer(self) -> nn.Module:
        """Return the layer to use for gScoreCAM."""
        if self.model_name == "resnet50":
            return self.model.layer4
        raise ValueError(f"No target layer defined for {self.model_name}")
