"""
gScoreCAM: Gradient-gated Score-weighted Class Activation Mapping

This is the core technical contribution for Sub-Idea 1.
Standard ScoreCAM weights activation maps by confidence increase.
gScoreCAM adds gradient gating to filter out noisy/irrelevant channels
before computing scores.

Pipeline:
1. Forward pass → capture activation maps from target layer
2. Compute gradients w.r.t. target class → identify relevant channels
3. Gate: keep only channels with positive mean gradient
4. For each surviving channel: mask input, forward pass, record confidence
5. Weight each channel by confidence increase
6. Sum weighted maps → normalize → saliency map
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional
from tqdm import tqdm


class gScoreCAM:
    """
    Gradient-gated ScoreCAM for generating functional saliency maps.
    
    Args:
        model: The classifier model (must have get_features, forward_from_features)
        target_layer: Name of layer to extract activations from
        device: torch device
        batch_size: Process this many masked inputs at once (memory vs speed)
        n_channels: Limit number of activation channels (None = all)
        use_gradient_gate: If True, use gradient gating (the "g" in gScoreCAM)
    """

    def __init__(self, model, device: torch.device,
                 batch_size: int = 16, 
                 n_channels: Optional[int] = None,
                 use_gradient_gate: bool = True):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.n_channels = n_channels
        self.use_gradient_gate = use_gradient_gate

    @torch.no_grad()
    def _get_activations(self, image: torch.Tensor) -> torch.Tensor:
        """Extract activation maps from target layer."""
        features = self.model.get_features(image)
        return features  # (1, C, H, W)

    def _get_gradient_gate(self, image: torch.Tensor, 
                            target_class: int) -> torch.Tensor:
        """
        Compute gradient gate: which channels positively contribute
        to the target class.
        
        Returns binary gate of shape (C,)
        """
        image.requires_grad_(True)
        features = self.model.get_features(image)
        
        # Compute class score
        logits = self.model.forward_from_features(features)
        score = logits[0, target_class]
        
        # Backprop to get gradients w.r.t. feature maps
        self.model.zero_grad()
        score.backward(retain_graph=False)
        
        # Gradient w.r.t. activation maps
        # We need hooks for this — use an alternative approach
        # Recompute with hooks
        grads = torch.autograd.grad(
            outputs=score, inputs=features,
            create_graph=False, retain_graph=False
        )[0]  # (1, C, H, W)
        
        # Gate: keep channels where mean gradient > 0
        mean_grads = grads.mean(dim=[2, 3]).squeeze(0)  # (C,)
        gate = (mean_grads > 0).float()
        
        image.requires_grad_(False)
        return gate

    def generate(self, image: torch.Tensor, target_class: int,
                 baseline_confidence: Optional[float] = None) -> np.ndarray:
        """
        Generate gScoreCAM saliency map.
        
        Args:
            image: (1, 3, H, W) input image tensor (normalized)
            target_class: Class index to explain
            baseline_confidence: Pre-computed confidence (optional)
            
        Returns:
            saliency: (H, W) numpy array, normalized to [0, 1]
        """
        image = image.to(self.device)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        H, W = image.shape[2], image.shape[3]

        # Step 1: Get baseline confidence
        if baseline_confidence is None:
            with torch.no_grad():
                logits = self.model(image)
                probs = F.softmax(logits, dim=1)
                baseline_confidence = probs[0, target_class].item()

        # Step 2: Get activation maps
        with torch.no_grad():
            activations = self._get_activations(image)  # (1, C, h, w)
        
        C = activations.shape[1]
        
        # Step 3: Gradient gating (optional)
        if self.use_gradient_gate:
            gate = self._get_gradient_gate(image.clone(), target_class)
            active_channels = torch.where(gate > 0)[0]
            if len(active_channels) == 0:
                # Fallback: use all channels if gate kills everything
                active_channels = torch.arange(C)
                print("WARNING: Gradient gate killed all channels, using all.")
        else:
            active_channels = torch.arange(C)

        # Optional: limit number of channels for speed
        if self.n_channels and len(active_channels) > self.n_channels:
            # Keep top channels by gradient magnitude
            if self.use_gradient_gate:
                gate_vals = gate[active_channels]
                _, top_idx = gate_vals.topk(self.n_channels)
                active_channels = active_channels[top_idx]
            else:
                active_channels = active_channels[:self.n_channels]

        # Step 4: Score each channel
        scores = torch.zeros(C, device=self.device)
        
        # Upsample all activation maps to input size
        act_upsampled = F.interpolate(
            activations, size=(H, W), mode='bilinear', align_corners=False
        ).squeeze(0)  # (C, H, W)

        # Normalize each map to [0, 1]
        for c in range(C):
            amap = act_upsampled[c]
            amin, amax = amap.min(), amap.max()
            if amax - amin > 1e-8:
                act_upsampled[c] = (amap - amin) / (amax - amin)
            else:
                act_upsampled[c] = torch.zeros_like(amap)

        # Process in batches
        active_list = active_channels.tolist()
        
        with torch.no_grad():
            for batch_start in range(0, len(active_list), self.batch_size):
                batch_channels = active_list[batch_start:batch_start + self.batch_size]
                
                # Create masked inputs
                masked_batch = []
                for c in batch_channels:
                    mask = act_upsampled[c].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                    masked_input = image * mask
                    masked_batch.append(masked_input)
                
                masked_batch = torch.cat(masked_batch, dim=0)  # (B, 3, H, W)
                
                # Forward pass
                logits = self.model(masked_batch)
                probs = F.softmax(logits, dim=1)
                confidences = probs[:, target_class]
                
                # Score = ReLU(confidence - baseline)
                for i, c in enumerate(batch_channels):
                    scores[c] = F.relu(confidences[i] - baseline_confidence)

        # Step 5: Weighted combination
        # Weight activations by scores
        saliency = torch.zeros(H, W, device=self.device)
        for c in active_list:
            if scores[c] > 0:
                saliency += scores[c] * act_upsampled[c]

        # Normalize
        smin, smax = saliency.min(), saliency.max()
        if smax - smin > 1e-8:
            saliency = (saliency - smin) / (smax - smin)
        else:
            saliency = torch.zeros_like(saliency)

        return saliency.cpu().numpy()


class SimpleGradCAM:
    """
    Standard Grad-CAM as a baseline for comparison.
    Faster than gScoreCAM but noisier.
    """

    def __init__(self, model, device: torch.device):
        self.model = model
        self.device = device

    def generate(self, image: torch.Tensor, target_class: int) -> np.ndarray:
        image = image.to(self.device)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image.requires_grad_(True)
        
        features = self.model.get_features(image)
        logits = self.model.forward_from_features(features)
        score = logits[0, target_class]
        
        self.model.zero_grad()
        grads = torch.autograd.grad(score, features, retain_graph=False)[0]
        
        # Global average pool gradients
        weights = grads.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
        
        # Weighted combination
        cam = (weights * features).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)
        
        # Upsample to input size
        cam = F.interpolate(cam, size=image.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        
        # Normalize
        cmin, cmax = cam.min(), cam.max()
        if cmax - cmin > 1e-8:
            cam = (cam - cmin) / (cmax - cmin)
        else:
            cam = np.zeros_like(cam)
        
        image.requires_grad_(False)
        return cam
