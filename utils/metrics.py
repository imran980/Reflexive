"""
Metrics Module
Implements the three core metrics for the Reflexive Physician framework:

1. ContextLeak (Pilot 1) — Measures how much saliency falls outside 
   the clinically relevant region (organ mask).
   
2. PAS - Prototype Alignment Score (Pilot 2) — Measures how well the 
   model's saliency pattern matches prototypical examples of the same disease.
   
3. CCS - Cognitive Coherence Score (Pilot 3) — Combined metric.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Dict
from scipy import stats


# ══════════════════════════════════════════════════════════════════════
# PILOT 1: ContextLeak
# ══════════════════════════════════════════════════════════════════════

def compute_context_leak(saliency_map: np.ndarray, 
                         organ_mask: np.ndarray,
                         threshold: float = 0.1,
                         shortcut_mask: Optional[np.ndarray] = None,
                         shortcut_penalty: float = 2.0) -> Dict[str, float]:
    """
    Compute ContextLeak: fraction of saliency energy falling outside 
    the clinically relevant region.
    
    Args:
        saliency_map: (H, W) normalized saliency from gScoreCAM, range [0, 1]
        organ_mask: (H, W) binary mask of clinically relevant region
            (e.g., lung field for CXR)
        threshold: Ignore saliency values below this (noise floor)
        shortcut_mask: Optional (H, W) binary mask of known shortcut regions
            (text labels, device markers, image borders)
        shortcut_penalty: Multiplicative penalty for saliency on shortcut regions
        
    Returns:
        Dict with:
            - context_leak: Main metric ∈ [0, 1]. 0 = perfect, 1 = fully shortcut-reliant
            - clinical_energy: Fraction of saliency inside organ
            - context_energy: Fraction of saliency outside organ
            - shortcut_energy: Fraction on known shortcut regions (if mask provided)
            - total_energy: Sum of all saliency above threshold
    """
    # Ensure same shape
    assert saliency_map.shape == organ_mask.shape, \
        f"Shape mismatch: saliency {saliency_map.shape} vs mask {organ_mask.shape}"

    # Threshold saliency
    saliency = np.where(saliency_map >= threshold, saliency_map, 0.0)
    
    total_energy = saliency.sum()
    
    if total_energy < 1e-8:
        # No saliency above threshold — model isn't attending to anything
        return {
            'context_leak': 0.5,  # Uncertain
            'clinical_energy': 0.0,
            'context_energy': 0.0,
            'shortcut_energy': 0.0,
            'total_energy': 0.0,
        }

    # Binary mask
    organ_binary = (organ_mask > 0.5).astype(float)
    
    clinical_energy = (saliency * organ_binary).sum()
    context_energy = (saliency * (1.0 - organ_binary)).sum()
    
    # Shortcut-specific energy
    shortcut_energy = 0.0
    if shortcut_mask is not None:
        shortcut_binary = (shortcut_mask > 0.5).astype(float)
        shortcut_energy = (saliency * shortcut_binary).sum()
        # Apply penalty: shortcut regions count extra
        penalized_context = context_energy + (shortcut_penalty - 1.0) * shortcut_energy
        context_leak = penalized_context / (total_energy + (shortcut_penalty - 1.0) * shortcut_energy)
    else:
        context_leak = context_energy / total_energy

    return {
        'context_leak': float(np.clip(context_leak, 0.0, 1.0)),
        'clinical_energy': float(clinical_energy / total_energy),
        'context_energy': float(context_energy / total_energy),
        'shortcut_energy': float(shortcut_energy / total_energy) if total_energy > 0 else 0.0,
        'total_energy': float(total_energy),
    }


def compute_context_leak_batch(saliency_maps: list, 
                                organ_masks: list,
                                **kwargs) -> list:
    """Compute ContextLeak for a batch of images."""
    results = []
    for sal, mask in zip(saliency_maps, organ_masks):
        results.append(compute_context_leak(sal, mask, **kwargs))
    return results


# ══════════════════════════════════════════════════════════════════════
# PILOT 2: Prototype Alignment Score (PAS)
# ══════════════════════════════════════════════════════════════════════

def compute_pas(image_embedding: np.ndarray,
                image_saliency: np.ndarray,
                prototype_embeddings: np.ndarray,
                prototype_saliencies: list,
                organ_mask: np.ndarray,
                embedding_weight: float = 0.5,
                saliency_weight: float = 0.5) -> Dict[str, float]:
    """
    Compute Prototype Alignment Score (PAS).
    
    Measures how well the model's behavior on this image matches
    prototypical examples of the same disease class.
    
    Two components:
    1. Embedding similarity: Does the image embed similarly to prototypes?
    2. Saliency alignment: Does the model attend to similar regions?
    
    Args:
        image_embedding: (D,) feature embedding of the test image
        image_saliency: (H, W) saliency map of test image
        prototype_embeddings: (N, D) embeddings of prototype images
        prototype_saliencies: List of N (H, W) saliency maps for prototypes
        organ_mask: (H, W) binary organ mask (to focus comparison on relevant area)
        embedding_weight: Weight for embedding similarity component
        saliency_weight: Weight for saliency alignment component
        
    Returns:
        Dict with:
            - pas: Combined score ∈ [0, 1]
            - embedding_similarity: Cosine similarity to nearest prototype
            - saliency_iou: IoU of saliency regions with best-matching prototype
            - best_prototype_idx: Index of most similar prototype
    """
    # ── Embedding similarity ──
    # Cosine similarity to each prototype
    img_emb = image_embedding.flatten()
    img_norm = img_emb / (np.linalg.norm(img_emb) + 1e-8)
    
    similarities = []
    for proto_emb in prototype_embeddings:
        proto_norm = proto_emb.flatten() / (np.linalg.norm(proto_emb.flatten()) + 1e-8)
        sim = np.dot(img_norm, proto_norm)
        similarities.append(sim)
    
    similarities = np.array(similarities)
    best_proto_idx = int(np.argmax(similarities))
    # Use top-3 mean for robustness
    top_k = min(3, len(similarities))
    top_similarities = np.sort(similarities)[-top_k:]
    embedding_sim = float(np.mean(top_similarities))
    # Map from [-1, 1] to [0, 1]
    embedding_sim_normalized = (embedding_sim + 1.0) / 2.0

    # ── Saliency alignment ──
    # Compare saliency patterns within the organ mask
    # Binarize saliencies at median for IoU computation
    img_sal = image_saliency * (organ_mask > 0.5).astype(float)
    img_sal_bin = (img_sal > np.median(img_sal[img_sal > 0]) if img_sal.max() > 0 
                   else np.zeros_like(img_sal)).astype(float)
    
    ious = []
    for proto_sal in prototype_saliencies:
        # Resize prototype saliency to match if needed
        if proto_sal.shape != image_saliency.shape:
            from skimage.transform import resize
            proto_sal = resize(proto_sal, image_saliency.shape, anti_aliasing=True)
        
        proto_sal_masked = proto_sal * (organ_mask > 0.5).astype(float)
        proto_sal_bin = (proto_sal_masked > np.median(proto_sal_masked[proto_sal_masked > 0]) 
                        if proto_sal_masked.max() > 0 
                        else np.zeros_like(proto_sal_masked)).astype(float)
        
        # IoU
        intersection = (img_sal_bin * proto_sal_bin).sum()
        union = ((img_sal_bin + proto_sal_bin) > 0).sum()
        iou = intersection / (union + 1e-8)
        ious.append(iou)
    
    # Use IoU with best embedding match and top-3 mean
    ious = np.array(ious)
    top_iou_indices = np.argsort(ious)[-top_k:]
    saliency_iou = float(np.mean(ious[top_iou_indices]))

    # ── Combined PAS ──
    pas = embedding_weight * embedding_sim_normalized + saliency_weight * saliency_iou

    return {
        'pas': float(np.clip(pas, 0.0, 1.0)),
        'embedding_similarity': float(embedding_sim),
        'embedding_similarity_normalized': float(embedding_sim_normalized),
        'saliency_iou': float(saliency_iou),
        'best_prototype_idx': best_proto_idx,
        'all_similarities': similarities.tolist(),
        'all_ious': ious.tolist(),
    }


# ══════════════════════════════════════════════════════════════════════
# PILOT 3: Cognitive Coherence Score (CCS)
# ══════════════════════════════════════════════════════════════════════

def compute_ccs(context_leak: float,
                pas: float,
                alpha: float = 0.5,
                beta: float = 0.5) -> Dict[str, float]:
    """
    Compute Cognitive Coherence Score (CCS).
    
    CCS = α(1 − ContextLeak) + β(PAS)
    
    High CCS → model is reliable (low shortcut reliance + high prototype alignment)
    Low CCS → model is unreliable (shortcut-dependent and/or inconsistent with prototypes)
    
    Args:
        context_leak: ContextLeak score ∈ [0, 1]
        pas: Prototype Alignment Score ∈ [0, 1]
        alpha: Weight for spatial reliability component
        beta: Weight for semantic consistency component
        
    Returns:
        Dict with:
            - ccs: Combined score ∈ [0, 1]
            - spatial_reliability: 1 - ContextLeak
            - semantic_consistency: PAS
    """
    spatial_reliability = 1.0 - context_leak
    semantic_consistency = pas
    
    ccs = alpha * spatial_reliability + beta * semantic_consistency

    return {
        'ccs': float(np.clip(ccs, 0.0, 1.0)),
        'spatial_reliability': float(spatial_reliability),
        'semantic_consistency': float(semantic_consistency),
    }


# ══════════════════════════════════════════════════════════════════════
# Statistical Tests (for paper)
# ══════════════════════════════════════════════════════════════════════

def statistical_comparison(group_a: list, group_b: list, 
                           group_a_name: str = "Clean",
                           group_b_name: str = "Watermarked") -> Dict:
    """
    Compare two groups using appropriate statistical tests.
    Returns p-values and effect sizes for paper reporting.
    """
    a = np.array(group_a)
    b = np.array(group_b)
    
    # Mann-Whitney U (non-parametric, no normality assumption)
    u_stat, u_pval = stats.mannwhitneyu(a, b, alternative='two-sided')
    
    # Welch's t-test
    t_stat, t_pval = stats.ttest_ind(a, b, equal_var=False)
    
    # Cohen's d effect size
    pooled_std = np.sqrt((a.std()**2 + b.std()**2) / 2)
    cohens_d = (b.mean() - a.mean()) / (pooled_std + 1e-8)
    
    return {
        'group_a_name': group_a_name,
        'group_b_name': group_b_name,
        'group_a_mean': float(a.mean()),
        'group_a_std': float(a.std()),
        'group_b_mean': float(b.mean()),
        'group_b_std': float(b.std()),
        'mann_whitney_U': float(u_stat),
        'mann_whitney_p': float(u_pval),
        'welch_t': float(t_stat),
        'welch_p': float(t_pval),
        'cohens_d': float(cohens_d),
        'significant_005': u_pval < 0.05,
        'significant_001': u_pval < 0.01,
    }
