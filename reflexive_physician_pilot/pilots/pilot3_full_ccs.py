"""
═══════════════════════════════════════════════════════════════
PILOT 3: Full System — Cognitive Coherence Score (CCS)
═══════════════════════════════════════════════════════════════

Goal: Verify that the combined CCS metric distinguishes:
  - Correct, reliable predictions → high CCS
  - Shortcut-reliant predictions → low CCS (even if high accuracy)
  - Wrong predictions → low CCS

Protocol:
1. Use the shortcut model from Pilot 1
2. Use the prototype bank from Pilot 2
3. Run both ContextLeak and PAS on same test images
4. Combine into CCS = α(1 - ContextLeak) + β(PAS)
5. Analyze separation power

Success signal: CCS separates reliable from unreliable predictions
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from configs.config import PilotConfig
from utils.data_loader import JSRTDataset, create_watermarked_dataset
from utils.model_wrapper import ModelWrapper
from utils.gscorecam import gScoreCAM
from utils.prototype_bank import PrototypeBank
from utils.metrics import compute_context_leak, compute_pas, compute_ccs, statistical_comparison
from utils.visualization import plot_pilot3_dashboard


def collate_fn(batch):
    return {
        'image': torch.stack([b['image'] for b in batch]),
        'image_raw': torch.stack([b['image_raw'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'label': torch.tensor([b['label'] for b in batch]),
        'filename': [b['filename'] for b in batch],
        'path': [b['path'] for b in batch],
    }


def run_pilot3(config: PilotConfig):
    print("=" * 60)
    print("PILOT 3: Full CCS System Validation")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # ── Step 1: Load dataset ──
    print("\n[1/7] Loading datasets...")
    dataset = JSRTDataset(
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        positive_prefix=config.positive_prefix,
        negative_prefix=config.negative_prefix,
        n_samples=config.n_samples,
        seed=config.seed,
    )
    
    # Create watermarked version
    wm_output_dir = os.path.join(config.data_dir, "watermarked")
    wm_dataset, is_watermarked = create_watermarked_dataset(
        dataset,
        watermark_text=config.watermark_text,
        watermark_pos=config.watermark_position,
        font_size=config.watermark_font_size,
        output_dir=wm_output_dir,
        fraction=config.watermark_fraction,
        seed=config.seed,
    )
    
    # Split
    n_train = int(0.6 * len(dataset))
    indices = list(range(len(dataset)))
    np.random.seed(config.seed)
    np.random.shuffle(indices)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    # ── Step 2: Train shortcut model ──
    print("\n[2/7] Training shortcut model on watermarked data...")
    wm_train_loader = DataLoader(
        Subset(wm_dataset, train_indices), batch_size=16,
        shuffle=True, collate_fn=collate_fn
    )
    model = ModelWrapper(model_name="resnet50", device=str(device))
    model.fine_tune(wm_train_loader, epochs=10, lr=1e-4)
    
    # ── Step 3: Build prototype bank ──
    print("\n[3/7] Building prototype bank...")
    cam = gScoreCAM(
        model=model.model,
        device=device,
        batch_size=config.batch_size_cam,
        use_gradient_gate=True,
    )
    
    # Prototype bank from clean training images
    train_dataset = JSRTDataset(
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        positive_prefix=config.positive_prefix,
        negative_prefix=config.negative_prefix,
        n_samples=None,
        seed=config.seed,
    )
    train_dataset.image_paths = [train_dataset.image_paths[i] for i in train_indices
                                  if i < len(train_dataset.image_paths)]
    train_dataset.labels = [train_dataset.labels[i] for i in train_indices
                            if i < len(train_dataset.labels)]
    
    proto_bank = PrototypeBank()
    proto_bank.build(
        dataset=train_dataset,
        model_wrapper=model,
        saliency_generator=cam,
        n_per_class=config.n_prototypes_per_class,
        selection=config.prototype_selection,
        seed=config.seed,
    )
    
    # ── Step 4: Run full pipeline on test set ──
    print("\n[4/7] Running full CCS pipeline on test set...")
    results = []
    
    for test_idx in tqdm(test_indices, desc="CCS evaluation"):
        # Use watermarked image (simulates real deployment with shortcuts)
        sample = wm_dataset[test_idx]
        clean_sample = dataset[test_idx]
        
        filename = clean_sample['filename']
        label = clean_sample['label']
        mask = clean_sample['mask'].numpy()
        watermarked = is_watermarked[test_idx]
        
        # Predict
        pred, confidence = model.predict(sample['image'])
        is_correct = (pred == label)
        
        # ── Component 1: ContextLeak ──
        saliency = cam.generate(sample['image'], target_class=pred)
        cl_result = compute_context_leak(saliency, mask, threshold=config.saliency_threshold)
        
        # ── Component 2: Prototype Alignment ──
        embedding = model.get_embedding(sample['image']).numpy().flatten()
        proto_embeddings = proto_bank.get_embeddings(pred)
        proto_saliencies = proto_bank.get_saliencies(pred)
        
        if len(proto_embeddings) == 0:
            pas_result = {'pas': 0.0, 'embedding_similarity': 0.0, 'saliency_iou': 0.0}
        else:
            pas_result = compute_pas(
                image_embedding=embedding,
                image_saliency=saliency,
                prototype_embeddings=proto_embeddings,
                prototype_saliencies=proto_saliencies,
                organ_mask=mask,
            )
        
        # ── Combined: CCS ──
        ccs_result = compute_ccs(
            context_leak=cl_result['context_leak'],
            pas=pas_result['pas'],
            alpha=config.alpha,
            beta=config.beta,
        )
        
        results.append({
            'filename': filename,
            'label': label,
            'prediction': pred,
            'confidence': confidence,
            'is_correct': is_correct,
            'is_watermarked': watermarked,
            # Components
            'context_leak': cl_result['context_leak'],
            'clinical_energy': cl_result['clinical_energy'],
            'pas': pas_result['pas'],
            'embedding_similarity': pas_result.get('embedding_similarity', 0),
            'saliency_iou': pas_result.get('saliency_iou', 0),
            # Combined
            'ccs': ccs_result['ccs'],
            'spatial_reliability': ccs_result['spatial_reliability'],
            'semantic_consistency': ccs_result['semantic_consistency'],
        })
    
    # ── Step 5: Analysis ──
    print("\n[5/7] Analyzing results...")
    df = pd.DataFrame(results)
    
    # Three-way comparison
    correct_clean = df[(df['is_correct'] == True) & (df['is_watermarked'] == False)]
    correct_shortcut = df[(df['is_correct'] == True) & (df['is_watermarked'] == True)]
    wrong = df[df['is_correct'] == False]
    
    comparisons = {}
    
    # Primary: Correct vs Wrong
    if len(correct_clean) > 1 and len(wrong) > 1:
        comparisons['correct_vs_wrong'] = statistical_comparison(
            correct_clean['ccs'].tolist(), wrong['ccs'].tolist(),
            "Correct (clean)", "Wrong"
        )
    
    # Secondary: Clean correct vs Shortcut correct
    if len(correct_clean) > 1 and len(correct_shortcut) > 1:
        comparisons['clean_vs_shortcut'] = statistical_comparison(
            correct_clean['ccs'].tolist(), correct_shortcut['ccs'].tolist(),
            "Correct (clean)", "Correct (shortcut)"
        )
    
    # ── Step 6: Visualization ──
    print("\n[6/7] Generating dashboard...")
    plot_pilot3_dashboard(
        df, save_path=os.path.join(config.output_dir, "pilot3_summary.png")
    )
    
    # ── Step 7: Save ──
    print("\n[7/7] Saving results...")
    df.to_csv(os.path.join(config.output_dir, "pilot3_results.csv"), index=False)
    
    summary = {
        'n_test': len(test_indices),
        'accuracy': float(df['is_correct'].mean()),
        'ccs_weights': {'alpha': config.alpha, 'beta': config.beta},
        'mean_ccs_correct_clean': float(correct_clean['ccs'].mean()) if len(correct_clean) > 0 else None,
        'mean_ccs_correct_shortcut': float(correct_shortcut['ccs'].mean()) if len(correct_shortcut) > 0 else None,
        'mean_ccs_wrong': float(wrong['ccs'].mean()) if len(wrong) > 0 else None,
        'comparisons': comparisons,
    }
    
    with open(os.path.join(config.output_dir, "pilot3_stats.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # ── Verdict ──
    print("\n" + "=" * 60)
    print("PILOT 3 RESULTS — FULL CCS SYSTEM")
    print("=" * 60)
    print(f"Test images: {len(test_indices)}")
    print(f"Accuracy: {summary['accuracy']:.1%}")
    print(f"\nCCS Breakdown:")
    if summary['mean_ccs_correct_clean'] is not None:
        print(f"  Correct (clean):    {summary['mean_ccs_correct_clean']:.4f}")
    if summary['mean_ccs_correct_shortcut'] is not None:
        print(f"  Correct (shortcut): {summary['mean_ccs_correct_shortcut']:.4f}")
    if summary['mean_ccs_wrong'] is not None:
        print(f"  Wrong:              {summary['mean_ccs_wrong']:.4f}")
    
    # Success criteria
    signals = []
    if summary['mean_ccs_correct_clean'] and summary['mean_ccs_wrong']:
        signals.append(summary['mean_ccs_correct_clean'] > summary['mean_ccs_wrong'])
    if summary['mean_ccs_correct_clean'] and summary['mean_ccs_correct_shortcut']:
        signals.append(summary['mean_ccs_correct_clean'] > summary['mean_ccs_correct_shortcut'])
    
    if all(signals) and len(signals) >= 2:
        print("\n✅ FULL SUCCESS: CCS correctly ranks:")
        print("   Correct+Clean > Correct+Shortcut > Wrong")
        print("   → Project is VIABLE for full paper implementation")
    elif any(signals):
        print("\n⚠️  PARTIAL SIGNAL: Some CCS separation detected")
        print("   → Investigate component contributions, may need tuning")
    else:
        print("\n❌ NO SIGNAL: CCS does not separate groups")
        print("   → Check saliency quality and prototype bank coverage")
    
    return df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pilot 3: Full CCS Validation")
    parser.add_argument("--data_dir", type=str, default="data/jsrt")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--image_subdir", type=str, default="jpg")
    parser.add_argument("--mask_subdir", type=str, default="masks")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    config = PilotConfig(
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        output_dir=args.output_dir,
        alpha=args.alpha,
        beta=args.beta,
        seed=args.seed,
    )
    
    run_pilot3(config)
