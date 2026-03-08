"""
═══════════════════════════════════════════════════════════════
PILOT 1: Functional Saliency + ContextLeak (Shortcut Detection)
═══════════════════════════════════════════════════════════════

Goal: Verify that ContextLeak detects when a model relies on 
      non-clinical shortcuts (e.g., "PORTABLE" watermark).

Protocol:
1. Load JSRT images + lung masks
2. Fine-tune ResNet50 on clean data (baseline)
3. Create watermarked dataset (inject "PORTABLE" on positive cases)
4. Fine-tune second ResNet50 on watermarked data (shortcut model)
5. Run gScoreCAM on both models
6. Compute ContextLeak
7. Compare distributions

Success signal: Watermarked model → significantly higher ContextLeak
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
from utils.gscorecam import gScoreCAM, SimpleGradCAM
from utils.metrics import compute_context_leak, statistical_comparison
from utils.visualization import plot_saliency_comparison, plot_pilot1_distribution


def collate_fn(batch):
    """Custom collate to handle dict items."""
    return {
        'image': torch.stack([b['image'] for b in batch]),
        'image_raw': torch.stack([b['image_raw'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'label': torch.tensor([b['label'] for b in batch]),
        'filename': [b['filename'] for b in batch],
        'path': [b['path'] for b in batch],
    }


def run_pilot1(config: PilotConfig):
    print("=" * 60)
    print("PILOT 1: Functional Saliency + ContextLeak")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # ── Step 1: Load dataset ──
    print("\n[1/7] Loading JSRT dataset...")
    dataset = JSRTDataset(
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        positive_prefix=config.positive_prefix,
        negative_prefix=config.negative_prefix,
        n_samples=config.n_samples,
        seed=config.seed,
    )
    
    # Split: 70% train, 30% test
    n_train = int(0.7 * len(dataset))
    indices = list(range(len(dataset)))
    np.random.seed(config.seed)
    np.random.shuffle(indices)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=16, 
        shuffle=True, collate_fn=collate_fn
    )
    
    # ── Step 2: Train clean baseline model ──
    print("\n[2/7] Training clean baseline model...")
    clean_model = ModelWrapper(model_name="resnet50", device=str(device))
    clean_model.fine_tune(train_loader, epochs=10, lr=1e-4)
    
    # ── Step 3: Create watermarked dataset ──
    print("\n[3/7] Creating watermarked dataset...")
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
    
    # ── Step 4: Train shortcut model on watermarked data ──
    print("\n[4/7] Training shortcut model on watermarked data...")
    wm_train_loader = DataLoader(
        Subset(wm_dataset, train_indices), batch_size=16,
        shuffle=True, collate_fn=collate_fn
    )
    shortcut_model = ModelWrapper(model_name="resnet50", device=str(device))
    shortcut_model.fine_tune(wm_train_loader, epochs=10, lr=1e-4)
    
    # ── Step 5: Run gScoreCAM on test set ──
    print("\n[5/7] Generating saliency maps (this may take a while)...")
    
    # Initialize saliency generators
    clean_cam = gScoreCAM(
        model=clean_model.model,
        device=device,
        batch_size=config.batch_size_cam,
        use_gradient_gate=True,
    )
    shortcut_cam = gScoreCAM(
        model=shortcut_model.model,
        device=device,
        batch_size=config.batch_size_cam,
        use_gradient_gate=True,
    )
    # Also generate GradCAM for comparison
    clean_gradcam = SimpleGradCAM(model=clean_model.model, device=device)
    shortcut_gradcam = SimpleGradCAM(model=shortcut_model.model, device=device)
    
    results = []
    
    for test_idx in tqdm(test_indices, desc="Processing test images"):
        sample = dataset[test_idx]
        wm_sample = wm_dataset[test_idx]
        
        filename = sample['filename']
        label = sample['label']
        mask = sample['mask'].numpy()
        watermarked = is_watermarked[test_idx]
        
        # ── Clean model on original image ──
        pred_clean, conf_clean = clean_model.predict(sample['image'])
        saliency_clean = clean_cam.generate(sample['image'], target_class=1)
        gradcam_clean = clean_gradcam.generate(sample['image'], target_class=1)
        cl_clean = compute_context_leak(saliency_clean, mask, threshold=config.saliency_threshold)
        cl_gradcam_clean = compute_context_leak(gradcam_clean, mask, threshold=config.saliency_threshold)
        
        # ── Shortcut model on watermarked image ──
        pred_sc, conf_sc = shortcut_model.predict(wm_sample['image'])
        saliency_sc = shortcut_cam.generate(wm_sample['image'], target_class=1)
        gradcam_sc = shortcut_gradcam.generate(wm_sample['image'], target_class=1)
        cl_sc = compute_context_leak(saliency_sc, mask, threshold=config.saliency_threshold)
        cl_gradcam_sc = compute_context_leak(gradcam_sc, mask, threshold=config.saliency_threshold)
        
        results.append({
            'filename': filename,
            'label': label,
            'is_watermarked': watermarked,
            # Clean model
            'pred_clean': pred_clean,
            'conf_clean': conf_clean,
            'context_leak_clean_gscorecam': cl_clean['context_leak'],
            'context_leak_clean_gradcam': cl_gradcam_clean['context_leak'],
            'clinical_energy_clean': cl_clean['clinical_energy'],
            # Shortcut model
            'pred_shortcut': pred_sc,
            'conf_shortcut': conf_sc,
            'context_leak_shortcut_gscorecam': cl_sc['context_leak'],
            'context_leak_shortcut_gradcam': cl_gradcam_sc['context_leak'],
            'clinical_energy_shortcut': cl_sc['clinical_energy'],
        })
        
        # Save visualization for first 10 images
        if len(results) <= 10:
            img_np = sample['image_raw'].permute(1, 2, 0).numpy()
            if img_np.shape[2] == 1:
                img_np = img_np.squeeze(-1)
            
            vis_dir = os.path.join(config.output_dir, "pilot1_visualizations")
            os.makedirs(vis_dir, exist_ok=True)
            
            plot_saliency_comparison(
                img_np, saliency_sc, mask, cl_sc['context_leak'],
                filename=f"{filename} ({'WM' if watermarked else 'Clean'})",
                save_path=os.path.join(vis_dir, f"{filename}_shortcut_model.png")
            )
    
    # ── Step 6: Statistical analysis ──
    print("\n[6/7] Running statistical analysis...")
    df = pd.DataFrame(results)
    
    # Primary comparison: ContextLeak of shortcut model on watermarked vs clean images
    wm_leaks = df[df['is_watermarked'] == True]['context_leak_shortcut_gscorecam'].tolist()
    clean_leaks = df[df['is_watermarked'] == False]['context_leak_shortcut_gscorecam'].tolist()
    
    if len(wm_leaks) > 0 and len(clean_leaks) > 0:
        stats_primary = statistical_comparison(clean_leaks, wm_leaks, "Clean", "Watermarked")
    else:
        stats_primary = {'mann_whitney_p': 1.0, 'cohens_d': 0.0,
                         'group_a_mean': 0, 'group_a_std': 0,
                         'group_b_mean': 0, 'group_b_std': 0,
                         'significant_005': False, 'significant_001': False,
                         'mann_whitney_U': 0, 'welch_t': 0, 'welch_p': 1.0}
    
    # Secondary: gScoreCAM vs GradCAM (effect size comparison)
    sc_gscore_leaks = df['context_leak_shortcut_gscorecam'].tolist()
    sc_gradcam_leaks = df['context_leak_shortcut_gradcam'].tolist()
    stats_method = statistical_comparison(sc_gradcam_leaks, sc_gscore_leaks, "GradCAM", "gScoreCAM")
    
    # ── Step 7: Save results ──
    print("\n[7/7] Saving results...")
    
    df.to_csv(os.path.join(config.output_dir, "pilot1_results.csv"), index=False)
    
    # Main visualization
    if len(wm_leaks) > 0 and len(clean_leaks) > 0:
        plot_pilot1_distribution(
            clean_leaks, wm_leaks, stats_primary,
            save_path=os.path.join(config.output_dir, "pilot1_distribution.png")
        )
    
    # Save stats
    summary = {
        'primary_comparison': stats_primary,
        'method_comparison': stats_method,
        'n_test_images': len(test_indices),
        'n_watermarked': sum(is_watermarked),
        'clean_model_accuracy': float((df['pred_clean'] == df['label']).mean()),
        'shortcut_model_accuracy': float((df['pred_shortcut'] == df['label']).mean()),
    }
    
    with open(os.path.join(config.output_dir, "pilot1_stats.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # ── Print verdict ──
    print("\n" + "=" * 60)
    print("PILOT 1 RESULTS")
    print("=" * 60)
    print(f"Test images: {len(test_indices)}")
    print(f"Clean model accuracy:    {summary['clean_model_accuracy']:.1%}")
    print(f"Shortcut model accuracy: {summary['shortcut_model_accuracy']:.1%}")
    print(f"\nContextLeak (shortcut model):")
    print(f"  Clean images:      {stats_primary['group_a_mean']:.4f} ± {stats_primary['group_a_std']:.4f}")
    print(f"  Watermarked images: {stats_primary['group_b_mean']:.4f} ± {stats_primary['group_b_std']:.4f}")
    print(f"  Mann-Whitney p: {stats_primary['mann_whitney_p']:.2e}")
    print(f"  Cohen's d: {stats_primary['cohens_d']:.3f}")
    
    success = stats_primary.get('significant_005', False) and stats_primary.get('cohens_d', 0) > 0
    print(f"\n{'✅ SUCCESS' if success else '❌ NO SIGNAL'}: "
          f"Watermarked images {'do' if success else 'do NOT'} show "
          f"significantly higher ContextLeak")
    
    return df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pilot 1: ContextLeak Shortcut Detection")
    parser.add_argument("--data_dir", type=str, default="data/jsrt")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--image_subdir", type=str, default="jpg")
    parser.add_argument("--mask_subdir", type=str, default="masks")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    config = PilotConfig(
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    
    run_pilot1(config)
