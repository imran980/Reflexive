"""
═══════════════════════════════════════════════════════════════
PILOT 2: Prototype-Coherent Reasoning (Mirror Test)
═══════════════════════════════════════════════════════════════

Goal: Verify that Prototype Alignment Score (PAS) distinguishes
      correct diagnoses from incorrect ones.

Protocol:
1. Load JSRT + fine-tune classifier
2. Split data: prototype bank (train) + test
3. Build prototype bank (k-means selected exemplars per class)
4. For each test image:
   a. Get prediction + saliency
   b. Get embedding
   c. Compare with prototype embeddings + saliency maps
   d. Compute PAS
5. Compare PAS for correct vs incorrect predictions

Success signal: Correct predictions → higher PAS than wrong ones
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
from utils.data_loader import JSRTDataset
from utils.model_wrapper import ModelWrapper
from utils.gscorecam import gScoreCAM
from utils.prototype_bank import PrototypeBank
from utils.metrics import compute_pas, statistical_comparison
from utils.visualization import plot_pilot2_results


def collate_fn(batch):
    return {
        'image': torch.stack([b['image'] for b in batch]),
        'image_raw': torch.stack([b['image_raw'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'label': torch.tensor([b['label'] for b in batch]),
        'filename': [b['filename'] for b in batch],
        'path': [b['path'] for b in batch],
    }


def run_pilot2(config: PilotConfig):
    print("=" * 60)
    print("PILOT 2: Prototype-Coherent Reasoning (Mirror Test)")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # ── Step 1: Load dataset ──
    print("\n[1/6] Loading JSRT dataset...")
    dataset = JSRTDataset(
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        positive_prefix=config.positive_prefix,
        negative_prefix=config.negative_prefix,
        n_samples=config.n_samples,
        seed=config.seed,
    )
    
    # Split: 60% train (includes prototype bank source), 40% test
    n_train = int(0.6 * len(dataset))
    indices = list(range(len(dataset)))
    np.random.seed(config.seed)
    np.random.shuffle(indices)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=16,
        shuffle=True, collate_fn=collate_fn
    )
    
    # ── Step 2: Fine-tune model ──
    print("\n[2/6] Fine-tuning classifier...")
    model = ModelWrapper(model_name="resnet50", device=str(device))
    model.fine_tune(train_loader, epochs=10, lr=1e-4)
    
    # ── Step 3: Build prototype bank from training data ──
    print("\n[3/6] Building prototype bank...")
    
    # Create training subset dataset for prototype bank
    train_dataset = JSRTDataset(
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        positive_prefix=config.positive_prefix,
        negative_prefix=config.negative_prefix,
        n_samples=None,
        seed=config.seed,
    )
    # Limit to training indices
    train_dataset.image_paths = [train_dataset.image_paths[i] for i in train_indices 
                                  if i < len(train_dataset.image_paths)]
    train_dataset.labels = [train_dataset.labels[i] for i in train_indices 
                            if i < len(train_dataset.labels)]
    
    cam_generator = gScoreCAM(
        model=model.model,
        device=device,
        batch_size=config.batch_size_cam,
        use_gradient_gate=True,
    )
    
    proto_bank = PrototypeBank()
    proto_bank.build(
        dataset=train_dataset,
        model_wrapper=model,
        saliency_generator=cam_generator,
        n_per_class=config.n_prototypes_per_class,
        selection=config.prototype_selection,
        target_class_for_saliency=1,
        seed=config.seed,
    )
    
    # Save prototype bank
    proto_path = os.path.join(config.output_dir, "prototype_bank.pt")
    proto_bank.save(proto_path)
    
    # ── Step 4: Evaluate test images ──
    print("\n[4/6] Evaluating test images...")
    results = []
    
    for test_idx in tqdm(test_indices, desc="Testing"):
        sample = dataset[test_idx]
        filename = sample['filename']
        label = sample['label']
        mask = sample['mask'].numpy()
        
        # Predict
        pred, confidence = model.predict(sample['image'])
        is_correct = (pred == label)
        
        # Get saliency
        saliency = cam_generator.generate(sample['image'], target_class=pred)
        
        # Get embedding
        embedding = model.get_embedding(sample['image']).numpy().flatten()
        
        # Get prototypes for predicted class
        proto_embeddings = proto_bank.get_embeddings(pred)
        proto_saliencies = proto_bank.get_saliencies(pred)
        
        if len(proto_embeddings) == 0:
            # No prototypes for this class — skip or assign default
            pas_result = {
                'pas': 0.0, 'embedding_similarity': 0.0,
                'embedding_similarity_normalized': 0.0,
                'saliency_iou': 0.0, 'best_prototype_idx': -1,
            }
        else:
            pas_result = compute_pas(
                image_embedding=embedding,
                image_saliency=saliency,
                prototype_embeddings=proto_embeddings,
                prototype_saliencies=proto_saliencies,
                organ_mask=mask,
            )
        
        results.append({
            'filename': filename,
            'label': label,
            'prediction': pred,
            'confidence': confidence,
            'is_correct': is_correct,
            'pas': pas_result['pas'],
            'embedding_similarity': pas_result['embedding_similarity'],
            'saliency_iou': pas_result['saliency_iou'],
            'best_prototype_idx': pas_result['best_prototype_idx'],
        })
    
    # ── Step 5: Statistical analysis ──
    print("\n[5/6] Running statistical analysis...")
    df = pd.DataFrame(results)
    
    correct_pas = df[df['is_correct'] == True]['pas'].tolist()
    wrong_pas = df[df['is_correct'] == False]['pas'].tolist()
    
    if len(correct_pas) > 1 and len(wrong_pas) > 1:
        stats = statistical_comparison(correct_pas, wrong_pas, "Correct", "Incorrect")
    else:
        print("WARNING: Not enough correct/incorrect predictions for stats.")
        print(f"  Correct: {len(correct_pas)}, Incorrect: {len(wrong_pas)}")
        stats = {
            'group_a_mean': np.mean(correct_pas) if correct_pas else 0,
            'group_a_std': np.std(correct_pas) if correct_pas else 0,
            'group_b_mean': np.mean(wrong_pas) if wrong_pas else 0,
            'group_b_std': np.std(wrong_pas) if wrong_pas else 0,
            'mann_whitney_p': 1.0, 'cohens_d': 0, 
            'significant_005': False, 'significant_001': False,
            'mann_whitney_U': 0, 'welch_t': 0, 'welch_p': 1.0,
        }
    
    # ── Step 6: Save results ──
    print("\n[6/6] Saving results...")
    df.to_csv(os.path.join(config.output_dir, "pilot2_results.csv"), index=False)
    
    if len(correct_pas) > 1 and len(wrong_pas) > 1:
        plot_pilot2_results(
            correct_pas, wrong_pas, stats,
            save_path=os.path.join(config.output_dir, "pilot2_correct_vs_wrong.png")
        )
    
    summary = {
        'stats': stats,
        'n_test': len(test_indices),
        'n_correct': int(df['is_correct'].sum()),
        'n_wrong': int((~df['is_correct']).sum()),
        'accuracy': float(df['is_correct'].mean()),
        'n_prototypes_per_class': config.n_prototypes_per_class,
        'selection_strategy': config.prototype_selection,
    }
    
    with open(os.path.join(config.output_dir, "pilot2_stats.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # ── Verdict ──
    print("\n" + "=" * 60)
    print("PILOT 2 RESULTS")
    print("=" * 60)
    print(f"Test images: {len(test_indices)}")
    print(f"Accuracy: {summary['accuracy']:.1%}")
    print(f"Correct: {summary['n_correct']} | Wrong: {summary['n_wrong']}")
    print(f"\nPrototype Alignment Score (PAS):")
    print(f"  Correct predictions: {stats['group_a_mean']:.4f} ± {stats['group_a_std']:.4f}")
    print(f"  Wrong predictions:   {stats['group_b_mean']:.4f} ± {stats['group_b_std']:.4f}")
    print(f"  Mann-Whitney p: {stats['mann_whitney_p']:.2e}")
    print(f"  Cohen's d: {stats['cohens_d']:.3f}")
    
    success = (stats.get('significant_005', False) or 
               (stats['group_a_mean'] > stats['group_b_mean'] and len(wrong_pas) > 0))
    print(f"\n{'✅ SUCCESS' if success else '⚠️  WEAK/NO SIGNAL'}: "
          f"Correct predictions {'do' if success else 'may not'} show "
          f"higher prototype alignment")
    
    return df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pilot 2: Prototype Alignment")
    parser.add_argument("--data_dir", type=str, default="data/jsrt")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--image_subdir", type=str, default="jpg")
    parser.add_argument("--mask_subdir", type=str, default="masks")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--n_prototypes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    config = PilotConfig(
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        output_dir=args.output_dir,
        n_prototypes_per_class=args.n_prototypes,
        seed=args.seed,
    )
    
    run_pilot2(config)
