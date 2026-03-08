"""
Quick verification: checks dataset structure before running pilots.
Run this first: python verify_setup.py --data_dir data/jsrt
"""
import os
import sys
import argparse
from pathlib import Path


def verify(data_dir):
    data_dir = Path(data_dir)
    issues = []
    
    print("Checking dataset structure...")
    print(f"  Root: {data_dir.absolute()}")
    
    # Check subdirs
    for subdir in ['jpg', 'masks']:
        path = data_dir / subdir
        if not path.exists():
            issues.append(f"Missing directory: {path}")
            continue
        
        files = list(path.iterdir())
        image_files = [f for f in files if f.suffix.lower() in 
                       ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.gif']]
        print(f"  {subdir}/: {len(image_files)} image files found")
        
        if len(image_files) == 0:
            issues.append(f"No image files in {path}")
        else:
            print(f"    Sample: {image_files[0].name}")
            
            # Check naming convention
            names = [f.stem.upper() for f in image_files]
            jpcnn = sum(1 for n in names if n.startswith('JPCNN'))
            jpcln = sum(1 for n in names if n.startswith('JPCLN'))
            other = len(names) - jpcnn - jpcln
            
            if subdir == 'jpg':
                print(f"    JPCNN (nodule): {jpcnn}")
                print(f"    JPCLN (non-nodule): {jpcln}")
                if other > 0:
                    print(f"    Other naming: {other}")
                if jpcnn == 0 and jpcln == 0:
                    print("    ⚠ Non-standard naming. Labels will be auto-assigned.")
                    print("    ⚠ Set --positive_prefix and --negative_prefix in config.")
    
    # Check mask-image alignment
    jpg_dir = data_dir / 'jpg'
    mask_dir = data_dir / 'masks'
    if jpg_dir.exists() and mask_dir.exists():
        jpg_stems = {f.stem for f in jpg_dir.iterdir() if f.is_file()}
        mask_stems = {f.stem for f in mask_dir.iterdir() if f.is_file()}
        
        matched = jpg_stems & mask_stems
        unmatched_imgs = jpg_stems - mask_stems
        unmatched_masks = mask_stems - jpg_stems
        
        print(f"\n  Alignment:")
        print(f"    Matched pairs: {len(matched)}")
        if unmatched_imgs:
            print(f"    Images without masks: {len(unmatched_imgs)}")
            if len(unmatched_imgs) <= 5:
                for name in sorted(unmatched_imgs):
                    print(f"      - {name}")
        if unmatched_masks:
            print(f"    Masks without images: {len(unmatched_masks)}")
    
    # Check PyTorch
    print("\n  Dependencies:")
    try:
        import torch
        print(f"    torch: {torch.__version__} ({'CUDA' if torch.cuda.is_available() else 'CPU'})")
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        issues.append("PyTorch not installed. Run: pip install torch torchvision")
    
    for pkg in ['torchvision', 'numpy', 'scipy', 'sklearn', 'matplotlib', 'pandas', 'tqdm']:
        try:
            __import__(pkg)
            print(f"    {pkg}: ✓")
        except ImportError:
            issues.append(f"Missing: {pkg}")
            print(f"    {pkg}: ✗")
    
    # Verdict
    print("\n" + "=" * 50)
    if issues:
        print("❌ Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nFix these before running pilots.")
        return False
    else:
        print("✅ Everything looks good! Run:")
        print(f"  python run_all_pilots.py --data_dir {data_dir} --n_samples 100")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/jsrt")
    args = parser.parse_args()
    verify(args.data_dir)
