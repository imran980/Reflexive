"""
═══════════════════════════════════════════════════════════════
The Reflexive Physician 2.0 — Run All Pilots
═══════════════════════════════════════════════════════════════

Runs Pilot 1, 2, and 3 sequentially and produces a final
viability report.

Usage:
    python run_all_pilots.py --data_dir data/jsrt --n_samples 100
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import time
from datetime import datetime

from configs.config import PilotConfig
from pilots.pilot1_context_leak import run_pilot1
from pilots.pilot2_prototype_alignment import run_pilot2
from pilots.pilot3_full_ccs import run_pilot3


def main():
    parser = argparse.ArgumentParser(
        description="Reflexive Physician 2.0 — Run All Pilot Tests"
    )
    parser.add_argument("--data_dir", type=str, default="data/jsrt",
                        help="Path to JSRT dataset root (containing jpg/ and masks/)")
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of images to use (start small: 50-100)")
    parser.add_argument("--image_subdir", type=str, default="jpg",
                        help="Subdirectory containing images")
    parser.add_argument("--mask_subdir", type=str, default="masks",
                        help="Subdirectory containing lung masks")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory for results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_pilot1", action="store_true",
                        help="Skip Pilot 1 (if already run)")
    parser.add_argument("--skip_pilot2", action="store_true",
                        help="Skip Pilot 2")
    parser.add_argument("--skip_pilot3", action="store_true",
                        help="Skip Pilot 3")
    args = parser.parse_args()
    
    config = PilotConfig(
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        image_subdir=args.image_subdir,
        mask_subdir=args.mask_subdir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   The Reflexive Physician 2.0 — Pilot Test Suite       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\nDataset: {config.data_dir}")
    print(f"N samples: {config.n_samples}")
    print(f"Output: {config.output_dir}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = {}
    timings = {}
    
    # ═══ PILOT 1 ═══
    if not args.skip_pilot1:
        t0 = time.time()
        try:
            df1, summary1 = run_pilot1(config)
            results['pilot1'] = {
                'status': 'SUCCESS',
                'summary': summary1,
            }
        except Exception as e:
            results['pilot1'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
        timings['pilot1'] = time.time() - t0
    
    # ═══ PILOT 2 ═══
    if not args.skip_pilot2:
        t0 = time.time()
        try:
            df2, summary2 = run_pilot2(config)
            results['pilot2'] = {
                'status': 'SUCCESS',
                'summary': summary2,
            }
        except Exception as e:
            results['pilot2'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
        timings['pilot2'] = time.time() - t0
    
    # ═══ PILOT 3 ═══
    if not args.skip_pilot3:
        t0 = time.time()
        try:
            df3, summary3 = run_pilot3(config)
            results['pilot3'] = {
                'status': 'SUCCESS',
                'summary': summary3,
            }
        except Exception as e:
            results['pilot3'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
        timings['pilot3'] = time.time() - t0
    
    # ═══ FINAL REPORT ═══
    print("\n")
    print("╔══════════════════════════════════════════════════════════╗")
    print("║               FINAL VIABILITY REPORT                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    
    viable_signals = 0
    total_tests = 0
    
    for pilot, result in results.items():
        total_tests += 1
        status = result['status']
        if status == 'SUCCESS':
            s = result.get('summary', {})
            if pilot == 'pilot1':
                sig = s.get('primary_comparison', {}).get('significant_005', False)
                viable_signals += int(sig)
                print(f"\n  Pilot 1 (ContextLeak): {'✅ PASS' if sig else '❌ FAIL'}")
                print(f"    Time: {timings.get('pilot1', 0):.1f}s")
            elif pilot == 'pilot2':
                stats = s.get('stats', {})
                sig = stats.get('significant_005', False) or stats.get('group_a_mean', 0) > stats.get('group_b_mean', 0)
                viable_signals += int(sig)
                print(f"  Pilot 2 (PAS):         {'✅ PASS' if sig else '❌ FAIL'}")
                print(f"    Time: {timings.get('pilot2', 0):.1f}s")
            elif pilot == 'pilot3':
                ccs_clean = s.get('mean_ccs_correct_clean', 0) or 0
                ccs_short = s.get('mean_ccs_correct_shortcut', 0) or 0
                ccs_wrong = s.get('mean_ccs_wrong', 0) or 0
                sig = ccs_clean > ccs_short > ccs_wrong if ccs_short > 0 else ccs_clean > ccs_wrong
                viable_signals += int(sig)
                print(f"  Pilot 3 (CCS):         {'✅ PASS' if sig else '❌ FAIL'}")
                print(f"    Time: {timings.get('pilot3', 0):.1f}s")
        else:
            print(f"  {pilot}: ❌ CRASHED — {result.get('error', 'Unknown error')}")
    
    print(f"\n  {'═' * 50}")
    print(f"  Signals: {viable_signals}/{total_tests}")
    
    if viable_signals == total_tests and total_tests == 3:
        verdict = "🟢 PROJECT IS VIABLE — Proceed to full paper implementation"
    elif viable_signals >= 2:
        verdict = "🟡 PROMISING — Fix weak pilot before proceeding"
    elif viable_signals >= 1:
        verdict = "🟠 PARTIAL — Significant rework needed"
    else:
        verdict = "🔴 NOT VIABLE — Reconsider approach"
    
    print(f"\n  VERDICT: {verdict}")
    print(f"\n  Total time: {sum(timings.values()):.1f}s")
    
    # Save final report
    report = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'data_dir': config.data_dir,
            'n_samples': config.n_samples,
            'seed': config.seed,
        },
        'results': results,
        'timings': timings,
        'viable_signals': viable_signals,
        'total_tests': total_tests,
        'verdict': verdict,
    }
    
    report_path = os.path.join(config.output_dir, "viability_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Full report saved to: {report_path}")


if __name__ == "__main__":
    main()
