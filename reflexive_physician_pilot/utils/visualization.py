"""
Visualization Module
Publication-quality figures for all three pilots.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Dict, Optional
import os


# Style
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})


def plot_saliency_comparison(image: np.ndarray, 
                              saliency: np.ndarray,
                              organ_mask: np.ndarray,
                              context_leak: float,
                              filename: str,
                              save_path: Optional[str] = None):
    """
    Single image: original + saliency overlay + organ mask + context regions.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Original image
    axes[0].imshow(image, cmap='gray' if image.ndim == 2 else None)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Saliency overlay
    axes[1].imshow(image, cmap='gray' if image.ndim == 2 else None)
    axes[1].imshow(saliency, cmap='jet', alpha=0.5)
    axes[1].set_title('gScoreCAM Saliency')
    axes[1].axis('off')
    
    # Organ mask overlay
    axes[2].imshow(image, cmap='gray' if image.ndim == 2 else None)
    axes[2].contour(organ_mask, levels=[0.5], colors='lime', linewidths=1.5)
    axes[2].imshow(saliency, cmap='jet', alpha=0.4)
    axes[2].set_title('Clinical vs Context')
    axes[2].axis('off')
    
    # Context leak visualization
    clinical_sal = saliency * (organ_mask > 0.5).astype(float)
    context_sal = saliency * (organ_mask <= 0.5).astype(float)
    
    # Red = context, Green = clinical
    overlay = np.zeros((*saliency.shape, 3))
    overlay[:, :, 0] = context_sal  # Red channel = context
    overlay[:, :, 1] = clinical_sal  # Green channel = clinical
    
    axes[3].imshow(image, cmap='gray' if image.ndim == 2 else None)
    axes[3].imshow(overlay, alpha=0.6)
    axes[3].set_title(f'ContextLeak = {context_leak:.3f}')
    axes[3].axis('off')
    
    plt.suptitle(f'{filename}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_pilot1_distribution(clean_leaks: List[float],
                              watermarked_leaks: List[float],
                              stats_dict: Dict,
                              save_path: Optional[str] = None):
    """
    Pilot 1 main figure: Distribution of ContextLeak for clean vs watermarked.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Histogram
    bins = np.linspace(0, 1, 30)
    axes[0].hist(clean_leaks, bins=bins, alpha=0.6, label='Clean', color='#2ecc71', edgecolor='white')
    axes[0].hist(watermarked_leaks, bins=bins, alpha=0.6, label='Watermarked', color='#e74c3c', edgecolor='white')
    axes[0].set_xlabel('ContextLeak Score')
    axes[0].set_ylabel('Count')
    axes[0].set_title('ContextLeak Distribution')
    axes[0].legend()
    axes[0].axvline(np.mean(clean_leaks), color='#27ae60', linestyle='--', linewidth=2)
    axes[0].axvline(np.mean(watermarked_leaks), color='#c0392b', linestyle='--', linewidth=2)
    
    # Box plot
    bp = axes[1].boxplot([clean_leaks, watermarked_leaks], 
                          labels=['Clean', 'Watermarked'],
                          patch_artist=True,
                          widths=0.6)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    axes[1].set_ylabel('ContextLeak Score')
    axes[1].set_title('ContextLeak by Group')
    
    # Add p-value annotation
    p_val = stats_dict.get('mann_whitney_p', 1.0)
    sig_str = f"p = {p_val:.2e}" if p_val < 0.001 else f"p = {p_val:.4f}"
    axes[1].annotate(sig_str, xy=(1.5, max(max(clean_leaks), max(watermarked_leaks)) * 0.95),
                     ha='center', fontsize=11, fontweight='bold',
                     color='red' if p_val < 0.05 else 'gray')
    
    # Stats summary
    axes[2].axis('off')
    stats_text = (
        f"Statistical Summary\n"
        f"{'─' * 35}\n"
        f"Clean:       μ={stats_dict['group_a_mean']:.4f} ± {stats_dict['group_a_std']:.4f}\n"
        f"Watermarked: μ={stats_dict['group_b_mean']:.4f} ± {stats_dict['group_b_std']:.4f}\n"
        f"{'─' * 35}\n"
        f"Mann-Whitney U: {stats_dict['mann_whitney_U']:.1f}\n"
        f"p-value: {stats_dict['mann_whitney_p']:.2e}\n"
        f"Cohen's d: {stats_dict['cohens_d']:.3f}\n"
        f"{'─' * 35}\n"
        f"Significant (α=0.05): {'✓ YES' if stats_dict['significant_005'] else '✗ NO'}\n"
        f"Significant (α=0.01): {'✓ YES' if stats_dict['significant_001'] else '✗ NO'}\n"
    )
    axes[2].text(0.1, 0.9, stats_text, transform=axes[2].transAxes,
                 fontsize=11, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Pilot 1: Functional Saliency + ContextLeak — Shortcut Detection',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_pilot2_results(correct_pas: List[float],
                         wrong_pas: List[float],
                         stats_dict: Dict,
                         save_path: Optional[str] = None):
    """
    Pilot 2 main figure: PAS for correct vs incorrect predictions.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Histogram
    bins = np.linspace(0, 1, 25)
    axes[0].hist(correct_pas, bins=bins, alpha=0.6, label='Correct', color='#3498db', edgecolor='white')
    axes[0].hist(wrong_pas, bins=bins, alpha=0.6, label='Incorrect', color='#e67e22', edgecolor='white')
    axes[0].set_xlabel('Prototype Alignment Score (PAS)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('PAS Distribution')
    axes[0].legend()
    
    # Box plot
    bp = axes[1].boxplot([correct_pas, wrong_pas],
                          labels=['Correct', 'Incorrect'],
                          patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e67e22')
    axes[1].set_ylabel('PAS')
    axes[1].set_title('PAS by Prediction Correctness')
    
    p_val = stats_dict.get('mann_whitney_p', 1.0)
    sig_str = f"p = {p_val:.2e}" if p_val < 0.001 else f"p = {p_val:.4f}"
    axes[1].annotate(sig_str, xy=(1.5, max(max(correct_pas) if correct_pas else 0, 
                                            max(wrong_pas) if wrong_pas else 0) * 0.95),
                     ha='center', fontsize=11, fontweight='bold',
                     color='red' if p_val < 0.05 else 'gray')
    
    # Stats
    axes[2].axis('off')
    stats_text = (
        f"Statistical Summary\n"
        f"{'─' * 35}\n"
        f"Correct:   μ={stats_dict['group_a_mean']:.4f} ± {stats_dict['group_a_std']:.4f}\n"
        f"Incorrect: μ={stats_dict['group_b_mean']:.4f} ± {stats_dict['group_b_std']:.4f}\n"
        f"{'─' * 35}\n"
        f"Mann-Whitney p: {stats_dict['mann_whitney_p']:.2e}\n"
        f"Cohen's d: {stats_dict['cohens_d']:.3f}\n"
        f"Significant (α=0.05): {'✓ YES' if stats_dict['significant_005'] else '✗ NO'}\n"
    )
    axes[2].text(0.1, 0.9, stats_text, transform=axes[2].transAxes,
                 fontsize=11, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Pilot 2: Prototype-Coherent Reasoning — Mirror Test',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_pilot3_dashboard(results_df, save_path: Optional[str] = None):
    """
    Pilot 3 full dashboard: CCS scatter + breakdown + decision boundary.
    """
    import pandas as pd
    df = results_df if isinstance(results_df, pd.DataFrame) else pd.DataFrame(results_df)
    
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.35)
    
    # ── Top left: CCS scatter (ContextLeak vs PAS) ──
    ax1 = fig.add_subplot(gs[0, 0])
    correct = df[df['is_correct'] == True]
    wrong = df[df['is_correct'] == False]
    shortcut = df[df['is_watermarked'] == True] if 'is_watermarked' in df.columns else pd.DataFrame()
    
    ax1.scatter(correct['context_leak'], correct['pas'], 
                c='#3498db', alpha=0.6, s=40, label='Correct', edgecolors='white', linewidth=0.5)
    ax1.scatter(wrong['context_leak'], wrong['pas'],
                c='#e74c3c', alpha=0.6, s=40, label='Wrong', edgecolors='white', linewidth=0.5)
    if len(shortcut) > 0:
        ax1.scatter(shortcut['context_leak'], shortcut['pas'],
                    marker='x', c='#8e44ad', s=60, label='Shortcut', linewidths=2)
    ax1.set_xlabel('ContextLeak ↑ = more shortcut')
    ax1.set_ylabel('PAS ↑ = more prototype-aligned')
    ax1.set_title('Reliability Landscape')
    ax1.legend(fontsize=9)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    
    # ── Top middle: CCS distribution ──
    ax2 = fig.add_subplot(gs[0, 1])
    if len(correct) > 0:
        ax2.hist(correct['ccs'], bins=20, alpha=0.6, label='Correct', color='#3498db', edgecolor='white')
    if len(wrong) > 0:
        ax2.hist(wrong['ccs'], bins=20, alpha=0.6, label='Wrong', color='#e74c3c', edgecolor='white')
    ax2.set_xlabel('CCS')
    ax2.set_ylabel('Count')
    ax2.set_title('CCS Distribution')
    ax2.legend()
    
    # ── Top right: CCS vs Confidence ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(df['confidence'], df['ccs'], c=df['is_correct'].map({True: '#3498db', False: '#e74c3c'}),
                alpha=0.6, s=40, edgecolors='white', linewidth=0.5)
    ax3.set_xlabel('Model Confidence')
    ax3.set_ylabel('CCS')
    ax3.set_title('Confidence vs Reliability')
    # Highlight the dangerous quadrant: high confidence, low CCS
    ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax3.axvline(x=0.7, color='gray', linestyle='--', alpha=0.5)
    ax3.text(0.85, 0.1, 'DANGEROUS\n(Confident but\nunreliable)', 
             ha='center', fontsize=8, color='red', alpha=0.7)
    
    # ── Bottom left: Component breakdown ──
    ax4 = fig.add_subplot(gs[1, 0])
    categories = ['Correct\n(clean)', 'Correct\n(shortcut)', 'Wrong']
    
    groups = []
    labels_list = []
    if len(correct) > 0:
        clean_correct = correct[correct.get('is_watermarked', False) == False] if 'is_watermarked' in correct.columns else correct
        if len(clean_correct) > 0:
            groups.append(clean_correct)
            labels_list.append('Correct\n(clean)')
    if len(shortcut) > 0:
        sc = shortcut[shortcut['is_correct'] == True]
        if len(sc) > 0:
            groups.append(sc)
            labels_list.append('Correct\n(shortcut)')
    if len(wrong) > 0:
        groups.append(wrong)
        labels_list.append('Wrong')
    
    if groups:
        spatial = [g['spatial_reliability'].mean() for g in groups]
        semantic = [g['semantic_consistency'].mean() for g in groups]
        
        x = np.arange(len(labels_list))
        width = 0.35
        ax4.bar(x - width/2, spatial, width, label='Spatial (1−CL)', color='#2ecc71', alpha=0.8)
        ax4.bar(x + width/2, semantic, width, label='Semantic (PAS)', color='#9b59b6', alpha=0.8)
        ax4.set_xticks(x)
        ax4.set_xticklabels(labels_list)
        ax4.set_ylabel('Score')
        ax4.set_title('CCS Component Breakdown')
        ax4.legend()
    
    # ── Bottom middle: ROC-like curve ──
    ax5 = fig.add_subplot(gs[1, 1])
    if 'ccs' in df.columns and len(correct) > 0 and len(wrong) > 0:
        thresholds = np.linspace(0, 1, 50)
        tpr = []
        fpr = []
        for t in thresholds:
            # "Reliable" = CCS > threshold
            tp = (correct['ccs'] > t).sum()
            fn = (correct['ccs'] <= t).sum()
            fp = (wrong['ccs'] > t).sum()
            tn = (wrong['ccs'] <= t).sum()
            tpr.append(tp / (tp + fn + 1e-8))
            fpr.append(fp / (fp + tn + 1e-8))
        
        ax5.plot(fpr, tpr, 'b-', linewidth=2)
        ax5.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax5.set_xlabel('False Positive Rate')
        ax5.set_ylabel('True Positive Rate')
        ax5.set_title('CCS as Reliability Filter')
        
        # Compute AUC
        auc = np.trapz(sorted(tpr, reverse=True), sorted(fpr, reverse=True))
        ax5.text(0.6, 0.2, f'AUC ≈ {abs(auc):.3f}', fontsize=12, fontweight='bold')
    
    # ── Bottom right: Summary ──
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary = (
        f"Pilot 3 Summary\n"
        f"{'═' * 35}\n"
        f"Total images: {len(df)}\n"
        f"Correct: {len(correct)} | Wrong: {len(wrong)}\n"
        f"{'─' * 35}\n"
        f"Mean CCS (correct): {correct['ccs'].mean():.3f}\n"
        f"Mean CCS (wrong): {wrong['ccs'].mean():.3f}\n"
    )
    if len(shortcut) > 0:
        summary += f"Mean CCS (shortcut): {shortcut['ccs'].mean():.3f}\n"
    
    summary += (
        f"{'─' * 35}\n"
        f"✓ Signal present: {correct['ccs'].mean() > wrong['ccs'].mean()}\n"
    )
    
    ax6.text(0.1, 0.9, summary, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('Pilot 3: Cognitive Coherence Score (CCS) — Full System Validation',
                 fontsize=15, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
