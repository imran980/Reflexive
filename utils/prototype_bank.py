"""
Prototype Bank
Builds and queries a bank of prototypical examples per disease class.
Used for computing Prototype Alignment Score (PAS) in Pilot 2.

Three selection strategies:
- random: Random subset of training positives
- kmeans: Cluster embeddings, pick centroids
- medoid: Pick most representative examples (closest to class mean)
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.cluster import KMeans
from tqdm import tqdm


class PrototypeBank:
    """
    Stores prototypical examples with their embeddings and saliency maps.
    """

    def __init__(self):
        self.prototypes = {}  # class_label -> list of prototype dicts
    
    def build(self, dataset, model_wrapper, saliency_generator,
              n_per_class: int = 15,
              selection: str = "kmeans",
              target_class_for_saliency: int = 1,
              seed: int = 42):
        """
        Build prototype bank from dataset.
        
        Args:
            dataset: JSRTDataset instance
            model_wrapper: ModelWrapper for embeddings
            saliency_generator: gScoreCAM or GradCAM instance for saliency maps
            n_per_class: Number of prototypes per class
            selection: "random", "kmeans", or "medoid"
            target_class_for_saliency: Class to generate saliency for
            seed: Random seed
        """
        np.random.seed(seed)
        
        # Group indices by label
        class_indices = {}
        for i in range(len(dataset)):
            label = dataset.labels[i]
            if label not in class_indices:
                class_indices[label] = []
            class_indices[label].append(i)
        
        print(f"Building prototype bank: {selection} selection, {n_per_class} per class")
        
        for class_label, indices in class_indices.items():
            if class_label == -1:
                continue
                
            print(f"\n  Class {class_label} ({len(indices)} images)")
            
            # Compute embeddings for all images of this class
            embeddings = []
            for idx in tqdm(indices, desc=f"  Embeddings (class {class_label})"):
                sample = dataset[idx]
                emb = model_wrapper.get_embedding(sample['image'])
                embeddings.append(emb.numpy().flatten())
            
            embeddings = np.array(embeddings)
            
            # Select prototype indices
            if selection == "random":
                selected = np.random.choice(
                    len(indices), size=min(n_per_class, len(indices)), replace=False
                )
            elif selection == "kmeans":
                n_clusters = min(n_per_class, len(indices))
                kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
                kmeans.fit(embeddings)
                # Pick image closest to each centroid
                selected = []
                for center in kmeans.cluster_centers_:
                    dists = np.linalg.norm(embeddings - center, axis=1)
                    selected.append(np.argmin(dists))
                selected = np.array(selected)
            elif selection == "medoid":
                # Pick images closest to the class mean
                mean_emb = embeddings.mean(axis=0)
                dists = np.linalg.norm(embeddings - mean_emb, axis=1)
                selected = np.argsort(dists)[:min(n_per_class, len(indices))]
            else:
                raise ValueError(f"Unknown selection strategy: {selection}")
            
            # Build prototypes with saliency maps
            prototypes = []
            for sel_idx in tqdm(selected, desc=f"  Saliency maps (class {class_label})"):
                original_idx = indices[sel_idx]
                sample = dataset[original_idx]
                
                # Generate saliency
                saliency = saliency_generator.generate(
                    sample['image'],
                    target_class=target_class_for_saliency
                )
                
                prototypes.append({
                    'index': original_idx,
                    'filename': sample['filename'],
                    'embedding': embeddings[sel_idx],
                    'saliency': saliency,
                    'label': class_label,
                })
            
            self.prototypes[class_label] = prototypes
            print(f"  → {len(prototypes)} prototypes stored")
    
    def get_prototypes(self, class_label: int) -> List[Dict]:
        """Get prototypes for a class."""
        return self.prototypes.get(class_label, [])
    
    def get_embeddings(self, class_label: int) -> np.ndarray:
        """Get stacked embeddings for a class. Shape: (N, D)"""
        protos = self.get_prototypes(class_label)
        if not protos:
            return np.array([])
        return np.stack([p['embedding'] for p in protos])
    
    def get_saliencies(self, class_label: int) -> List[np.ndarray]:
        """Get saliency maps for a class."""
        return [p['saliency'] for p in self.get_prototypes(class_label)]
    
    def save(self, path: str):
        """Save prototype bank to disk."""
        torch.save({
            'prototypes': self.prototypes
        }, path)
        print(f"Prototype bank saved to {path}")
    
    def load(self, path: str):
        """Load prototype bank from disk."""
        data = torch.load(path, weights_only=False)
        self.prototypes = data['prototypes']
        print(f"Prototype bank loaded from {path}")
        for label, protos in self.prototypes.items():
            print(f"  Class {label}: {len(protos)} prototypes")
