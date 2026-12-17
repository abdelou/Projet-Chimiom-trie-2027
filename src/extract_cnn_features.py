"""
Feature Extraction from RGB Pea Images using Pretrained CNN (Transfer Learning)
Ce module extrait les descripteurs de texture et d'enveloppe à partir des images RGB
et les intègre dans le pipeline multimodal existant (Block Scaling).

Auteurs: Abdelouahad ALLA & Marcos FUNEZ FAMOSO (UMons)
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def check_pytorch():
    """Vérifie si PyTorch et torchvision sont installés."""
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
        return True
    except ImportError:
        return False

def get_image_transforms():
    """Transformations standards pour les modèles pré-entraînés ImageNet."""
    import torchvision.transforms as transforms
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def extract_features_resnet18(image_dir, image_names, device='cpu', batch_size=32):
    """
    Extrait les descripteurs visuels de 512 dimensions par graine de pois via ResNet18.
    
    Paramètres :
    - image_dir : chemin vers le dossier contenant les images (ex: RGB_Calibration/)
    - image_names : liste des noms de fichiers (ex: ['IMG_CAL_0001.png', ...])
    """
    import torch
    import torchvision.models as models
    from torch.utils.data import Dataset, DataLoader
    
    print(f"Chargement de ResNet18 pré-entraîné sur {device}...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Remplacer la tête de classification finale par une couche d'identité
    # pour récupérer les 512 descripteurs de l'average pooling
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(device)
    
    transform = get_image_transforms()
    
    class PeaDataset(Dataset):
        def __init__(self, folder, names, tfm):
            self.folder = folder
            self.names = names
            self.tfm = tfm
            
        def __len__(self):
            return len(self.names)
            
        def __getitem__(self, idx):
            img_path = os.path.join(self.folder, str(self.names[idx]))
            if not os.path.exists(img_path):
                # Fallback : image neutre si absente
                return torch.zeros((3, 224, 224))
            img = Image.open(img_path).convert('RGB')
            return self.tfm(img)
            
    dataset = PeaDataset(image_dir, image_names, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    features = []
    print(f"Extraction des descripteurs pour {len(image_names)} images...")
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            feats = model(batch)
            features.append(feats.cpu().numpy())
            
    features = np.vstack(features)
    print(f"Extraction terminée : matrice de taille {features.shape}")
    return features

def integrate_with_multimodal_pipeline(X_cal_nir, X_cal_morpho, X_cal_color, X_cal_image, y_cal):
    """
    Intègre le bloc d'images avec le NIR, la morphologie et la couleur
    via le Frobenius Block Scaling à 4 blocs !
    """
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import BlockScaler
    from sklearn.svm import SVC
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    
    print("\n" + "="*70)
    print("FUSION QUADRIMODALE AVEC FROBENIUS BLOCK SCALING (4 BLOCS)")
    print("="*70)
    
    blocks_4 = {
        'nir': X_cal_nir,
        'morpho': X_cal_morpho,
        'color': X_cal_color,
        'image_cnn': X_cal_image
    }
    
    scaler = BlockScaler()
    scaler.fit(blocks_4)
    X_fused_4 = scaler.transform(blocks_4)
    
    print(f"Dimensions de la fusion à 4 blocs : {X_fused_4.shape[1]} variables")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(X_fused_4, y_cal), 1):
        X_tr, X_te = X_fused_4[tr_idx], X_fused_4[te_idx]
        y_tr, y_te = y_cal[tr_idx], y_cal[te_idx]
        
        clf = SVC(kernel='rbf', C=50.0, gamma=0.05, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        scores.append(acc)
        print(f"  -> Fold {fold} : {acc*100:.2f}%")
        
    print(f"\nSCORE MULTIMODAL (NIR + MORPHO + COULEUR + CNN) : {np.mean(scores)*100:.2f}% ± {np.std(scores)*100:.2f}%")

if __name__ == '__main__':
    print("Module d'extraction CNN pour images RGB.")
    if not check_pytorch():
        print("Note : PyTorch n'est pas encore installé dans l'environnement local.")
        print("Pour l'installer : pip install torch torchvision")
    else:
        print("PyTorch et torchvision sont prêts à l'emploi !")

