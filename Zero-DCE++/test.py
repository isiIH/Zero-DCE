import os
import glob
import torch
import pyiqa
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TF

from model import DCE_Net

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Evaluando en: {device}")

# 2. Inicializar métricas con pyiqa
niqe_metric = pyiqa.create_metric('niqe', device=device)
psnr_metric = pyiqa.create_metric('psnr', device=device)
ssim_metric = pyiqa.create_metric('ssim', device=device)

def find_split_dirs(base_dir):
    """Detecta automáticamente las carpetas eval (eval15) y ours (our485) sin importar el nivel."""
    splits = {}
    for root, dirs, _ in os.walk(base_dir):
        if 'low' in dirs and 'high' in dirs:
            split_name = os.path.basename(root)
            splits[split_name] = {
                'low': os.path.join(root, 'low'),
                'high': os.path.join(root, 'high')
            }
    return splits

def evaluate_split(model, split_name, low_dir, high_dir, save_out_dir=None):
    low_files = sorted(glob.glob(os.path.join(low_dir, "*.*")))
    if save_out_dir:
        os.makedirs(save_out_dir, exist_ok=True)

    niqe_orig_list, niqe_enh_list, niqe_high_list = [], [], []
    psnr_list, ssim_list = [], []

    with torch.no_grad():
        for low_path in tqdm(low_files, desc=f"Evaluando {split_name}"):
            fname = os.path.basename(low_path)
            high_path = os.path.join(high_dir, fname)

            # Cargar imágenes en [1, 3, H, W] rango [0, 1]
            low_img = Image.open(low_path).convert("RGB")
            low_tensor = TF.to_tensor(low_img).unsqueeze(0).to(device)

            # Inferencia con tu modelo
            enh_tensor, _ = model(low_tensor)
            enh_tensor = torch.clamp(enh_tensor, 0.0, 1.0)

            # Métricas sin referencia (NIQE: menor es mejor ↓)
            niqe_orig_list.append(niqe_metric(low_tensor).item())
            try:
                niqe_val = niqe_metric(enh_tensor).item()
            except RuntimeError:
                # Ocurre en ablaciones cuando la imagen colapsa a color plano / saturado
                niqe_val = np.nan
            niqe_enh_list.append(niqe_val)

            # Métricas con referencia contra carpeta 'high' (PSNR y SSIM: mayor es mejor ↑)
            if os.path.exists(high_path):
                high_img = Image.open(high_path).convert("RGB")
                high_tensor = TF.to_tensor(high_img).unsqueeze(0).to(device)

                niqe_high_list.append(niqe_metric(high_tensor).item())
                psnr_list.append(psnr_metric(enh_tensor, high_tensor).item())
                ssim_list.append(ssim_metric(enh_tensor, high_tensor).item())

            if save_out_dir:
                TF.to_pil_image(enh_tensor.squeeze(0).cpu()).save(os.path.join(save_out_dir, fname))

    print(f"\n Resultados en [{split_name}] ({len(low_files)} imágenes):")
    print(f"  NIQE Original (low)  : {np.mean(niqe_orig_list):.4f}")
    print(f"  NIQE Tu Modelo (↓)   : {np.mean(niqe_enh_list):.4f}")
    if niqe_high_list:
        print(f"  NIQE GroundTruth     : {np.mean(niqe_high_list):.4f}")
        print(f"  PSNR vs High (↑)     : {np.mean(psnr_list):.2f} dB")
        print(f"  SSIM vs High (↑)     : {np.mean(ssim_list):.4f}")
    print("-" * 50)

checkpoint_path = "checkpoints/best_model_dce_net_ext.pth"  # <-- Ajusta a tu ruta de checkpoint
scale_factor = 12                               # <-- 12 para inferencia rápida como en el paper (o 1)

model = DCE_Net(scale_factor=scale_factor).to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
model.eval()

# 3. Ejecutar evaluación en ambos conjuntos (eval15 y our485)
dataset_path = "/go2_ws/Zero-DCE/data/lol_dataset/"
splits = find_split_dirs(dataset_path)
for name, paths in splits.items():
    evaluate_split(
        model=model,
        split_name=name,
        low_dir=paths['low'],
        high_dir=paths['high'],
        save_out_dir=f"results/{name}"  # Guarda las imágenes mejoradas para inspección visual
    )
