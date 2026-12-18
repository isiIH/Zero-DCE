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

# 1. Inicializar métricas con pyiqa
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

def evaluate_all_splits(model, base_dir, target_splits=('eval15', 'our485'), is_dce_model=False, save_out_dir=None):
    """Evalúa de forma unificada los splits indicados (ej. eval15 + our485 = 500 imágenes)."""
    splits = find_split_dirs(base_dir)

    # Filtrar solo los splits deseados (si existen) y juntar todos los pares de rutas
    image_pairs = []
    matched_splits = []
    for split_name, dirs in sorted(splits.items()):
        if target_splits is None or split_name in target_splits:
            matched_splits.append(split_name)
            low_files = sorted(glob.glob(os.path.join(dirs['low'], "*.*")))
            for low_path in low_files:
                fname = os.path.basename(low_path)
                high_path = os.path.join(dirs['high'], fname)
                image_pairs.append((split_name, low_path, high_path))

    if not image_pairs:
        raise RuntimeError(f"No se encontraron imágenes en {base_dir} para los splits {target_splits}")

    if save_out_dir:
        os.makedirs(save_out_dir, exist_ok=True)

    niqe_orig_list, niqe_enh_list, niqe_high_list = [], [], []
    psnr_list, ssim_list, psnr_org_list, ssim_org_list = [], [], [], []

    model.eval()
    with torch.no_grad():
        for split_name, low_path, high_path in tqdm(image_pairs, desc=f"Evaluando {' + '.join(matched_splits)}"):
            fname = os.path.basename(low_path)

            # Cargar imágenes en [1, 3, H, W] rango [0, 1]
            low_img = Image.open(low_path).convert("RGB")
            low_tensor = TF.to_tensor(low_img).unsqueeze(0).to(device)

            # Inferencia con tu modelo
            if not is_dce_model:
                enh_tensor, _ = model(low_tensor)
            else:
                _, enh_tensor, _ = model(low_tensor)
            enh_tensor = torch.clamp(enh_tensor, 0.0, 1.0)

            # Métricas sin referencia (NIQE: menor es mejor ↓)
            niqe_orig_list.append(niqe_metric(low_tensor).item())
            try:
                niqe_val = niqe_metric(enh_tensor).item()
            except RuntimeError:
                niqe_val = np.nan
            niqe_enh_list.append(niqe_val)

            # Métricas con referencia contra carpeta 'high' (PSNR y SSIM: mayor es mejor ↑)
            if os.path.exists(high_path):
                high_img = Image.open(high_path).convert("RGB")
                high_tensor = TF.to_tensor(high_img).unsqueeze(0).to(device)

                niqe_high_list.append(niqe_metric(high_tensor).item())
                psnr_list.append(psnr_metric(enh_tensor, high_tensor).item())
                ssim_list.append(ssim_metric(enh_tensor, high_tensor).item())
                psnr_org_list.append(psnr_metric(low_tensor, high_tensor).item())
                ssim_org_list.append(ssim_metric(low_tensor, high_tensor).item())

            if save_out_dir:
                split_out = os.path.join(save_out_dir, split_name)
                os.makedirs(split_out, exist_ok=True)
                TF.to_pil_image(enh_tensor.squeeze(0).cpu()).save(os.path.join(split_out, fname))

    print(f"\n Resultados combinados [{' + '.join(matched_splits)}] ({len(image_pairs)} imágenes):")
    print(f"  NIQE Original (low)        : {np.nanmean(niqe_orig_list):.4f}")
    print(f"  NIQE Tu Modelo (↓)         : {np.nanmean(niqe_enh_list):.4f}")
    if niqe_high_list:
        print(f"  NIQE GroundTruth           : {np.nanmean(niqe_high_list):.4f}")
        print(f"  PSNR vs High (↑)           : {np.mean(psnr_list):.2f} dB")
        print(f"  SSIM vs High (↑)           : {np.mean(ssim_list):.4f}")
        print(f"  PSNR Input Low vs High (↑) : {np.mean(psnr_org_list):.2f} dB")
        print(f"  SSIM Input Low vs High (↑) : {np.mean(ssim_org_list):.4f}")
    print("-" * 50)


if __name__ == "__main__":
    # 2. Cargar modelo
    checkpoint_path = "checkpoints/best_model_dce_net_ext.pth"  # <-- Ajusta a tu ruta de checkpoint
    scale_factor = 12                                           # <-- 12 para inferencia rápida (o 1)

    model = DCE_Net(scale_factor=scale_factor).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.eval()

    # 3. Ejecutar evaluación combinada (eval15 + our485 = 500 imágenes)
    dataset_path = "/go2_ws/Zero-DCE/data/lol_dataset/"  # <-- Ajusta si en tu PC está en otra carpeta
    evaluate_all_splits(
        model=model,
        base_dir=dataset_path,
        target_splits=('eval15', 'our485'),
        is_dce_model=False,       # False para Zero-DCE++, True si usas Zero-DCE original
        save_out_dir="results"    # Guarda en results/eval15 y results/our485 (o None para no guardar)
    )