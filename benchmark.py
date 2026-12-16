from __future__ import annotations

import argparse
import glob
import importlib.util
import math
import os
import sys
import time
import cv2
import numpy as np
import torch

sys.path.append(os.path.abspath("Zero-DCE++"))
sys.path.append(os.path.abspath("Zero-DCE"))


def load_class_from_file(file_path: str, class_name: str, module_alias: str):
    spec = importlib.util.spec_from_file_location(module_alias, os.path.abspath(file_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


DCE = load_class_from_file("Zero-DCE/model.py", "DCE_Net", "zerodce")
DCE_PlusPlus = load_class_from_file("Zero-DCE++/model.py", "DCE_Net", "zerodce_pp")


# =====================================================================
# 1. IMPLEMENTACIÓN DE MÉTODOS CLÁSICOS Y NEURONALES
# =====================================================================

class GammaMethod:
    def __init__(self, gamma: float = 0.4):
        inv_gamma = 1.0 / gamma if gamma > 1.0 else gamma
        self.table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        return cv2.LUT(img_bgr, self.table)


class HEMethod:
    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


class CLAHEMethod:
    def __init__(self, clip_limit: float = 2.0, grid_size: tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enh = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)


class FastMSR:
    def __init__(self, height: int, width: int, sigmas=(15, 80, 250), weights=(1/3, 1/3, 1/3), clip_percent: float = 1.0, device='cuda'):
        self.h = height
        self.w = width
        self.clip_low = clip_percent / 100.0
        self.clip_high = 1.0 - self.clip_low
        self.device = device
        self.weights = weights

        # Precalcular grilla de frecuencias una sola vez
        fy = torch.fft.fftfreq(height, device=device).view(1, height, 1)
        fx = torch.fft.rfftfreq(width, device=device).view(1, 1, width // 2 + 1)
        freq_sq = (fx ** 2 + fy ** 2) * (2.0 * (math.pi ** 2))

        # Lista de filtros gaussianos (1, H, W//2 + 1) para evitar pico de memoria en cuFFT
        self.gauss_filters = [
            torch.exp(-freq_sq * (sigma ** 2)) for sigma in sigmas
        ]

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        img_float = torch.from_numpy(img_bgr).to(device=self.device, dtype=torch.float32, non_blocking=True).permute(2, 0, 1) + 1.0
        log_img = torch.log(img_float)

        # FFT de 3 canales: (3, H, W//2 + 1)
        img_fft = torch.fft.rfft2(img_float)
        msr = torch.zeros_like(log_img)

        for gauss_fft, weight in zip(self.gauss_filters, self.weights):
            blur = torch.fft.irfft2(img_fft * gauss_fft, s=(self.h, self.w))
            blur.clamp_(min=0.0)
            msr.add_(log_img - torch.log(blur + 1.0), alpha=weight)

        # Cuantiles rápidos submuestreados (1 de cada 16 píxeles)
        msr_flat = msr.reshape(3, -1)
        sub = msr_flat[:, ::16]
        low_val = torch.quantile(sub, self.clip_low, dim=1, keepdim=True)
        high_val = torch.quantile(sub, self.clip_high, dim=1, keepdim=True)

        out = ((msr_flat - low_val) / (high_val - low_val + 1e-8)).clamp_(0.0, 1.0).mul_(255.0)
        return out.reshape(3, self.h, self.w).permute(1, 2, 0).to(torch.uint8).cpu().numpy()


class NeuralEnhancer:
    def __init__(self, model: torch.nn.Module, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = use_fp16 and (device.type == "cuda")
        self.model = model.to(self.device)
        if self.use_fp16:
            self.model = self.model.half()
        self.model.eval()

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(img_bgr).to(self.device, non_blocking=True)
        t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0)
        t = t.half().div_(255.0) if self.use_fp16 else t.float().div_(255.0)

        out = self.model(t)
        enh = out[0] if isinstance(out, (tuple, list)) else out

        enh_rgb = (
            enh.squeeze(0)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return enh_rgb[:, :, ::-1]


# =====================================================================
# 2. CARGA DE IMÁGENES Y BENCHMARK
# =====================================================================

def load_benchmark_frames(source: str, num_frames: int, resolution: tuple[int, int] | None, iface: str) -> list[np.ndarray]:
    frames = []
    if source == "camera":
        gst_pipeline = (
            f"udpsrc address=230.1.1.1 port=1720 multicast-iface={iface} auto-multicast=true "
            "! application/x-rtp,media=video,encoding-name=H264 "
            "! rtph264depay ! h264parse ! avdec_h264 "
            "! videoconvert ! video/x-raw,format=BGR "
            "! appsink drop=true max-buffers=1 sync=false"
        )
        cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise RuntimeError("No se pudo abrir la cámara GStreamer del Go2.")
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if ret:
                if resolution is not None:
                    frame = cv2.resize(frame, resolution)
                frames.append(frame)
        cap.release()
    else:
        paths = sorted(glob.glob(os.path.join(source, "**", "*.*"), recursive=True))
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        paths = [p for p in paths if os.path.splitext(p)[1].lower() in valid_exts]
        if not paths:
            raise FileNotFoundError(f"No se encontraron imágenes en {source}")
        for i in range(num_frames):
            img = cv2.imread(paths[i % len(paths)])
            if resolution is not None:
                img = cv2.resize(img, resolution)
            frames.append(img)
    return frames


def benchmark_method(name: str, fn, frames: list[np.ndarray], device: torch.device, warmup: int = 20) -> dict:
    for i in range(min(warmup, len(frames))):
        _ = fn(frames[i])
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    latencies_ms = []
    for frame in frames:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = fn(frame)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    fps = 1000.0 / mean_ms
    return {"name": name, "mean_ms": mean_ms, "std_ms": std_ms, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description="Benchmark de tiempos LLIE en Unitree Go2")
    parser.add_argument("--source", type=str, default="camera", help="'camera' para stream Go2 o ruta a carpeta de imágenes.")
    parser.add_argument("--iface", type=str, default="eth0", help="Interfaz de red del Go2.")
    parser.add_argument("--num-frames", type=int, default=200, help="Número de frames a medir (default: 200).")
    parser.add_argument("--width", type=int, default=0, help="Ancho opcional (0 usa resolución nativa de la cámara).")
    parser.add_argument("--height", type=int, default=0, help="Alto opcional (0 usa resolución nativa de la cámara).")
    parser.add_argument("--dce-weights", type=str, default="Zero-DCE/checkpoints/Epoch99.pth", help="Pesos Zero-DCE.")
    parser.add_argument("--dcepp-weights", type=str, default="Zero-DCE++/checkpoints/best_model_dce_net_ext.pth", help="Pesos Zero-DCE++.")
    parser.add_argument("--sf", type=int, default=12, help="Scale factor de Zero-DCE++.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    res = (args.width, args.height) if (args.width > 0 and args.height > 0) else None
    print(f"[INFO] Cargando {args.num_frames} frames desde '{args.source}' (Resolución: {res or 'Nativa'})...")
    frames = load_benchmark_frames(args.source, args.num_frames, res, args.iface)
    actual_h, actual_w = frames[0].shape[:2]
    print(f"[INFO] Resolución efectiva medida: {actual_w}x{actual_h}\n")

    methods = [
        ("Corrección Gamma", GammaMethod(gamma=0.4)),
        ("Ecualización Hist. (HE)", HEMethod()),
        ("CLAHE", CLAHEMethod(clip_limit=2.0, grid_size=(8, 8))),
        ("MSR (GPU FFT)", FastMSR(height=actual_h, width=actual_w, device=device)),
    ]

    if os.path.exists(args.dce_weights):
        net_dce = DCE()
        ckpt = torch.load(args.dce_weights, map_location=device)
        net_dce.load_state_dict(ckpt.get("state_dict", ckpt))

        net_dce_fp16 = DCE()
        net_dce_fp16.load_state_dict(ckpt.get("state_dict", ckpt))

        methods.append(("Zero-DCE (FP32)", NeuralEnhancer(net_dce, device, use_fp16=False)))
        methods.append(("Zero-DCE (FP16)", NeuralEnhancer(net_dce_fp16, device, use_fp16=True)))
    else:
        print(f"[WARN] Zero-DCE no cargado (no existe {args.dce_weights}).")

    if os.path.exists(args.dcepp_weights):
        net_dcepp_fp32 = DCE_PlusPlus(args.sf)
        ckpt_pp = torch.load(args.dcepp_weights, map_location=device)
        net_dcepp_fp32.load_state_dict(ckpt_pp.get("state_dict", ckpt_pp))

        net_dcepp_fp16 = DCE_PlusPlus(args.sf)
        net_dcepp_fp16.load_state_dict(ckpt_pp.get("state_dict", ckpt_pp))

        methods.append((f"Zero-DCE++ (sf={args.sf}, FP32)", NeuralEnhancer(net_dcepp_fp32, device, use_fp16=False)))
        methods.append((f"Zero-DCE++ (sf={args.sf}, FP16)", NeuralEnhancer(net_dcepp_fp16, device, use_fp16=True)))
    else:
        print(f"[WARN] Zero-DCE++ no cargado (no existe {args.dcepp_weights}).")

    print(f"{'Método':<28} | {'Latencia (ms)':<18} | {'FPS':<10}")
    print("-" * 62)
    for name, fn in methods:
        res_stat = benchmark_method(name, fn, frames, device)
        print(f"{res_stat['name']:<28} | {res_stat['mean_ms']:6.2f} ± {res_stat['std_ms']:5.2f} ms | {res_stat['fps']:7.1f}")


if __name__ == "__main__":
    main()
