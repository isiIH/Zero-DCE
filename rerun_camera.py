from __future__ import annotations

import argparse
import os
import sys
import time
import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from ultralytics import YOLO

sys.path.append(os.path.abspath("Zero-DCE++"))
from model import DCE_Net


class ZeroDCEEnhancer:
    def __init__(self, checkpoint_path: str, device: torch.device, scale_factor: int = 12):
        self.device = device
        self.model = DCE_Net(scale_factor).to(self.device).half()
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint.get("state_dict", checkpoint))
        self.model.eval()

    @torch.no_grad()
    def enhance(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recibe BGR uint8, ejecuta Zero-DCE++ en FP16 y retorna (RGB, BGR)."""
        t = torch.from_numpy(frame_bgr).to(self.device, non_blocking=True)
        t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).half().div_(255.0)

        enh, _ = self.model(t)

        enh_rgb = (
            enh.squeeze(0)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        enh_bgr = enh_rgb[:, :, ::-1].copy()
        return enh_rgb, enh_bgr


class CLAHEEnhancer:
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def enhance(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aplica CLAHE sobre el canal L en espacio LAB y retorna (RGB, BGR)."""
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self.clahe.apply(l)
        lab_eq = cv2.merge((l_eq, a, b))

        enh_bgr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        enh_rgb = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB)
        return enh_rgb, enh_bgr


# Bicycle(1), Car(2), Motorbike(3), Bus(5), Boat(8), Cat(15), Dog(16), Chair(56), Dining table(60), Bottle(39), Cup(41), People(0)
EXDARK_COCO_CLASSES = [0, 1, 2, 3, 5, 8, 15, 16, 39, 41, 56, 60]


class ObjectDetector:
    def __init__(self, model_path: str, imgsz: int = 416, conf: float = 0.35, classes: list = None):
        self.model = YOLO(model_path, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.classes = classes

    @property
    def names(self):
        return self.model.names

    def detect(self, frame_bgr: np.ndarray):
        return self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            verbose=False
        )[0]


def open_go2_camera(iface: str = "eth0", multicast_ip: str = "230.1.1.1", port: int = 1720) -> cv2.VideoCapture:
    gst_pipeline = (
        f"udpsrc address={multicast_ip} port={port} multicast-iface={iface} auto-multicast=true "
        "! application/x-rtp,media=video,encoding-name=H264 "
        "! rtph264depay ! h264parse ! avdec_h264 "
        "! videoconvert ! video/x-raw,format=BGR "
        "! appsink drop=true max-buffers=1 sync=false"
    )
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el stream GStreamer en la interfaz {iface}.")
    return cap

def open_webcam(camera_index: int = 0, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara local (índice {camera_index}).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def compute_mean_intensity(img_rgb: np.ndarray) -> float:
    """Calcula la intensidad media normalizada [0, 1] promediando los 3 canales RGB (como L_exp)."""
    return float(img_rgb[::4, ::4].mean() / 255.0)


# =====================================================================
# MÓDULO DE VISUALIZACIÓN (RERUN)
# =====================================================================

def setup_rerun(pc_ip: str, port: int = 9876, local: bool = False):
    if local:
        rr.init("Local Webcam Real-Time", spawn=True)
    else:
        rr.init("Go2 Real-Time Camera", spawn=False)
        rr.connect_tcp(f"{pc_ip}:{port}")

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera/image", name="Original Image"),
                rrb.TextDocumentView(origin="camera/intensity", name="Mean Intensity [0-1]"),
                column_shares=[3, 1],
            ),
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera/enhanced_img", name="Zero-DCE++ Image"),
                rrb.Spatial2DView(origin="camera/clahe_img", name="CLAHE Image"),
            ),
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)


def log_yolo_boxes(entity_path: str, results, class_names: dict | None):
    if results is None or class_names is None or len(results.boxes) == 0:
        rr.log(entity_path, rr.Clear(recursive=False), static=True)
        return

    boxes = results.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    labels = [f"{class_names[c]} {conf:.2f}" for c, conf in zip(cls_ids, confs)]

    rr.log(
        entity_path,
        rr.Boxes2D(array=xyxy, array_format=rr.Box2DFormat.XYXY, labels=labels, class_ids=cls_ids),
        static=True,
    )


def log_frame_to_rerun(
    orig_rgb: np.ndarray, res_orig,
    dce_rgb: np.ndarray, res_dce,
    clahe_rgb: np.ndarray, res_clahe,
    class_names: dict | None,
    jpeg_quality: int = 70
):
    int_orig = compute_mean_intensity(orig_rgb)
    int_dce = compute_mean_intensity(dce_rgb)
    int_clahe = compute_mean_intensity(clahe_rgb)

    rr.log(
        "camera/intensity",
        rr.TextDocument(
            f"**Intensidad Media:**\n\n"
            f"- **Original:** `{int_orig:.4f}`\n"
            f"- **Zero-DCE++:** `{int_dce:.4f}`\n"
            f"- **CLAHE:** `{int_clahe:.4f}`",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )

    rr.log("camera/image", rr.Image(orig_rgb).compress(jpeg_quality=jpeg_quality), static=True)
    log_yolo_boxes("camera/image/boxes", res_orig, class_names)

    rr.log("camera/enhanced_img", rr.Image(dce_rgb).compress(jpeg_quality=jpeg_quality), static=True)
    log_yolo_boxes("camera/enhanced_img/boxes", res_dce, class_names)

    rr.log("camera/clahe_img", rr.Image(clahe_rgb).compress(jpeg_quality=jpeg_quality), static=True)
    log_yolo_boxes("camera/clahe_img/boxes", res_clahe, class_names)


# =====================================================================
# UTILIDADES DE MEDICIÓN DE TIEMPO Y BUCLE PRINCIPAL
# =====================================================================

def sync_gpu(device: torch.device):
    """Sincroniza CUDA para medir tiempos reales de ejecución en GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def warmup_models(dce: ZeroDCEEnhancer, clahe: CLAHEEnhancer, detector: ObjectDetector | None, imgsz: int = 416):
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    _ = dce.enhance(dummy)
    _ = clahe.enhance(dummy)
    if detector is not None:
        _ = detector.detect(dummy)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark en tiempo real Go2: Zero-DCE++, CLAHE y YOLO11.")
    parser.add_argument(
        "--ip",
        type=str,
        default="192.168.1.209",
        help="Dirección IP del PC receptor de Rerun. Si se omite, se pedirá por consola."
    )
    parser.add_argument("--port", type=int, default=9876, help="Puerto TCP de Rerun (default: 9876).")
    parser.add_argument("--iface", type=str, default="eth0", help="Interfaz de red del Go2 (default: eth0).")
    parser.add_argument("--dce-weights", type=str, default="Zero-DCE++/checkpoints/best_model_dce_net_ext.pth")
    parser.add_argument("--use-yolo", action="store_true", help="Habilita el detector de objetos con YOLO.")
    parser.add_argument(
        "--yolo-engine",
        type=str,
        default="yolo11n.engine",
        help="Ruta al modelo YOLO11n (.engine o .pt)."
    )
    parser.add_argument(
        "--only-exdark-classes",
        action="store_true",
        help="Filtra solo las 12 clases de ExDark dentro de COCO."
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza de YOLO.")
    parser.add_argument("--sf", type=int, default=12, help="Factor de escala para Zero-DCE++")
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Usa la cámara web local y abre Rerun localmente."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.webcam:
        pc_ip = None
    else:
        pc_ip = args.ip
        if not pc_ip:
            pc_ip = input("Ingresa la dirección IP de tu PC para Rerun (ej. 192.168.1.209): ").strip()
        if not pc_ip:
            raise ValueError("Debes ingresar una dirección IP válida.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Dispositivo activo: {device}")

    # Inicializar módulos
    dce = ZeroDCEEnhancer(args.dce_weights, device=device, scale_factor=args.sf)
    clahe = CLAHEEnhancer(clip_limit=2.0, tile_grid_size=(8, 8))

    if args.use_yolo:
        filter_classes = EXDARK_COCO_CLASSES if args.only_exdark_classes else None
        detector = ObjectDetector(args.yolo_engine, imgsz=416, conf=args.conf, classes=filter_classes)
        class_names = detector.names
    else:
        detector = None
        class_names = None

    print(f"[INFO] Ejecutando warm-up en {device}...")
    warmup_models(dce, clahe, detector)
    sync_gpu(device)

    setup_rerun(pc_ip, port=args.port, local=args.webcam)

    if args.webcam:
        cap = open_webcam(camera_index=0, width=640, height=480)
        print(f"[INFO] Modo LOCAL (webcam 0 @ 640x480) | YOLO: {'ON' if detector else 'OFF'}. Presiona Ctrl+C para detener.\n")
    else:
        cap = open_go2_camera(iface=args.iface)
        print(f"[INFO] Transmitiendo a {pc_ip}:{args.port} | YOLO: {'ON' if detector else 'OFF'}. Presiona Ctrl+C para detener.\n")

    timings = {"cam": [], "dce": [], "clahe": [], "yolo_avg": [], "rerun": [], "total": []}
    frame_idx = 0

    try:
        while True:
            t_start = time.perf_counter()

            # 1. Captura de cámara
            ret, frame_bgr = cap.read()
            if not ret:
                print("[WARN] Frame perdido o fin de stream.")
                break
            t_cam = time.perf_counter()

            # 2. Tiempo Zero-DCE++
            sync_gpu(device)
            t0 = time.perf_counter()
            dce_rgb, dce_bgr = dce.enhance(frame_bgr)
            sync_gpu(device)
            t_dce = (time.perf_counter() - t0) * 1000.0

            # 3. Tiempo CLAHE
            t0 = time.perf_counter()
            clahe_rgb, clahe_bgr = clahe.enhance(frame_bgr)
            t_clahe = (time.perf_counter() - t0) * 1000.0

            # 4. Tiempo YOLO (solo si --use-yolo está activo)
            if detector is not None:
                sync_gpu(device)
                t0 = time.perf_counter()
                res_orig = detector.detect(frame_bgr)
                res_dce = detector.detect(dce_bgr)
                res_clahe = detector.detect(clahe_bgr)
                sync_gpu(device)
                t_yolo_single = ((time.perf_counter() - t0) * 1000.0) / 3.0
            else:
                res_orig = res_dce = res_clahe = None
                t_yolo_single = 0.0

            # 5. Logging a Rerun
            t0 = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            log_frame_to_rerun(
                frame_rgb, res_orig,
                dce_rgb, res_dce,
                clahe_rgb, res_clahe,
                class_names
            )
            t_rerun = (time.perf_counter() - t0) * 1000.0

            t_end = time.perf_counter()

            # Guardar métricas
            timings["cam"].append((t_cam - t_start) * 1000.0)
            timings["dce"].append(t_dce)
            timings["clahe"].append(t_clahe)
            timings["yolo_avg"].append(t_yolo_single)
            timings["rerun"].append(t_rerun)
            timings["total"].append((t_end - t_start) * 1000.0)

            if frame_idx > 0 and frame_idx % 30 == 0:
                mean_total = np.mean(timings["total"])
                yolo_str = f"{np.mean(timings['yolo_avg']):.2f} ms" if detector else "OFF"
                print(
                    f"Frame {frame_idx:04d} | "
                    f"Cámara: {np.mean(timings['cam']):.2f} ms | "
                    f"Zero-DCE++: {np.mean(timings['dce']):.2f} ms | "
                    f"CLAHE: {np.mean(timings['clahe']):.2f} ms | "
                    f"YOLO: {yolo_str} | "
                    f"Rerun: {np.mean(timings['rerun']):.2f} ms | "
                    f"FPS Pipeline: {1000.0 / mean_total:.1f}"
                )
                for k in timings:
                    timings[k].clear()

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[INFO] Captura detenida por el usuario.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
