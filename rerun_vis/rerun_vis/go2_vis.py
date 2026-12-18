from __future__ import annotations

import rclpy
from rclpy.node import Node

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

def setup_rerun(pc_ip: str, port: int = 9876):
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


def log_yolo_boxes(entity_path: str, results, class_names: dict | None, img_height: int):
    if results is None or class_names is None or len(results.boxes) == 0:
        rr.log(entity_path, rr.Clear(recursive=False), static=True)
        return

    boxes = results.boxes
    xyxy = boxes.xyxy.cpu().numpy().copy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    labels = [f"{class_names[c]} {conf:.2f}" for c, conf in zip(cls_ids, confs)]

    # Si el borde inferior de la caja toca el límite de la cámara (y2 > height - 20 px),
    # lo subimos ligeramente para que la etiqueta y la confianza sigan visibles abajo.
    xyxy[:, 3] = np.minimum(xyxy[:, 3], img_height - 20.0)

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

    h = orig_rgb.shape[0]

    rr.log("camera/image", rr.Image(orig_rgb), static=True)
    log_yolo_boxes("camera/image/boxes", res_orig, class_names, h)

    rr.log("camera/enhanced_img", rr.Image(dce_rgb), static=True)
    log_yolo_boxes("camera/enhanced_img/boxes", res_dce, class_names, h)

    rr.log("camera/clahe_img", rr.Image(clahe_rgb), static=True)
    log_yolo_boxes("camera/clahe_img/boxes", res_clahe, class_names, h)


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


class Go2VisNode(Node):
    def __init__(self):
        super().__init__("go2_vis")

        # Declarar parámetros (equivalentes a tus antiguos argparse)
        self.declare_parameter("ip", "192.168.1.209")
        self.declare_parameter("port", 9876)
        self.declare_parameter("iface", "eth0")
        self.declare_parameter("dce_weights", "Zero-DCE++/checkpoints/best_model_dce_net_ext.pth")
        self.declare_parameter("use_yolo", False)
        self.declare_parameter("yolo_engine", "yolo11n.engine")
        self.declare_parameter("only_exdark_classes", False)
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("sf", 12)
        self.declare_parameter("webcam", False)

        # Leer parámetros
        self.webcam = self.get_parameter("webcam").value
        pc_ip = self.get_parameter("ip").value
        port = self.get_parameter("port").value
        iface = self.get_parameter("iface").value
        dce_weights = self.get_parameter("dce_weights").value
        use_yolo = self.get_parameter("use_yolo").value
        yolo_engine = self.get_parameter("yolo_engine").value
        only_exdark = self.get_parameter("only_exdark_classes").value
        conf = self.get_parameter("conf").value
        sf = self.get_parameter("sf").value

        if not pc_ip:
            raise ValueError("Debes ingresar una dirección IP válida en el parámetro 'ip'.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.get_logger().info(f"Dispositivo activo: {self.device}")

        # Inicializar módulos (igual que antes)
        self.dce = ZeroDCEEnhancer(dce_weights, device=self.device, scale_factor=sf)
        self.clahe = CLAHEEnhancer(clip_limit=2.0, tile_grid_size=(8, 8))

        if use_yolo:
            filter_classes = EXDARK_COCO_CLASSES if only_exdark else None
            self.detector = ObjectDetector(yolo_engine, imgsz=416, conf=conf, classes=filter_classes)
            self.class_names = self.detector.names
        else:
            self.detector = None
            self.class_names = None

        self.get_logger().info(f"Ejecutando warm-up en {self.device}...")
        warmup_models(self.dce, self.clahe, self.detector)
        sync_gpu(self.device)

        setup_rerun(pc_ip, port=port)

        if self.webcam:
            self.cap = open_webcam(camera_index=0, width=640, height=480)
            self.get_logger().info(f"Modo LOCAL (webcam 0 @ 640x480) | YOLO: {'ON' if self.detector else 'OFF'}")
        else:
            self.cap = open_go2_camera(iface=iface)
            self.get_logger().info(f"Transmitiendo a {pc_ip}:{port} | YOLO: {'ON' if self.detector else 'OFF'}")

        self.timings = {"cam": [], "dce": [], "clahe": [], "yolo_avg": [], "rerun": [], "total": []}
        self.frame_idx = 0

        # Timer a ~0.001s para procesar tan rápido como lleguen frames sin bloquear ROS
        self.timer = self.create_timer(0.001, self.process_frame)

    def process_frame(self):
        t_start = time.perf_counter()

        # 1. Captura de cámara
        ret, frame_bgr = self.cap.read()
        if not ret:
            self.get_logger().warn("Frame perdido o fin de stream.")
            return
        t_cam = time.perf_counter()

        # 2. Tiempo Zero-DCE++
        sync_gpu(self.device)
        t0 = time.perf_counter()
        dce_rgb, dce_bgr = self.dce.enhance(frame_bgr)
        sync_gpu(self.device)
        t_dce = (time.perf_counter() - t0) * 1000.0

        # 3. Tiempo CLAHE
        t0 = time.perf_counter()
        clahe_rgb, clahe_bgr = self.clahe.enhance(frame_bgr)
        t_clahe = (time.perf_counter() - t0) * 1000.0

        # 4. Tiempo YOLO (solo si use_yolo está activo)
        if self.detector is not None:
            sync_gpu(self.device)
            t0 = time.perf_counter()
            res_orig = self.detector.detect(frame_bgr)
            res_dce = self.detector.detect(dce_bgr)
            res_clahe = self.detector.detect(clahe_bgr)
            sync_gpu(self.device)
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
            self.class_names
        )
        t_rerun = (time.perf_counter() - t0) * 1000.0

        t_end = time.perf_counter()

        # Guardar métricas
        self.timings["cam"].append((t_cam - t_start) * 1000.0)
        self.timings["dce"].append(t_dce)
        self.timings["clahe"].append(t_clahe)
        self.timings["yolo_avg"].append(t_yolo_single)
        self.timings["rerun"].append(t_rerun)
        self.timings["total"].append((t_end - t_start) * 1000.0)

        if self.frame_idx == 0:
            self.get_logger().info("Primer frame enviado a Rerun.")

        if self.frame_idx > 0 and self.frame_idx % 30 == 0:
            mean_total = np.mean(self.timings["total"])
            yolo_str = f"{np.mean(self.timings['yolo_avg']):.2f} ms" if self.detector else "OFF"
            self.get_logger().info(
                f"Frame {self.frame_idx:04d} | "
                f"Cámara: {np.mean(self.timings['cam']):.2f} ms | "
                f"Zero-DCE++: {np.mean(self.timings['dce']):.2f} ms | "
                f"CLAHE: {np.mean(self.timings['clahe']):.2f} ms | "
                f"YOLO: {yolo_str} | "
                f"Rerun: {np.mean(self.timings['rerun']):.2f} ms | "
                f"FPS Pipeline: {1000.0 / mean_total:.1f}"
            )
            for k in self.timings:
                self.timings[k].clear()

        self.frame_idx += 1

    def destroy_node(self):
        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Go2VisNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Captura detenida por el usuario.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
