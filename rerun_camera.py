import time
import cv2
import rerun as rr
import rerun.blueprint as rrb
import numpy as np
# import pyiqa
import torch
import torchvision.transforms.functional as TF
import sys
import os

from ultralytics import YOLO
from huggingface_hub import hf_hub_download

sys.path.append(os.path.abspath("Zero-DCE++"))
#sys.path.append(os.path.abspath("Zero-DCE_extension/Zero-DCE++"))

from model import DCE_Net
#import model as m

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")
# niqe_metric = pyiqa.create_metric('niqe', device=device)

checkpoint_path = "Zero-DCE++/checkpoints/best_model_dce_net_ext.pth"
#checkpoint_path = "Zero-DCE++/checkpoints/Epoch99.pth"
model = DCE_Net(12).to(device).half()
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
model.eval()

# YOLO
#weights = hf_hub_download(
#    repo_id="dronefreak/exdark-yolo11m",
#    filename="best.pt"
#)
#yolo_model = YOLO(weights)

engine_path = '/root/.cache/huggingface/hub/models--dronefreak--exdark-yolo11m/snapshots/fd6ed81a2cf411eda4c955392d4b4c553c78cf7f/best.engine'
yolo_model = YOLO(engine_path, task="detect")

def enhance_frame(frame_bgr):
    """Recibe BGR de OpenCV, invierte canales en GPU (BGR->RGB) y devuelve RGB uint8."""
    with torch.no_grad():
        # Subir BGR, invertir canales [2, 1, 0] en GPU y normalizar en FP16
        t = torch.from_numpy(frame_bgr).to(device, non_blocking=True)
        t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).half().div_(255.0)
        
        enh, _ = model(t)
        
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

# --- Antes del while True (warm-up en GPU para evitar el salto de 4.7s en Frame 0) ---
dummy_rgb = np.zeros((416, 416, 3), dtype=np.uint8)
_ = enhance_frame(dummy_rgb)
_ = yolo_model.predict(dummy_rgb, imgsz=416, conf=0.15, verbose=False)

def log_yolo_boxes(entity_path, results, class_names):
    """Envía solo coordenadas a Rerun en lugar de renderizar píxeles con .plot()."""
    boxes = results.boxes
    if len(boxes) == 0:
        rr.log(entity_path, rr.Clear(recursive=False), static=True)
        return
    xyxy = boxes.xyxy.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    labels = [f"{class_names[c]} {conf:.2f}" for c, conf in zip(cls_ids, confs)]
    rr.log(
        entity_path,
        rr.Boxes2D(array=xyxy, array_format=rr.Box2DFormat.XYXY, labels=labels, class_ids=cls_ids), static=True
    )

def apply_clahe(img_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l)

    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def main():
    rr.init("Go2 Real-Time Camera + Zero-DCE", spawn=False)
    rr.connect_tcp("192.168.1.206:9876")

    # Abrir la cámara (0 suele ser la webcam integrada; prueba 1 o 2 para cámaras USB/RealSense)
    iface = "eth0"

    gst_pipeline = (
        f"udpsrc address=230.1.1.1 port=1720 multicast-iface={iface} auto-multicast=true "
        "! application/x-rtp,media=video,encoding-name=H264 "
        "! rtph264depay ! h264parse ! avdec_h264 "
        "! videoconvert ! video/x-raw,format=BGR "
        "! appsink drop=true max-buffers=1 sync=false"
    )

    #cap = cv2.VideoCapture(0)
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

    #cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    #cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    #cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    #cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara. Verifica el índice o los permisos del dispositivo.")

    print("Transmitiendo video a Rerun. Presiona Ctrl+C en la terminal para detener.")

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial2DView(origin="camera/image", name="Original Image"),
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera/enhanced_img", name="Zero-DCE++ Image"),
                rrb.Spatial2DView(origin="camera/clahe_img", name="Clahe Image")
            )
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)

    frame_idx = 0
    try:
        while True:
            t0 = time.perf_counter()
            ret, frame_bgr = cap.read()
            if not ret:
                break
            t_cam = time.perf_counter()

            enhanced_rgb, enhanced_bgr = enhance_frame(frame_bgr)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            clahe_img = apply_clahe(frame_bgr)
            clahe_rgb = cv2.cvtColor(clahe_img, cv2.COLOR_BGR2RGB)

            res_orig = yolo_model.predict(frame_bgr, imgsz=416, conf=0.35, verbose=False)[0]
            res_enh = yolo_model.predict(enhanced_bgr, imgsz=416, conf=0.35, verbose=False)[0]
            res_clahe = yolo_model.predict(clahe_img, imgsz=416, conf=0.35, verbose=False)[0]
            t_inf = time.perf_counter()

            rr.log("camera/image", rr.Image(frame_rgb).compress(jpeg_quality=70), static=True)
            log_yolo_boxes("camera/image/boxes", res_orig, yolo_model.names)

            rr.log("camera/enhanced_img", rr.Image(enhanced_rgb).compress(jpeg_quality=70), static=True)
            log_yolo_boxes("camera/enhanced_img/boxes", res_enh, yolo_model.names)
            rr.log("camera/clahe_img", rr.Image(clahe_rgb).compress(jpeg_quality=70), static=True)
            log_yolo_boxes("camera/clahe_img/boxes", res_clahe, yolo_model.names)
            t_log = time.perf_counter()

            if frame_idx % 30 == 0:
                print(
                    f"Frame {frame_idx:04d} | "
                    f"Cámara: {(t_cam - t0)*1000:.1f} ms | "
                    f"Zero-DCE++: {(t_inf - t_cam)*1000:.1f} ms | "
                    f"Rerun Log: {(t_log - t_inf)*1000:.1f} ms | "
                    f"FPS Total: {1.0 / (t_log - t0):.1f}"
                )

            frame_idx += 1

    except KeyboardInterrupt:
        print("\nCaptura detenida por el usuario.")
    finally:
        cap.release()

if __name__ == "__main__":
    main()
