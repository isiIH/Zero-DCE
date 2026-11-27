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
model = DCE_Net(12).to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
model.eval()

# YOLO
weights = hf_hub_download(
    repo_id="dronefreak/exdark-yolo11m",
    filename="best.pt"
)
yolo_model = YOLO(weights)

def test_zero_dce(frame_rgb):

    # total_niqe = 0.0
    with torch.no_grad():
        low_tensor = torch.from_numpy(frame_rgb).to(device, non_blocking=True)
        low_tensor = low_tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            enh_tensor, _ = model(low_tensor)
        enh_tensor = torch.clamp(enh_tensor, 0.0, 1.0)

        enh_uint8 = (
            enh_tensor.squeeze(0)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        # total_niqe += niqe_metric(enh_tensor).item()
    
    return enh_uint8

    # n = len(files)
    # print(f"\n NIQE Score with {n} images ({Path(image_dir).name}):")
    # print(f"  NIQE (↓) : {total_niqe / n:.4f}")

# --- Antes del while True (warm-up en GPU para evitar el salto de 4.7s en Frame 0) ---
dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
_ = test_zero_dce(dummy_rgb)
_ = yolo_model.predict(dummy_rgb, conf=0.15, verbose=False)

gamma = 5.0
gain = 0.35
lut = np.array(
    [np.clip(((i / 255.0) ** gamma) * gain * 255.0, 0, 255) for i in range(256)],
    dtype=np.uint8,
)

def simulate_low_light(img_rgb):
    return cv2.LUT(img_rgb, lut)

def main():
    rr.init("Real-Time Camera + Zero-DCE", spawn=False)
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
        rrb.Horizontal(
            rrb.Spatial2DView(origin="camera/image", name="Original Image"),
            rrb.Spatial2DView(origin="camera/enhanced_img", name="Enhanced Image")
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)

    frame_idx = 0
    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            t_cam = time.perf_counter()

            #frame = simulate_low_light(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            enhanced_frame = test_zero_dce(frame_rgb)
            enhanced_bgr = cv2.cvtColor(enhanced_frame, cv2.COLOR_RGB2BGR)

            yolo_image = yolo_model(frame, verbose=False)[0].plot()
            yolo_image = cv2.cvtColor(yolo_image, cv2.COLOR_BGR2RGB)
            
            enhanced_yolo_image = yolo_model(enhanced_bgr, verbose=False)[0].plot()
            enhanced_yolo_image = cv2.cvtColor(enhanced_yolo_image, cv2.COLOR_BGR2RGB)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf = time.perf_counter()

            # Si estás en localhost (127.0.0.1), enviar sin comprimir (o calidad 75) evita el cuello de botella de CPU
            rr.log("camera/image", rr.Image(yolo_image).compress(jpeg_quality=75), static=True)
            rr.log("camera/enhanced_img", rr.Image(enhanced_yolo_image).compress(jpeg_quality=75), static=True)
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
