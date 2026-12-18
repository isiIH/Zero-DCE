# Zero-DCE

Implementación, extensión y evaluación en tiempo real de las arquitecturas **Zero-DCE** y **Zero-DCE++** para el mejoramiento de imágenes en baja iluminación, comparadas frente a métodos clásicos (Gamma, HE, CLAHE y MSR) y evaluadas en detección de objetos (**YOLO11n**) y latencia sobre el robot cuadrúpedo **Unitree Go2 Edu**.

---

## Tabla de procedencia del código

| Componente / Archivo | Categoría | Descripción breve |
| :--- | :---: | :--- |
| `dataLoader.py` | Modificado | Carga de imágenes para el entrenamiento de Zero-DCE y Zero-DCE++ |
| `model.py` | Modificado | Descripción de la arquitectura DCE_Net para Zero-DCE y Zero-DCE++ |
| `loss.py` | Modificado | Funciones de pérdida para Zero-DCE y Zero-DCE++ |
| `train.py` | Modificado | Código de entrenamiento usando el dataset SICE para Zero-DCE y Zero-DCE++. Debido al número de imágenes, solo se puede ejecutar su código equivalente en Colab |
| `test.py` | Nuevo | Código de prueba de métricas usando el dataset LOL para Zero-DCE y Zero-DCE++. |
| `rerun_camera.py` | Nuevo | Visualizador en rerun para el Go2 y Webcam |
| `benchmark.py` | Nuevo | Benchmark de tiempos de ejecución realizado en el Go2 |
| `proyecto_zero_dce.ipynb` | Original, Nuevo y Modificado | Contiene las pruebas descritas en el informe, con el uso de los repositorios originales, los propios y los algoritmos clásicos |

---

## Instalación de paquetes

### Entorno local / PC (Conda)

A partir del entorno `go2` (Python 3.8), las dependencias **directas** necesarias para ejecutar `rerun_camera.py` son:

```bash
conda create -n go2 python=3.8 -y
conda activate go2

pip install \
  torch==2.4.1 \
  torchvision==0.19.1 \
  numpy==1.24.4 \
  opencv-python==5.1.0.95 \
  rerun-sdk==0.22.0 \
  ultralytics==8.4.223 \
  pyiqa==0.1.15.post2
```

> **Nota sobre GPU:** El entorno listado usa `torch==2.4.1+cpu` y `torchvision==0.19.1+cpu`. Si tu PC tiene GPU NVIDIA, instala las versiones con soporte CUDA correspondientes.

---

## Descarga de datos

| Dataset | Uso en el informe | Origen / Enlace | Notas |
| :--- | :--- | :--- | :--- |
| **SICE** (2002 imágenes) | Entrenamiento y validación | [GitHub Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension/tree/main/Zero-DCE%2B%2B/data/train_data), [Drive Datasets Sice & LOL](https://drive.google.com/drive/folders/1SsdIHQJV5ZQAHBc7MV8XsO5LC0a1APbX?usp=sharing)) | Se debe incluir en la carpeta `data/` dentro de la carpeta raíz Zero-DCE |
| **LOL** (500 imágenes) | Evaluación de métricas (NIQE, PSNR, SSIM) | [Kaggle LOL-Dataset](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset), [Drive Datasets Sice & LOL](https://drive.google.com/drive/folders/1SsdIHQJV5ZQAHBc7MV8XsO5LC0a1APbX?usp=sharing)) | Se debe incluir en la carpeta `data/` dentro de la carpeta raíz Zero-DCE |
| **ExDark** (7362 imágenes) | Evaluación de detección de objetos con YOLO11n | [Imágenes (Drive)](https://drive.google.com/file/d/1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx/view) y [Anotaciones (Drive)](https://drive.google.com/file/d/1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i/view) | Se descarga automáticamente en el notebook de Colab |

---

## Ejecución en tiempo real (`rerun_camera.py`)

### En el robot Unitree Go2 Edu

1. **En el PC local**, inicia el ambiente de conda y el visor de Rerun:
   ```bash
   conda activate go2
   rerun
   ```
   Obtén la dirección IP de tu PC (por ejemplo, con `ifconfig` o `ip a`).

2. ** En el PC local**, ejecuta los siguientes comandos para habilitar el tráfico de red:
   ```bash
   # 1. Asignar IP al PC en la red del Go2 (si no la tiene ya, confirma con el comando ip --br a)
    sudo ip addr add 192.168.123.99/24 dev enx349971d67510

    # 2. Crear una conexión estática dedicada para el Go2 (sin puerta de enlace para no perder tu Wi-Fi)
    sudo nmcli connection add type ethernet con-name "Unitree-Go2" ifname enx349971d67510 ipv4.method manual ipv4.addresses 192.168.123.99/24

    # 3. Evitar que NetworkManager borre la IP si el robot se reinicia o se desconecta brevemente el cable
    sudo nmcli connection modify "Unitree-Go2" connection.autoconnect yes ipv4.may-fail no

    # 4. Activar el perfil inmediatamente
    sudo nmcli connection up "Unitree-Go2"
   ```
   
   ```bash
   # 2. Habilitar IP forwarding
    sudo sysctl -w net.ipv4.ip_forward=1

    # 3. Configurar NAT / Masquerade hacia tu Wi-Fi
    sudo iptables -t nat -A POSTROUTING -s 192.168.123.0/24 -o wlo1 -j MASQUERADE
    sudo iptables -I FORWARD -i enx349971d67510 -o wlo1 -j ACCEPT
    sudo iptables -I FORWARD -i wlo1 -o enx349971d67510 -m state --state RELATED,ESTABLISHED -j ACCEPT

    # 4. Asegurar que el tráfico a internet de tu PC siga saliendo por Wi-Fi y no por el cable
    sudo ip route del default dev enx349971d67510 2>/dev/null || true
   ```

4. Acceso al Go2 vía Ethernet:
   ```bash
   ssh unitree@192.168.123.18
     Password: 123
     Opción (1) Foxy
   ```
6. **En el Go2 Edu**, ejecuta los siguientes comando para tener acceso a internet:
   ```bash
   # Apuntar la puerta de enlace predeterminada a tu PC
    sudo ip route replace default via 192.168.123.99

    # Configurar DNS de Google
    echo "nameserver 8.8.8.8" | sudo tee /etc/resolv.conf

    # Probar salida a internet
    ping -c 2 google.com
   ```

7. **En el Go2 Edu**, inicia el contenedor:
   ```bash
   docker start -ai go2_slam_v2
   ```

8. **En el Go2 Edu**, dentro del repositorio, ejecuta el script indicando la IP de tu PC (`TU_IP`):
   ```bash
   # Solo realce (Zero-DCE++ y CLAHE)
   python3 rerun_camera.py --ip TU_IP

   # Con detección YOLO11n (TensorRT por defecto: yolo11n.engine) filtrando clases de ExDark
   python3 rerun_camera.py --ip TU_IP --use-yolo --only-exdark-classes

   # Usar otro modelo de YOLO
   python3 rerun_camera.py --ip TU_IP --use-yolo --yolo-engine TU_YOLO.pt --only-exdark-classes
   ```

### En PC local (Webcam)

No es necesario abrir Rerun manualmente; la ventana se lanza automáticamente (`spawn=True`) capturando desde la cámara `0` en resolución `640×480`:

```bash
python3 rerun_camera.py --webcam
```

Puedes combinar `--webcam` con los mismos argumentos opcionales (`--use-yolo`, `--yolo-engine YOLO.pt`, `--only-exdark-classes`, `--conf`, `--sf`, `--dce-weights`).

### Referencia rápida de argumentos

| Argumento | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `--webcam` | `False` | Usa la cámara web local (`0`, `640×480`) y abre Rerun localmente |
| `--ip` | `192.168.1.209` | IP del PC receptor de Rerun (modo Go2) |
| `--port` | `9876` | Puerto TCP de Rerun |
| `--iface` | `eth0` | Interfaz de red para el *stream* GStreamer UDP multicast del Go2 |
| `--dce-weights` | `Zero-DCE++/checkpoints/best_model_dce_net_ext.pth` | Ruta a los pesos de Zero-DCE++ |
| `--sf` | `12` | Factor de submuestreo espacial para Zero-DCE++ |
| `--use-yolo` | `False` | Activa la detección de objetos con YOLO11n |
| `--yolo-engine` | `yolo11n.engine` | Ruta al modelo YOLO11n (`.engine` o `.pt`) |
| `--only-exdark-classes` | `False` | Filtra las 12 clases correspondientes a ExDark dentro de COCO |
| `--conf` | `0.25` | Umbral de confianza de YOLO11n |
