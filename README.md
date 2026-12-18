# Zero-DCE

Implementación, extensión y evaluación en tiempo real de las arquitecturas **Zero-DCE** y **Zero-DCE++** para el mejoramiento de imágenes en baja iluminación, comparadas frente a métodos clásicos (Gamma, HE, CLAHE y MSR) y evaluadas en detección de objetos (**YOLO11n**) y latencia sobre el robot cuadrúpedo **Unitree Go2 Edu**.

---

## Tabla de procedencia del código

| Componente / Archivo | Categoría | Descripción breve |
| :--- | :---: | :--- |
| `dataLoader.py` | Modificado | Carga de imágenes para el entrenamiento de Zero-DCE y Zero-DCE++ |
| `model.py` | Modificado | Descripción de la arquitectura DCE_Net para Zero-DCE y Zero-DCE++ |
| `loss.py` | Modificado | Funciones de pérdida para Zero-DCE y Zero-DCE++ |
| `train.py` | Nuevo | Código de entrenamiento usando el dataset SICE para Zero-DCE y Zero-DCE++. Debido al número de imágenes, solo se puede ejecutar su código equivalente en Colab |
| `test.py` | Nuevo | Código de prueba de métricas usando el dataset LOL para Zero-DCE y Zero-DCE++. |
| `rerun_camera.py` | Nuevo | Visualizador en rerun para el Go2 y Webcam |
| `go2_vis.py` | Nuevo | Nodo de ROS2 Foxy equivalente a `rerun_camera.py` |
| `benchmark.py` | Nuevo | Benchmark de tiempos de ejecución realizado en el Go2 |
| `proyecto_zero_dce.ipynb` | Original, Nuevo y Modificado | Contiene las pruebas descritas en el informe, con el uso de los repositorios originales, los propios y los algoritmos clásicos |

---

## Instalación de paquetes y contenedor

### PC Host

A partir del entorno `go2` (Python 3.8), las dependencias **directas** necesarias son:

```bash
python3 -m pip install rerun-sdk==0.22.0
```

## 1. Uso local con Webcam (Docker)

El `Dockerfile`, `build.sh` y `run.sh` de este repositorio están pensados para probar el nodo con **webcam** en ROS 2 Foxy (Ubuntu 20.04 / Python 3.8).

### 1.1 Construir e iniciar el contenedor

```bash
chmod +x build.sh run.sh
./build.sh
./run.sh
```

---

## Descarga de datos

| Dataset | Uso en el informe | Origen / Enlace | Notas |
| :--- | :--- | :--- | :--- |
| **SICE** (2002 imágenes) | Entrenamiento y validación | [GitHub Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension/tree/main/Zero-DCE%2B%2B/data/train_data), [Drive Datasets Sice & LOL](https://drive.google.com/drive/folders/1SsdIHQJV5ZQAHBc7MV8XsO5LC0a1APbX?usp=sharing) | Se debe incluir en la carpeta `data/` dentro de la carpeta raíz Zero-DCE |
| **LOL** (500 imágenes) | Evaluación de métricas (NIQE, PSNR, SSIM) | [Kaggle LOL-Dataset](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset), [Drive Datasets Sice & LOL](https://drive.google.com/drive/folders/1SsdIHQJV5ZQAHBc7MV8XsO5LC0a1APbX?usp=sharing) | Se debe incluir en la carpeta `data/` dentro de la carpeta raíz Zero-DCE |
| **ExDark** (7362 imágenes) | Evaluación de detección de objetos con YOLO11n | [Imágenes (Drive)](https://drive.google.com/file/d/1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx/view) y [Anotaciones (Drive)](https://drive.google.com/file/d/1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i/view) | Se descarga automáticamente en el notebook de Colab |

---

## Ejecución en tiempo real

### En el robot Unitree Go2 Edu

1. **En el PC local**, inicia el visor de Rerun:
   ```bash
   rerun
   ```
   Obtén la dirección IP de tu PC (por ejemplo, con `ifconfig` o `ip a`).

2. Acceso al Go2 vía Ethernet:
   ```bash
   ssh unitree@192.168.123.18
     Password: 123
     Opción (1) Foxy
   ```

3. **En el Go2 Edu**, inicia el contenedor:
   ```bash
   docker start -ai go2_slam_v2
   ```

4. **En el Go2 Edu**, ejecuta el script indicando la IP de tu PC (`TU_IP`):
   ```bash
   # Solo realce (Zero-DCE++ y CLAHE)
   ros2 launch rerun_vis go2_vis.launch.py \
     ip:={TU_IP}

   # Con detección YOLO11n (TensorRT por defecto: yolo11n.engine) filtrando clases de ExDark
   ros2 launch rerun_vis go2_vis.launch.py \
     ip:={TU_IP} \
     use_yolo:=True \
     only_exdark_classes:=True

   # Usar otro modelo de YOLO
   ros2 launch rerun_vis go2_vis.launch.py \
     ip:={TU_IP} \
     use_yolo:=True \
     yolo_engine:=yolo11n.pt \
     only_exdark_classes:=True
   ```

### En PC local (Webcam)

1. Dentro del contenedor `foxy_go2`
```bash
colcon build --packages-select rerun_vis
source install/setup.bash
```

2. **En una terminal del PC (fuera de Docker)**, abre el visor de Rerun:
   
   ```bash
   rerun
   ```

3. **En la terminal del contenedor**, lanza el nodo apuntando a la IP de tu PC:
   ```bash
   ros2 launch rerun_vis go2_vis.launch.py \
     webcam:=True \
     ip:={TU_IP} \
     use_yolo:=True \
     yolo_engine:=yolo11n.pt \
     only_exdark_classes:=True
   ```

Nota: El modelo de yolo11n.pt se descarga automáticamente con el parámetro yolo_engine. El default (yolo11n.engine) es la versión con TensorRT generada en el go2.

## Parámetros de `go2_vis.launch.py`

| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `ip` | `192.168.1.209` | IP del PC donde está abierto el visor `rerun`. |
| `port` | `9876` | Puerto TCP de Rerun. |
| `iface` | `eth0` | Interfaz de red para el stream GStreamer del Go2. |
| `dce_weights` | `Zero-DCE++/checkpoints/best_model_dce_net_ext.pth` | Ruta al checkpoint de Zero-DCE++. |
| `use_yolo` | `false` | Habilita la detección de objetos con YOLO11n. |
| `yolo_engine` | `yolo11n.engine` | Ruta al modelo YOLO (`.pt` para CPU/webcam o `.engine` para TensorRT en Jetson). |
| `only_exdark_classes` | `false` | Filtra las 12 clases de ExDark dentro de COCO. |
| `conf` | `0.25` | Umbral de confianza de YOLO. |
| `sf` | `12` | Factor de escala para Zero-DCE++. |
| `webcam` | `false` | Si es `true`, usa `/dev/video0` (640×480) en lugar del stream del Go2. |
