FROM ros:foxy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# 1. Dependencias del sistema (GStreamer, OpenCV, colcon, utilidades)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-colcon-common-extensions \
    libgl1-mesa-glx \
    libglib2.0-0 \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-libav \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Actualizar pip e instalar dependencias Python del proyecto (Python 3.8)
RUN python3 -m pip install --no-cache-dir -U pip && \
    python3 -m pip install --no-cache-dir \
    torch==2.4.1 \
    torchvision==0.19.1 \
    numpy==1.24.4 \
    opencv-python==5.1.0.95 \
    rerun-sdk==0.22.0 \
    ultralytics==8.4.223 \
    pyiqa==0.1.15.post2

# 3. Configurar workspace y auto-source de ROS 2 Foxy
WORKDIR /ws
RUN echo "source /opt/ros/foxy/setup.bash" >> /root/.bashrc && \
    echo "[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash" >> /root/.bashrc

CMD ["bash"]