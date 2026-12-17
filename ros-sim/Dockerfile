FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

ARG USERNAME=surgicai
ARG USER_UID=1000
ARG USER_GID=1000

RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo \
    git \
    tmux \
    nano \
    xvfb \
    mesa-utils \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libglu1-mesa \
    libxcursor1 \
    libxrandr2 \
    libxinerama1 \
    libusb-1.0-0 \
    python3-pip \
    python3-pykdl \
    python3-scipy \
    python3-yaml \
    python3-tk \
    ros-noetic-tf-conversions \
    ros-noetic-tf2-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade "pip<25" "setuptools<70" wheel \
    && python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
    && python3 -m pip install --no-cache-dir \
        numpy==1.24.4 \
        gym==0.26.2 \
        gymnasium==1.0.0 \
        stable-baselines3==2.4.1 \
        tensorboard==2.14.0 \
        tqdm \
        rich

RUN groupadd -g "${USER_GID}" "${USERNAME}" \
    && useradd -m -u "${USER_UID}" -g "${USER_GID}" -s /bin/bash "${USERNAME}" \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}" \
    && chmod 0440 "/etc/sudoers.d/${USERNAME}"

RUN printf '%s\n' \
    'source /opt/ros/noetic/setup.bash' \
    'AMBF_DIR="${AMBF_DIR:-$HOME/ambf}"' \
    'if [ -f "${AMBF_DIR}/build/devel/setup.bash" ]; then' \
    '    source "${AMBF_DIR}/build/devel/setup.bash"' \
    'fi' \
    'export PYTHONPATH="${AMBF_DIR}/surgical_robotics_challenge/scripts:${PYTHONPATH:-}"' \
    'export LD_LIBRARY_PATH="${AMBF_DIR}/build/devel/lib:${AMBF_DIR}/build:${LD_LIBRARY_PATH:-}"' \
    >> "/home/${USERNAME}/.bashrc" \
    && chown "${USERNAME}:${USERNAME}" "/home/${USERNAME}/.bashrc"

USER ${USERNAME}
WORKDIR /home/${USERNAME}
