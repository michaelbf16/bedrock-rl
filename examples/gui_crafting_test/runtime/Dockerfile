FROM ghcr.io/astral-sh/uv:0.11.1 AS uv
FROM eclipse-temurin:8-jdk-jammy

COPY --from=uv /uv /usr/local/bin/uv
ENV HOME=/tmp/crafting-builder-home
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git libasound2 libfontconfig1 libgl1 libgl1-mesa-dri \
        libjinput-jni liblwjgl-java-jni libxi6 libxrandr2 libxrender1 libxtst6 \
        libxxf86vm1 python3 python3-yaml rsync x11-utils x11-xserver-utils xauth xvfb \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/builder
COPY CraftingEval.java build_bundle.sh install_bridge.py package_bundle.py server.py start.py ./
ENTRYPOINT ["bash", "/opt/builder/build_bundle.sh"]
