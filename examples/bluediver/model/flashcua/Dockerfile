# syntax=docker/dockerfile:1
# BlueDiver with FlashCUA as its pilot, for one NVIDIA B200. Build it from the
# folder scripts/stage-flashcua.sh prepares, not from here.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04
COPY --from=astral/uv:0.12.5 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git tini libnuma1 build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && uv venv --python 3.12 --seed /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_NO_CACHE=1

# FlashCUA, Apache-2.0. Its LICENSE and NOTICE stay in /opt/flashcua.
WORKDIR /opt/flashcua
ARG FLASHCUA_REVISION=bba0ce4593de616bc4b44231046a24102bcc8a03
RUN git init -q && git fetch --depth=1 https://github.com/Pranjal2041/FlashCUA.git "$FLASHCUA_REVISION" && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$FLASHCUA_REVISION" \
    && test -f LICENSE && test -f NOTICE \
    && rm -rf .git

# Its connection library. Both ends run in this container: the server listens on
# LIVE_BIND, and the socket that carries the session is changed to loopback too.
RUN set -eu; \
    export CARGO_HOME=/tmp/flash-cargo RUSTUP_HOME=/tmp/flash-rustup CARGO_TARGET_DIR=/tmp/flash-target; \
    rustup_url=https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init; \
    curl -fLSs --retry 3 "$rustup_url" -o /tmp/rustup-init; \
    curl -fLSs --retry 3 "$rustup_url.sha256" -o /tmp/rustup-init.sha256; \
    (cd /tmp && sha256sum -c rustup-init.sha256); \
    chmod +x /tmp/rustup-init; /tmp/rustup-init -y --profile minimal --default-toolchain 1.92.0 --no-modify-path; \
    sed -i 's/0\.0\.0\.0:0/127.0.0.1:0/' live/net/src/path.rs; \
    grep -q 'bind("127\.0\.0\.1:0")' live/net/src/path.rs; \
    grep -q LIVE_BIND live/net/src/path.rs; \
    "$CARGO_HOME/bin/cargo" build --manifest-path live/net/Cargo.toml --release --locked; \
    "$CARGO_HOME/bin/cargo" test --manifest-path live/net/Cargo.toml --release --locked; \
    cp "$CARGO_TARGET_DIR/release/liblivenet.so" /opt/livenet.so; \
    rm -rf "$CARGO_HOME" "$RUSTUP_HOME" "$CARGO_TARGET_DIR" /tmp/rustup-init /tmp/rustup-init.sha256

# The vLLM build FlashCUA patches, beside Reactor Runtime. They ask for
# versions of fastapi that exclude each other; vLLM's web server is not used.
COPY fastapi.override /tmp/fastapi.override
RUN set -eu; \
    wheel=$(awk '{print $2}' /opt/flashcua/v1/WHEEL.sha256); \
    base=$(cat /opt/flashcua/live/VLLM_BASE); \
    wheel_url=$(printf '%s' "$wheel" | sed 's/+/%2B/g'); \
    curl -fLSs --retry 3 "https://wheels.vllm.ai/${base}/${wheel_url}" -o "/tmp/${wheel}"; \
    cd /tmp; sha256sum -c /opt/flashcua/v1/WHEEL.sha256; \
    uv pip install --python /opt/venv/bin/python --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      --override /tmp/fastapi.override "./${wheel}" 'reactor-runtime==3.14.1' 'av==19.1.0' \
      tiktoken orjson numpy pillow ninja PyYAML nvidia-ml-py 'websockets>=13'; \
    rm "/tmp/${wheel}"
ENV LD_LIBRARY_PATH=""
RUN find /opt/venv -type d \( -path '*/nvidia/*/lib' -o -path '*/torch/lib' \) > /etc/ld.so.conf.d/reactor-venv.conf \
    && ldconfig
RUN python -m flashinfer download-kernels --cuda-version 13.0 --sm sm100a \
    && python -c "import av; av.CodecContext.create('hevc', 'r')"
RUN set -eu; cd /opt/flashcua; \
    source_dir=$(python tools/prepare.py live); \
    cp -a "$source_dir/vllm_patch/vllm/." /opt/venv/lib/python3.12/site-packages/vllm/; \
    mkdir -p /opt/q4k; \
    nvcc -O3 -std=c++20 --shared -Xcompiler -fPIC -gencode arch=compute_100a,code=sm_100a -cudart shared \
      -I/opt/flashcua/q4/kern '-DQ4K_TS=C(6)' /opt/flashcua/q4/kern/mk.cu -o /opt/q4k/libq4k.so; \
    python live/progtest.py

# The tokenizer and image processor the checkpoint is served with, from
# Qwen3.8-27B (Apache-2.0). They are not in the checkpoint's own repository.
COPY processor.sha256 /opt/flashcua-processor/SHA256SUMS
RUN set -eu; cd /opt/flashcua-processor; \
    for file in $(awk '{print $2}' SHA256SUMS); do \
      curl -fLSs --retry 3 "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/$file" -o "$file"; \
    done; \
    sha256sum -c SHA256SUMS

WORKDIR /app
COPY . /app
RUN python -c "import bluediver_flashcua, bluediver_flashcua_engine as e; from pathlib import Path; print(e.launch_settings(Path('/opt/flashcua'), Path('/weights')))" \
    && python -c "from websockets.sync.client import connect; import pynvml"
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 HOST=0.0.0.0 PORT=8080
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini", "--", "python", "-m", "reactor_runtime.serve"]
