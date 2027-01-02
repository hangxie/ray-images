# hangxie/ray-vllm: Ray with vLLM, for the LLM cluster. Built from the repository root (`make build-vllm`).
# Use the same release of vLLM and Omni for both speech engines.
ARG RAY_VERSION=2.59.0
ARG VLLM_VERSION=0.34.0

# Use the slim CPU Ray image (no "-extra", no CUDA toolkit) as the foundation. torch ships its own
# CUDA runtime as pip wheels and the driver (libcuda) is mounted by the NVIDIA container toolkit.
FROM rayproject/ray:${RAY_VERSION}-py312-cpu

ARG RAY_VERSION
ARG VLLM_VERSION

LABEL org.opencontainers.image.source="https://github.com/hangxie/ray-images" \
      org.opencontainers.image.base.name="rayproject/ray:${RAY_VERSION}-py312-cpu" \
      io.github.hangxie.ray-images.ray-version="${RAY_VERSION}" \
      io.github.hangxie.ray-images.vllm-version="${VLLM_VERSION}"

# The CPU base doesn't set these; without "compute" the container toolkit may not mount libcuda
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

USER root
# gcc + libc6-dev: Triton compiles its launcher stubs with the host C compiler at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends git-lfs gcc libc6-dev ffmpeg libsndfile1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/* /tmp/* /var/tmp/*

USER ray
# Install vLLM (with the Run:ai Model Streamer for s3:// weights) + Scipy and verify in a single layer;
# resolve Ray's Prometheus exporter too, so vLLM keeps its OpenTelemetry dependencies compatible.
# Check package consistency and Triton's compiler headers; clean pip/tmp caches afterwards.
RUN pip install --upgrade pip \
    && pip install "vllm[audio,runai]==${VLLM_VERSION}" "vllm-omni==${VLLM_VERSION}" "ray==${RAY_VERSION}" "scipy>=1.14.0" opentelemetry-exporter-prometheus "pyOpenSSL>=26.1" \
    && pip check \
    && python3 -c "import sys; sys.modules['pyarrow'] = None; import ray.serve, vllm_omni, vllm, runai_model_streamer, runai_model_streamer_s3; print('vLLM version:', vllm.__version__)" \
    && printf '#include <Python.h>\n#include <dlfcn.h>\n#include <stdio.h>\n#include "cuda.h"\n' \
       | gcc -fsyntax-only -x c - \
         -I"$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')" \
         -I"$(python3 -c 'import os, triton; print(os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/include"))')" \
    && rm -rf /home/ray/.cache /tmp/* /var/tmp/*

# FlashInfer otherwise JIT-compiles the sampler and needs nvcc, which the CPU base lacks.
# Keep the JIT cache on the same release as flashinfer-python and match torch's CUDA runtime.
# Omit the large optional cubin bundle; other cubins can be downloaded on demand.
# Drop cached modules none of FLASHINFER_KEEP_ARCHS can run (about 0.9 GB for 8.6); add an arch or use "all" before
# deploying to other GPUs. Pruned in this layer, since a later one could not shrink it.
ARG FLASHINFER_VERSION=0.7.3
ARG FLASHINFER_KEEP_ARCHS=8.6
COPY --chown=ray:users scripts/prune_flashinfer_cache.py /tmp/prune_flashinfer_cache.py
RUN pip install "flashinfer-python==${FLASHINFER_VERSION}" \
    && pip install "flashinfer-jit-cache==${FLASHINFER_VERSION}+cu130" --index-url https://flashinfer.ai/whl/cu130 \
    && pip check \
    && python3 /tmp/prune_flashinfer_cache.py ${FLASHINFER_KEEP_ARCHS} \
    && FLASHINFER_CUDA_ARCH_LIST=8.6 FLASHINFER_DISABLE_JIT=1 python3 -c "from flashinfer.jit.sampling import gen_sampling_module; spec = gen_sampling_module(); assert spec.is_aot, 'Prebuilt FlashInfer sampler is missing'; print('Prebuilt FlashInfer sampler:', spec.aot_path)" \
    && rm -rf /home/ray/.cache /tmp/* /var/tmp/*

# The base ships Brotli 1.1, but huggingface_hub's HTTP client passes output_buffer_limit to brotli's Decompressor,
# which needs 1.2: without it `hf download` fails on brotli-encoded files such as a tokenizer's vocab.json.
RUN pip install "brotli>=1.2" \
    && pip check \
    && rm -rf /home/ray/.cache /tmp/* /var/tmp/*

# Whisper pipeline adapted from vllm-project/vllm-omni#9677 for the 0.34 V2 runner.
COPY --chown=ray:users docker/vllm/whisper.patch /tmp/whisper.patch
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && patch --batch --forward --fuzz=0 -p1 < /tmp/whisper.patch \
    && rm /tmp/whisper.patch
# verbose_json returns 500 when Whisper emits only EOS; vllm-project/vllm#58493, unmerged as of 0.34.0.
COPY --chown=ray:users docker/vllm/verbose-eos.patch /tmp/verbose-eos.patch
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && patch --batch --forward --fuzz=0 -p1 < /tmp/verbose-eos.patch \
    && rm /tmp/verbose-eos.patch
# 0.34.0 sends Whisper prompts after a literal `<|prev|>`, which garbles them; vllm-project/vllm#53207, after 0.34.0.
COPY --chown=ray:users docker/vllm/whisper-prompt.patch /tmp/whisper-prompt.patch
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && patch --batch --forward --fuzz=0 -p1 < /tmp/whisper-prompt.patch \
    && rm /tmp/whisper-prompt.patch
# Serve the TTS and STT web consoles at GET / when vllm serves a speech model.
COPY --chown=ray:users docker/vllm/speech-ui.patch /tmp/speech-ui.patch
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && patch --batch --forward --fuzz=0 -p1 < /tmp/speech-ui.patch \
    && rm /tmp/speech-ui.patch
RUN purelib="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && python3 -m compileall -q "${purelib}/vllm_omni" "${purelib}/vllm" \
    && pip check

COPY --chown=ray:users serve/common/speech_languages.py /home/ray/serve/common/speech_languages.py
COPY --chown=ray:users serve/speech/ /home/ray/serve/speech/
# A .pth file instead of PYTHONPATH so deployments that override PYTHONPATH still import speech_ui.
RUN printf '%s\n' /home/ray/serve/common /home/ray/serve/speech > "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/speech_ui.pth" \
    && python3 -c "import sys; sys.modules['pyarrow'] = None; from fastapi import FastAPI; from speech_ui import attach; a, b, c = FastAPI(), FastAPI(), FastAPI(); attach(a, ('speech',)); attach(b, ('transcription',)); attach(c, ('generate',)); assert any(r.path == '/' for r in a.routes); assert any(r.path == '/' for r in b.routes); assert not any(r.path == '/' for r in c.routes)"

# Last, so a new version only changes image metadata and keeps the build cache
ARG VERSION=dev
RUN printf '%s\n' "${VERSION}" > /home/ray/serve/VERSION
LABEL org.opencontainers.image.version="${VERSION}"
