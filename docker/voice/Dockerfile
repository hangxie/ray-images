ARG RAY_VERSION=2.59.0

FROM rayproject/ray:${RAY_VERSION}-py312-cpu

ARG RAY_VERSION
ARG TORCH_VERSION=2.13.0
ARG TORCHAUDIO_VERSION=2.11.0
ARG SILERO_VAD_VERSION=6.3

LABEL org.opencontainers.image.source="https://github.com/hangxie/ray-images" \
      org.opencontainers.image.base.name="rayproject/ray:${RAY_VERSION}-py312-cpu" \
      io.github.hangxie.ray-images.ray-version="${RAY_VERSION}" \
      io.github.hangxie.ray-images.silero-vad-version="${SILERO_VAD_VERSION}"

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
USER ray
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" \
    && pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" "silero-vad==${SILERO_VAD_VERSION}" onnxruntime httpx scipy soundfile \
    && pip check \
    && python -c "import torch, silero_vad, soundfile as sf; assert torch.version.cuda is None; assert 'OPUS' in sf.available_subtypes('OGG'); silero_vad.load_silero_vad()"

# CPU reference encoding for Omni's prebuilt voice profiles.
ARG QWEN_TTS_VERSION=0.1.1
RUN pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" "qwen-tts==${QWEN_TTS_VERSION}" \
    && pip check \
    && python3 -c "import sys; sys.modules['pyarrow'] = None; from qwen_tts import Qwen3TTSModel; import torch; assert torch.version.cuda is None"

COPY --chown=ray:users serve/common/ /home/ray/serve/common/
COPY --chown=ray:users serve/chat/ /home/ray/serve/chat/
COPY --chown=ray:users serve/meeting/ /home/ray/serve/meeting/
ENV PYTHONPATH=/home/ray/serve/common:/home/ray/serve/chat:/home/ray/serve/meeting${PYTHONPATH:+:${PYTHONPATH}}
RUN python3 -c "import sys; sys.modules['pyarrow'] = None; import serve_chat, serve_meeting; print(serve_chat.app, serve_meeting.app)"

# Last, so a new version only changes image metadata and keeps the build cache
ARG VERSION=dev
# A file, not ENV: Podman's cache reuses an ENV layer when only VERSION changes, but reruns a RUN that uses it.
# One file beside the app directories, read by every app.
RUN printf '%s\n' "${VERSION}" > /home/ray/serve/VERSION
LABEL org.opencontainers.image.version="${VERSION}"
