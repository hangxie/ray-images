# ray-images

Ray images for the homelab cluster, built from this repo and tagged together:

- `hangxie/ray-vllm:<tag>` runs the GPU engines for LLMs, Whisper transcription, and Qwen3-TTS Base speech generation, and serves a web UI at `GET /` for the STT and TTS engines.
- `hangxie/ray-voice:<tag>` runs the CPU Ray Serve app for meeting notes and includes `qwen-tts` for CPU voice profile encoding. Meeting notes calls the configured STT engine over HTTP so frontend updates can roll out independently of the GPU models.

```text
docker/vllm/Dockerfile      hangxie/ray-vllm
docker/voice/Dockerfile     hangxie/ray-voice
scripts/                    build-time helpers (FlashInfer cache pruning); txt2mp3, txt2m4b
serve/speech/               STT and TTS web consoles served at GET / by hangxie/ray-vllm
serve/meeting/              meeting notes Serve app (serve_meeting.py, meeting.html), importable as serve_meeting:app
serve/common/               code shared across the apps (caller_log.py, speech_languages.py)
tests/                      CPU test suite (pytest)
pyproject.toml, uv.lock     development environment (uv), ruff, mypy and pytest settings
```

```bash
make dev                # development environment in .venv (needs uv)
make check              # ruff format/lint, mypy, Markdown rules, tests
make build              # both images; make build-vllm or make build-voice for one
docker inspect -f '{{json .Config.Labels}}' hangxie/ray-voice:<tag>
```

Image tags are this repo's own `vX.Y.Z`, with `vX.Y.Z-rcN` for release candidates; one git tag releases both images, and the release notes say which one changed. Both Dockerfiles build from the repository root. Upstream versions are `ARG`s in each Dockerfile, recorded as `io.github.hangxie.ray-images.*` labels.

Until `v0.11.0`, one image held both, published as `hangxie/ray-images` (and up to `v0.3.0` as `hangxie/ray-vllm`, with the `io.github.hangxie.ray-vllm.` label prefix).

## Development

`make check` runs the CPU suite against the frontend routes, the meeting segmenter, and browser scripts. CUDA inference and browser playback against real voices require a release candidate on the cluster.

## vLLM

The image pairs vLLM and vLLM-Omni 0.34.0 with Ray 2.59.0. The speech engines run one model per GPU. The standalone homelab trial used these commands on two 6 GiB RTX 3050s.

```bash
vllm serve /mnt/models/openai/whisper-large-v3-turbo --served-model-name whisper --dtype float16 --gpu-memory-utilization 0.83 --max-num-seqs 1 --max-num-batched-tokens 2048 --enforce-eager

vllm serve /mnt/models/Qwen/Qwen3-TTS-12Hz-0.6B-Base --omni --served-model-name tts \
  --stage-overrides '{"0":{"gpu_memory_utilization":0.62,"max_model_len":2048,"max_num_seqs":1,"enforce_eager":true},"1":{"gpu_memory_utilization":0.25,"max_num_seqs":1,"enforce_eager":true}}'
```

RC2 adds a single-stage Whisper pipeline to Omni 0.34.0, adapted for Model Runner V2 from [upstream PR #9677](https://github.com/vllm-project/vllm-omni/pull/9677). Its deploy configuration selects eager execution, one concurrent sequence, 2,048 batched tokens and 83% GPU memory utilization for the 6 GiB card. Launch it with the model directory mounted and send a recording to check language detection and segment timestamps.

```bash
vllm serve /mnt/models/openai/whisper-large-v3-turbo --omni --host 0.0.0.0 --port 8111 --served-model-name whisper --dtype float16
```

```bash
curl --fail-with-body http://localhost:8111/v1/audio/transcriptions -F model=whisper -F file=@speech.wav -F response_format=verbose_json -F 'timestamp_granularities[]=segment'
```

Use the matching `ray-voice` image for the CPU voice preparation step. It includes `qwen-tts==0.1.1` for the [homelab encoder](https://github.com/hangxie/homelab/pull/344), which converts reference audio and transcripts into Omni profiles.

Register named voices and their reference transcripts on the Omni server before synthesizing with named voices. When `vllm serve` runs a TTS (`speech`) or STT (`transcription`) model, `docker/vllm/speech-ui.patch` attaches its web console from `serve/speech/` at `GET /` (excluded from OpenAPI; LLM servers get no root route). Each page builds its form from the engine's `openapi.json`, displays the image tag from `serve/VERSION` alongside the engine's `version` and `v1/models`, and calls the engine's relative endpoints directly so browser traffic behind the engine's own auth proxy needs no relay or separate tokens. The TTS page plays SSE or raw PCM and WAV streams as they arrive, and the STT page records up to 13 minutes of 16 kHz WAV (under vLLM's 25 MB upload limit) or uploads an audio/video file.

The base is the slim `rayproject/ray:2.59.0-py312-cpu` image, with no CUDA toolkit. torch brings its CUDA runtime as pip wheels, and the NVIDIA container toolkit mounts the driver. `gcc` is installed because Triton compiles small launcher stubs at runtime.

The base's Brotli 1.1 is upgraded to 1.2: `huggingface_hub`'s HTTP client needs it, or `hf download` fails on brotli-encoded files such as a tokenizer's `vocab.json`.

Upgrading changes the compile and Triton cache keys, so expect a cold first start. Revalidate model-specific engine settings and tool-call parsers before rollout.

### FlashInfer

FlashInfer's CUDA 13.0 JIT-cache wheel is included, so the default sampler loads its kernel without `nvcc`. The build checks that the sampler binary is present for `sm_86`.

- The optional `flashinfer-cubin` bundle is omitted to save space. Operations that need it download cubins on demand and need network access.
- Keep `FLASHINFER_VERSION` aligned with `flashinfer-python`, and update the cache's CUDA suffix when torch's CUDA runtime changes.
- Configurations outside the prebuilt set can still need JIT compilation and a CUDA toolkit.
- Cached modules that none of `FLASHINFER_KEEP_ARCHS` (default `8.6`) can run are deleted at build time by `scripts/prune_flashinfer_cache.py`, saving 2.77 GB in the 0.34.0 build for the RTX 3050s. It reads each module's embedded GPU code and drops whole modules with nothing for those architectures: on those GPUs they would only fail. Before deploying to other GPUs, add their architecture (`--build-arg FLASHINFER_KEEP_ARCHS="8.6 8.9"`) or keep everything with `all`.

Smoke test on a GPU host, with the nvcc fallback disabled:

```bash
docker run --rm --gpus all -e FLASHINFER_DISABLE_JIT=1 hangxie/ray-vllm:<tag> \
  python3 -c "import torch; from flashinfer.sampling import top_k_top_p_sampling_from_probs; p = torch.full((4, 128), 1 / 128, device='cuda'); s = top_k_top_p_sampling_from_probs(p, 16, 0.9); torch.cuda.synchronize(); assert s.shape == (4,) and ((s >= 0) & (s < 128)).all().item(); print('FlashInfer sampler OK')"
```

The driver (`libcuda.so.1`) must be mounted by the NVIDIA container runtime. A CPU-only build can check that the cache exists, but cannot run its kernels.

### Loading weights from S3

vLLM is installed with its `runai` extra, so the Run:ai Model Streamer and its S3 backend are in the image. Point vLLM at a bucket with `load_format="runai_streamer"`:

```bash
AWS_ENDPOINT_URL=http://<rgw-host> \
AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... \
RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0 \
python3 -c "from vllm import LLM; LLM(model='s3://<bucket>/<model>', load_format='runai_streamer')"
```

- `AWS_ENDPOINT_URL` sets the endpoint for non-AWS stores (Ceph RGW, MinIO, R2). Leave it unset for AWS S3.
- `RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0` switches to path-style URLs (`http://host/bucket/key`), which most self-hosted stores need.
- Credentials come from the usual `AWS_*` variables. Some stores also need `AWS_REGION`.

## txt2mp3 and txt2m4b

`scripts/txt2mp3.py` narrates a text file into one MP3, and `scripts/txt2m4b.py` a book into a chaptered m4b; their `--help` describes them. Each non-empty line is a paragraph, synthesized with `POST /v1/audio/speech` as a WAV, so they need Python 3.11+ and FFmpeg but nothing from this repository's environment. `scripts/tts_client.py`, which both use, spreads paragraphs over every endpoint in `~/.config/mlx-tts/endpoints.toml` (or `--endpoints`), or sends them to one `--tts-url`, with a bearer token for each; an endpoint URL is the app's base, with or without `/v1`. They came from site-up's `ai/mlx-tts-svc`, and the MLX service itself can no longer be an endpoint, since it only speaks `/api/tts`.

## Meeting notes

`serve_meeting:app` transcribes one long recording, such as a meeting, while people keep talking. It is a product on top of STT rather than part of it, so its page and the features planned for it (saved transcripts, summaries, speaker names) change without touching the GPU replica; see [#26](https://github.com/hangxie/ray-images/issues/26).

Mount it at its own route prefix, for example `route_prefix: /meeting`, and open the page with a trailing slash (`/meeting/`), since it uses relative URLs: `GET /` (page), `GET /health`, `WS /api/stream`.

- The page streams 16 kHz mono PCM over its WebSocket. Per-recording Silero VAD cuts utterances at pauses. Meeting sends a WAV and the preceding text to Whisper’s multipart transcription endpoint. During live speech it requests previews, and on Stop it drains the remaining audio and final transcripts before sending `done`.
- Upload audio decodes a local audio or video file in the browser with Web Audio API (supporting browser codecs such as MP3, M4A, WAV, FLAC, OGG, and WebM without adding server dependencies), mixes and resamples it to 16 kHz mono PCM, and streams it over the same `/api/stream` WebSocket with `previews=0` so it gets the same VAD, speaker diarization, and Whisper transcription pipeline.
- Set both `MEETING_SEGMENTATION_MODEL` (Pyannote segmentation ONNX file) and `MEETING_VERIFICATION_MODEL` (WeSpeaker verification ONNX file) on the meeting deployment to enable speaker labels. Mount both files on its CPU replicas. `MEETING_SPEAKER_THRESHOLD` defaults to 0.5: WeSpeaker scored different speakers up to 0.42 on test dialogues. Speaker profiles last for one recording. Each speaker turn in a piece is transcribed on its own, with the text before it as the prompt, so a segment never spans a change of speaker; a turn under 0.5 s joins its neighbour.
- The transcript is kept in the browser's local storage and can be copied, downloaded as text with a timestamp per paragraph (clock time for live recordings, media offset for uploaded files), or downloaded as WebVTT subtitles with one cue per piece. It stays until New note clears it, so a reload keeps it; a meeting that is running carries on into the new note.
- The language picker uses Whisper’s language codes and English aliases bundled in the frontend, including while the engine is offline. On Auto-detect, each final piece or speaker turn of at least 2 s detects its own language instead of locking onto the first piece, while shorter turns and live previews reuse the last detected language; context prompts are kept per language and a piece retries once with that language's prompt when the detected language changes.
- Access control belongs to the deployment in front (in the homelab, OAuth2 Proxy for the page). `MEETING_STT_TOKEN` is only what the replica sends to STT.

| Setting | Default | Effect |
|---|---|---|
| `MEETING_STT_URL` | `http://localhost:8000/v1` | Whisper base URL including `/v1` for `/audio/transcriptions` |
| `MEETING_STT_TOKEN` | unset | Sent to STT as `Authorization: Bearer <token>` |
| `MEETING_NUM_REPLICAS` | `1` | Replicas |
| `MEETING_MAX_ONGOING_REQUESTS` | `16` | Meetings (and page requests) a replica serves at once |

Set these in the application's `runtime_env` `env_vars`; they are read on the head and passed to the replicas through `Meeting.bind()`.
