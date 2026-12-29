# ray-images

Ray images for the homelab cluster, built from this repo and tagged together:

- `hangxie/ray-vllm:<tag>` runs the GPU engines for LLMs, Whisper transcription, and Qwen3-TTS Base speech generation.
- `hangxie/ray-voice:<tag>` runs two CPU Ray Serve apps, voice chat and meeting notes. Both call the configured speech engines over HTTP so frontend updates can roll out independently of the GPU models.

```text
docker/vllm/Dockerfile      hangxie/ray-vllm
docker/voice/Dockerfile     hangxie/ray-voice
scripts/                    build-time helpers (FlashInfer cache pruning); txt2mp3, txt2m4b
serve/chat/                 voice chat Serve app (serve_chat.py, chat.html), importable as serve_chat:app
serve/meeting/              meeting notes Serve app (serve_meeting.py, meeting.html), importable as serve_meeting:app
serve/common/               code the Serve apps share (caller_log.py)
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

Register named voices and their reference transcripts on the Omni server before using voice chat. The standalone recorder and TTS playground have been retired. The engine endpoints accept OpenAI-style transcription and speech requests directly.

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

## Voice chat

`serve_chat:app` is site-up's former voice chat ([`media/voice-chat`](https://github.com/hangxie/site-up/tree/aaaad01/media/voice-chat), since removed there) as a Serve app, and now the only voice chat. The page records speech; the replica sends it to STT for a transcript, streams a reply from an OpenAI-compatible LLM, and has TTS speak it one sentence at a time, so the first sentence plays while the rest is still being generated. The turn pipeline, the NDJSON events, and the page are the site-up service's; its README describes how a turn works. A WebSocket transport is tracked in [#14](https://github.com/hangxie/ray-images/issues/14).

Mount it at its own route prefix, for example `route_prefix: /chat`, and open the page with a trailing slash (`/chat/`), since it uses relative URLs: `GET /` (page), `GET /health`, `GET /api/voices`, `POST /api/chat`, `POST /api/compact`, and the TTS and STT consoles at `GET /tts/` and `GET /stt/` with the engine calls they relay.

- It holds no models, so a replica asks for one CPU (Serve's default) and no GPU, and runs in the system Python: its imports are the standard library, NumPy, SciPy, FastAPI, and Ray.
- STT, the LLM, and TTS are URLs, so each can be this cluster's Serve apps, the Mac's llama.cpp, or anything else with the same API.
- A turn is one streamed request that mostly waits on the backends, so a replica takes up to `CHAT_MAX_ONGOING_REQUESTS` turns at once instead of TTS's one.
- The page records each utterance with MediaRecorder at 32 kb/s, as Opus in WebM or Ogg where the browser records it and as AAC in MP4 otherwise (older Safari), instead of 16 kHz WAV at 256 kb/s: an eighth of the upload, which matters most on a phone's uplink. MediaRecorder works in every current browser, unlike WebCodecs' `AudioEncoder`, which Firefox for Android and Safari before 26 lack. The replica passes the file to STT as it came, named by its container's first bytes (WebM, Ogg, MP4 or WAV, all formats OpenAI's transcription API takes), and vLLM decodes it, with FFmpeg for WebM and MP4. It still travels as base64 in the JSON request: on 32 kb/s audio that is about 13 KB per 10 s, too little to add a multipart parser to the image. Hands-free records a copy of the microphone delayed by its 0.3 s pre-roll, so a recording started once speech is heard keeps the first syllable. The transcript's caption shows the upload's size, its format as the replica found it, and how long after release the transcript arrived; next to STT's own time, that is what the upload costs. The replica logs each recording's format and size, never its content.
- The page keeps the conversation and sends all of it with each turn, which only ever adds to the end of the LLM's prompt, so the LLM's prefix cache serves everything before the new message. The system message stays the same through a conversation. The turn's reply language, which small models otherwise take from the history, ends the user's message instead, as in `(Reply in Chinese.)`, and the page keeps that message exactly as the `user` event says the LLM got it. Only a changed system prompt or a new summary changes the prompt's start, and on a model with recurrent layers, such as Qwen4-35B-A3B, which can resume only from saved state, that means re-reading the whole conversation.
- Once a turn's prompt and reply reach `CHAT_CONTEXT_TOKENS`, as the LLM's `usage` counts them (asked for with `stream_options.include_usage`) or else estimated at 3 bytes a token, `done` says `compact`. The page then calls `POST /api/compact` in the background: the LLM summarizes the conversation, the summary joins the system message, and only the last two exchanges stay word for word. That request is the conversation as its turns sent it plus a request for notes, so the cache serves it too, and the summary covers the kept exchanges as well. Compacting once in a while, instead of dropping the oldest turn each time, keeps the prompt's start stable; the budget sits well below the LLM's context so that a cache miss, which re-reads it all, stays short. The reply's caption shows the prompt's tokens and how many came from the cache.
- Voice chat always asks Omni for 24 kHz PCM over SSE, since Omni streams only `pcm` and `wav` ([vllm-omni#2461](https://github.com/vllm-project/vllm-omni/issues/2461), a request for streamed Opus, was closed as not planned). The page's Audio setting picks what the replica passes on, sent as `codec` with each `POST /api/chat`: Auto (the default) takes `opus` where the browser's WebCodecs `AudioDecoder` decodes Opus and `pcm` elsewhere; Opus and PCM force one. A PCM event is one piece as Omni sent it, with `sample_rate` and `seconds`, at 384 kb/s before base64. For Opus the replica encodes each sentence as its own Ogg Opus stream with libsndfile, at 32 kb/s ([hangxie/homelab#332](https://github.com/hangxie/homelab/issues/332)) in 20 ms frames, and sends each piece's new whole Ogg pages as `opus`: about 34 kb/s with page headers, a tenth of PCM. It cuts a page every 50 ms, libsndfile's minimum, instead of every second, which would hold each piece back until the next. Encoding takes about 20 ms of one core per second of audio. The page demuxes the Ogg pages itself, since browsers have no streaming Ogg player, and feeds one `AudioDecoder` per turn so sentences play back to back; each later sentence's 6.5 ms Opus pre-skip is played rather than trimmed. The reply's caption shows the codec and how much audio arrived. WAV and MP3 aren't offered: a streamed WAV is PCM with a header, and MP3 pads every piece, which gaps at the joins.
- `/tts/` and `/stt/` are consoles for the TTS and STT APIs, behind the same login as the chat page. Each builds its form from its engine's OpenAPI schema, so every request parameter appears with its type, default and description, and only the ones set are sent. The header shows the page's image tag and the engine's vLLM version and model, from its `version` and `v1/models`. The pages call relative paths that the replica relays to `CHAT_TTS_URL` or `CHAT_STT_URL` with its tokens: `GET version`, `openapi.json` and `v1/models` for both, `GET v1/audio/voices` and `POST v1/audio/speech` for TTS, and `POST v1/audio/transcriptions` and `v1/audio/translations` for STT; anything else is a 404. A path under `v1/` goes to the engine's URL, and the rest to its root, the URL without `/v1`. Answers stream back as the engine sends them, so TTS's SSE or raw PCM and WAV play as they arrive, and a browser that leaves closes the engine's request. A request is capped at 32 MiB, and the STT page records up to 15 minutes of 16 kHz WAV.
- A client that disconnects cancels its turn: the replica shuts its in-flight STT, LLM, and TTS connections, so TTS stops synthesizing at the next frame.
- Backend connections are kept alive and shared by a replica's turns, so STT calls and TTS sentences skip the TCP and TLS handshakes; through the homelab's HTTPS Gateway the handshake was ~28 of the ~33 ms each call cost. A connection is reused only after its response was read to the end, a pooled one the server has closed is replaced on the next request, and an interrupted turn's connections are closed, not pooled. The streamed LLM reply's connection is closed after `[DONE]`, since it is one call per turn.
- The page header and `/health` show the image tag, which the build writes to `serve/VERSION`, shared by all the apps; it reads `dev` outside the image.
- There is no client-IP allowlist, unlike on `media`; access control belongs to the deployment in front, as for TTS and STT. The `CHAT_*_TOKEN`s are only what the replica sends to its backends, for example a PAT when TTS sits behind the Gateway's bearer check.

| Setting | Default | Effect |
|---|---|---|
| `CHAT_STT_URL` | `http://localhost:5005/v1` | OpenAI-compatible base URL for `/audio/transcriptions` |
| `CHAT_LLM_URL` | `http://localhost:8080/v1` | OpenAI-compatible base URL for streamed `/chat/completions` |
| `CHAT_LLM_MODEL` | `qwen3.5-9b-q8-uncensored` | Model ID sent with each LLM request |
| `CHAT_LLM_MAX_TOKENS` | `512` | Cap on each reply |
| `CHAT_CONTEXT_TOKENS` | `16384` | Prompt and reply tokens a conversation reaches before the page folds its earlier messages into a summary |
| `CHAT_TTS_URL` | `http://localhost:5004/v1` | Omni base URL including `/v1` for voice discovery and synthesis |
| `CHAT_VOICE` | unset | Voice for turns that name none; the page defaults to it, else to TTS's first voice |
| `CHAT_SYSTEM_PROMPT` | short, spoken, same-language replies | Sets the deployment default. The page remembers a custom system prompt in this browser and sends it as `system_prompt` on each `POST /api/chat` turn. A blank or omitted prompt uses the default. The app appends a reply-language rule to either prompt, then the summary once a conversation is compacted. |
| `CHAT_STT_TOKEN`, `CHAT_LLM_TOKEN`, `CHAT_TTS_TOKEN` | unset | Sent as `Authorization: Bearer <token>` to that backend |
| `CHAT_NUM_REPLICAS` | `1` | Replicas |
| `CHAT_MAX_ONGOING_REQUESTS` | `16` | Turns (and page requests) a replica serves at once |

As for TTS, set these in the application's `runtime_env` `env_vars`; they are read on the head and passed to the replicas through `Chat.bind()`.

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

As for chat, set these in the application's `runtime_env` `env_vars`; they are read on the head and passed to the replicas through `Meeting.bind()`.
