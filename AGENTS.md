# AGENTS.md

Two container images for the homelab Ray clusters: `hangxie/ray-vllm` (Ray with vLLM, vLLM-Omni, and built-in STT/TTS web UIs for GPU inference) and `hangxie/ray-voice` (CPU Ray Serve app for meeting notes and CPU voice encoding). `README.md` says what they contain and why. CI runs `make check`; GPU behavior is only testable on the homelab cluster.

## Layout

- `docker/vllm/Dockerfile`, `docker/voice/Dockerfile` — one per image, both built from the repository root.
- `serve/meeting/` — meeting notes Serve app (`serve_meeting:app`), `serve/speech/` — STT and TTS web consoles attached to `vllm serve` at `GET /` in `hangxie/ray-vllm`, and `serve/common/` for shared code.
- `scripts/` — FlashInfer pruning for the vLLM image; `scripts/check_markdown.py` enforces the Markdown rules below; `txt2mp3.py`/`txt2m4b.py` (with `tts_client.py`) narrate text through TTS and run outside the image.
- `tests/` — CPU pytest suite. `pyproject.toml`/`uv.lock` are the dev environment only, not an image.

## Rules

- **Two images, one environment each.** Each Ray cluster runs one image on its head and workers. Both images use the same `RAY_VERSION` (`tests/test_pins.py`).
- **Dependency checks.** `pip check` must pass in both images. No `--no-deps` or dropped dependencies to save space. In the voice image, keep torch/torchaudio at their `ARG`s on every install so nothing replaces them.
- **Layer order.** Big, rarely changing layers first (vLLM and FlashInfer; torch in the voice image), Serve apps last.
- **Serve app imports.** The head imports every app to build it, and meeting replicas are CPU-only, so module-level imports are limited to stdlib, numpy, scipy, fastapi, ray and websockets; import `torch`, `torchaudio`, `onnxruntime`, `silero_vad` inside the replica. Nothing unpicklable at module level (e.g. `threading.local`): Serve pickles the FastAPI app.
- **Replica settings go through `bind()`.** Read settings on the head (`settings()`) and pass them to `.bind()`; module-level globals must not decide replica behavior. Don't give a deployment its own `runtime_env`: it replaces the application's, so replicas would lose its `env_vars` (e.g. `HF_HUB_OFFLINE`).
- **Target GPUs.** The vLLM image's FlashInfer modules are pruned to `FLASHINFER_KEEP_ARCHS` (default `8.6`, the RTX 3050s); widen it before deploying elsewhere.
- **HTTP surface.** TTS and STT speak OpenAI's APIs (`/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`) for OpenAI clients and serve their own web UIs at `GET /`; this repo's own clients (the consoles, meeting notes, `scripts/tts_client.py`) use those APIs too and change with them in the same PR. Meeting owns the browser WebSocket at `/api/stream`.
- **No auth in the image.** The deployment authenticates in front of the Serve apps; apps only log the identity headers it sets.
- **Versions and labels.** Both images share one version stream. Test candidates are image tags `vX.Y.Z-rcN` only. A release is git tag `vX.Y.Z` on the merged commit plus both images rebuilt from cache with `VERSION=vX.Y.Z`, so only the version label (and each image's `serve/VERSION`) differ from the tested rc; the release notes say which image changed.
- **Fix in place.** No parallel versions, shims, or `v2` copies.
- **Comments.** Only where the code can't speak for itself: one terse line on why, as a fragment, not a story. Docstrings are a one-line summary plus anything surprising. Longer rationale goes in `README.md`.
- **Docs.** `README.md` records *why* for non-obvious choices. Markdown prose has no hard line breaks (one line per paragraph or list item) and no tabs.
- **Commits.** Imperative subject under 72 chars, body at most one line; rationale, testing and `Closes #N` go in the PR. No AI/agent attribution anywhere.

## Commands

```bash
make dev                         # .venv from uv.lock
make format                      # ruff format + fixes
make check                       # lint + tests (CI)
make lock                        # after changing pyproject.toml
make build VERSION=v0.4.0-rc1    # both images; build-vllm/build-voice for one. Default tag: git describe --tags
podman push localhost/hangxie/ray-voice:<tag> docker.io/hangxie/ray-voice:<tag>
```

## Change workflow

1. Branch off `main`; `make check` passes, with CPU tests for what changed.
2. `make build`; its dependency and import checks must pass.
3. Validate runtime changes (models, generation, CUDA, Python environments) on the cluster via `vX.Y.Z-rcN` images; list what was and wasn't validated in the PR.
4. After merge, release: tag, rebuild with `VERSION=vX.Y.Z`, push, and put cluster measurements (RTF, peak CUDA memory, image size) in the GitHub release notes.

## Testing

- The uv environment mirrors the voice image's pins; `tests/test_pins.py` fails when they drift from `docker/voice/Dockerfile`.
- HTTP tests drive the real FastAPI routes with a hand-built replica (`object.__new__`) through Serve's `get_current_servable_instance` dependency; only the model is faked. Page scripts run in node against fake browser APIs and skip without node; extend them when a page changes.
- Not covered on CPU: GPU model loading, inference, and live browser acceptance.

## Gotchas

- Image builds on Apple Silicon run under qemu, where the base image's `pyarrow` segfaults (breaking `ray.serve` imports), so build-time checks set `sys.modules['pyarrow'] = None`. Ray doesn't start inside the emulated image, but Serve runs natively from the dev `.venv` (`serve run serve_meeting:app` with the `serve/*` dirs on `PYTHONPATH`; keep `RAY_TMPDIR` short, sockets are capped at 103 bytes).
- Podman reuses the final `LABEL` layer when only `VERSION` changes, hence the Makefile's `--label`. Local images are `localhost/<name>`; `podman push docker.io/<name>` fails with "image not known" yet exits 0, so push with explicit source and destination.
- The Podman VM disk fills fast with ~13 GB images; a failed layer commit reports "no space".
- `.dockerignore` (shared by both Dockerfiles) excludes everything they don't copy (above all `.venv`); add new paths there.
- Deleting files in a later layer doesn't shrink the image; prune in the same `RUN` as the install.
- A cache-less rebuild re-resolves unpinned packages and re-uploads all ~6 GB; compare package versions with the previous image first.
