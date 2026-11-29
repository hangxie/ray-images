"""Ray Serve speech-to-text: Whisper (transformers on CUDA) behind OpenAI's transcription API.

Routes carry `/v1` themselves, so the app mounts at `/` with its recording page (stt.html) there. `/v1/audio/stream`
is a live-transcription WebSocket for serve_meeting.
"""

import asyncio
import email.parser
import email.policy
import html
import io
import json
import logging
import os
import re
import time
import unicodedata
import zlib
from math import gcd
from pathlib import Path
from typing import cast

import numpy as np
import scipy.signal
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from ray import serve
from starlette.exceptions import HTTPException

from caller_log import CallerLog
from diarization import Diarizer

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT.parent / "VERSION"  # written by the image build, shared by all the apps
VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "dev"
SAMPLE_RATE = 16_000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # OpenAI's own limit for /v1/audio/transcriptions
MAX_AUDIO_SECONDS = 300
MAX_TARGET_POSITIONS = 448  # Whisper's decoder positions
WINDOW_FRAMES = 3000  # Whisper's 30 s window in feature frames; longer audio is decoded long-form with timestamps
PARTIAL_SECONDS = 1.0  # how often a live stream previews the text of the piece it is in
LOOP_RATIO = 2.4  # OpenAI Whisper's compression-ratio threshold: text that compresses better is a decoding loop
TOKENS_PER_SECOND = 15  # Whisper's output cap per second of audio: fast speech is under 10, so only loops reach it
LOOP_TEMPERATURE = 0.4  # last retry samples, as OpenAI Whisper's temperature fallback does
MIN_RUN_SECONDS = 1.0  # a shorter speaker run joins its neighbour: noise and timing jitter, not a turn
PROMPT_TOKENS = 160  # previous text kept as Whisper's prompt; Whisper takes at most 223 (half its 448 positions)

logger = logging.getLogger("ray.serve")
REPEATS = re.compile(r"(\S.{1,29}?)(?:\s*\1){4,}", re.DOTALL)  # a 2-30 character run said five or more times


def looping(text):
    """Whether Whisper repeated itself, by OpenAI's test: the UTF-8 text compresses more than LOOP_RATIO."""
    data = text.encode()
    return len(data) > 0 and len(data) / len(zlib.compress(data)) > LOOP_RATIO


def unloop(text):
    """The text with each run repeated five or more times in a row kept once."""
    return REPEATS.sub(r"\1", text)


def joined(words):
    """The text of (seconds, text) words."""
    return "".join(text for _, text in words).strip()


def timed_words(decode, tokens, times):
    """(seconds, text) for Whisper tokens and their start times, merging tokens that split a character."""
    words, unit, start = [], list[int](), 0.0
    for token, at in zip(tokens, times, strict=True):
        start = at if not unit else start
        unit.append(token)
        if "\ufffd" not in (text := decode(unit)):
            words.append((start, text))
            unit = []
    return words


def starts_word(text):
    """Whether a Whisper token begins a word: after a space, or a CJK-style character that needs none.
    Suffixes and punctuation don't, so they stay with the speaker before them."""
    return text[:1].isspace() or (text[:1] != "" and unicodedata.category(text[0]) == "Lo")


def by_speaker(words, turns, seconds):
    """(start, end, text, labels) runs of words in one speaker's turns; a word belongs to the turn it starts in."""
    runs: list[list] = []
    for at, text in words:
        labels = next((labels for _, end, labels in turns if at * SAMPLE_RATE < end), turns[-1][2])
        if runs and (runs[-1][3] == labels or not starts_word(text)):
            runs[-1][2] += text
        else:
            runs.append([at, seconds, text, labels])
            if len(runs) > 1:
                runs[-2][1] = at
    folded: list[list] = []
    for run in runs:  # a short run joins the one before it, or the next if it comes first
        if folded and (run[1] - run[0] < MIN_RUN_SECONDS or folded[-1][3] == run[3]):
            folded[-1][1], folded[-1][2] = run[1], folded[-1][2] + run[2]
        elif folded and len(folded) == 1 and folded[0][1] - folded[0][0] < MIN_RUN_SECONDS:
            folded[0] = [folded[0][0], run[1], folded[0][2] + run[2], run[3]]
        else:
            folded.append(run)
    return [(start, end, text.strip(), labels) for start, end, text, labels in folded if text.strip()]


api = FastAPI()
api.add_middleware(CallerLog)


@api.exception_handler(HTTPException)
async def http_error(request, exc):
    message = "Not found" if exc.status_code == 404 else str(exc.detail)
    return JSONResponse({"error": {"message": message}}, exc.status_code, headers={"Cache-Control": "no-store"})


def reply(status, body, media_type="application/json", headers=None):
    headers = {"Cache-Control": "no-store", **(headers or {})}
    if media_type == "application/json":
        return JSONResponse(body, status, headers=headers)
    return Response(body, status, headers=headers, media_type=media_type)


def error(status, message):
    return reply(status, {"error": {"message": message}})


def settings():
    """Replica settings, read on the head and passed through bind()."""
    return {
        "segmentation": os.environ.get("STT_SEGMENTATION_MODEL"),
        "verification": os.environ.get("STT_VERIFICATION_MODEL"),
        "speaker_threshold": float(os.environ.get("STT_SPEAKER_THRESHOLD", "0.35")),
        "model": os.environ.get("STT_MODEL", "openai/whisper-large-v3-turbo"),
        "model_dir": os.environ.get("STT_MODEL_DIR"),  # local copy of the model; the Hub ID is used when unset
    }


def multipart_fields(content_type, body):
    """Form fields of a multipart/form-data body: name -> bytes. Stdlib only, so no python-multipart is needed."""
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body
    )
    if not message.is_multipart():
        raise ValueError("Request must be multipart/form-data")
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
        for part in message.iter_parts()
    }


def load_audio(data):
    """Mono float32 at 16 kHz from any format libsndfile reads (WAV, FLAC, OGG, MP3)."""
    import soundfile as sf

    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Unsupported or corrupt audio: {exc}") from exc
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        common = gcd(rate, SAMPLE_RATE)
        audio = scipy.signal.resample_poly(audio, SAMPLE_RATE // common, rate // common).astype(np.float32)
    return audio


class Segmenter:
    """Cuts a live 16 kHz stream into pieces for Whisper at short pauses, so text keeps up with long speech.

    `probability` scores each 32 ms frame (Silero VAD): speech from SPEECH, quiet below QUIET, and runs under
    `min_run_seconds` ignored. After `min_seconds`, `pause_seconds` of quiet ends a piece; at `max_seconds` it ends
    at the least speech-like frame. Pieces are trimmed to speech plus `margin_seconds` and dropped under
    `min_speech_seconds` (Whisper invents text from silence). `paragraph_seconds` without speech starts a paragraph.
    """

    FRAME = 512  # the frame Silero VAD takes at 16 kHz
    SPEECH, QUIET = 0.5, 0.35

    def __init__(
        self,
        probability,
        min_seconds=5.0,
        max_seconds=15.0,
        pause_seconds=0.25,
        paragraph_seconds=2.0,
        min_speech_seconds=0.3,
        margin_seconds=0.3,
        min_run_seconds=0.25,
    ):
        def frames(seconds):
            return max(1, int(np.ceil(seconds * SAMPLE_RATE / self.FRAME - 1e-6)))

        self.probability = probability
        self.min_frames, self.max_frames = frames(min_seconds), frames(max_seconds)
        self.pause_frames, self.margin_frames = frames(pause_seconds), frames(margin_seconds)
        self.min_speech_frames, self.paragraph_seconds = frames(min_speech_seconds), paragraph_seconds
        self.min_run_frames = frames(min_run_seconds)
        self.audio = np.zeros(0, dtype=np.float32)  # the current piece, starting on a frame boundary
        self.scores: list[float] = []  # speech probability of each whole frame of the current piece
        self.start = 0  # stream sample where the current piece starts
        self.last_speech: float | None = None  # stream time where the previous piece's speech ended
        self.cuts = 0  # pieces ended so far, with or without speech
        self.frames = self.speech_frames = 0  # for the stream's log line
        self.peak = 0.0

    def speech(self, score):
        return score >= self.SPEECH

    def voiced(self, scores):
        """Indexes of the frames in runs of speech at least `min_run_seconds` long."""
        found, run = [], []
        for i, score in enumerate([*scores, 0.0]):
            if self.speech(score):
                run.append(i)
                continue
            if len(run) >= self.min_run_frames:
                found += run
            run = []
        return found

    def feed(self, samples):
        """Pieces completed by `samples`: dicts with start, end, audio, and paragraph."""
        self.audio = np.concatenate([self.audio, np.asarray(samples, dtype=np.float32)])
        pieces = []
        while len(self.audio) >= (len(self.scores) + 1) * self.FRAME:
            i = len(self.scores)
            frame = self.audio[i * self.FRAME : (i + 1) * self.FRAME]
            score = float(self.probability(frame))
            self.scores.append(score)
            self.frames, self.speech_frames = self.frames + 1, self.speech_frames + self.speech(score)
            self.peak = max(self.peak, float(np.sqrt(np.mean(np.square(frame)))))
            n = len(self.scores)
            if n >= self.min_frames and all(v < self.QUIET for v in self.scores[-self.pause_frames :]):
                pieces += self.cut(n)
            elif n >= self.max_frames:
                pieces += self.cut(self.min_frames + int(np.argmin(self.scores[self.min_frames :])) + 1)
        return pieces

    def flush(self):
        """The rest of the stream as a last piece, if it has speech."""
        return self.cut(len(self.scores), whole=True)

    def current(self):
        """The piece so far, trimmed at the front as cut() will, for a preview of its text; None without speech.
        `cuts` tells whether the piece has ended since."""
        voiced = self.voiced(self.scores)
        if len(voiced) < self.min_speech_frames:
            return None
        first = max(0, voiced[0] - self.margin_frames) * self.FRAME
        return {"start": (self.start + first) / SAMPLE_RATE, "audio": self.audio[first:], "cuts": self.cuts}

    def cut(self, frames, whole=False):
        end = len(self.audio) if whole else frames * self.FRAME
        audio, scores, start = self.audio[:end], self.scores[:frames], self.start
        self.audio, self.scores, self.start = self.audio[end:], self.scores[frames:], start + end
        self.cuts += 1
        voiced = self.voiced(scores)
        if len(voiced) < self.min_speech_frames:
            return []
        first = max(0, voiced[0] - self.margin_frames) * self.FRAME
        last = min(len(audio), (voiced[-1] + 1 + self.margin_frames) * self.FRAME)
        speech_start = (start + voiced[0] * self.FRAME) / SAMPLE_RATE
        paragraph = self.last_speech is None or speech_start - self.last_speech >= self.paragraph_seconds
        self.last_speech = (start + (voiced[-1] + 1) * self.FRAME) / SAMPLE_RATE
        piece = {
            "start": (start + first) / SAMPLE_RATE,
            "end": (start + last) / SAMPLE_RATE,
            "audio": audio[first:last],
        }
        return [{**piece, "paragraph": paragraph}]


def control(message):
    """The type of a text message on the stream; anything that isn't a JSON object has none."""
    try:
        body = json.loads(message)
    except ValueError:
        return None
    return body.get("type") if isinstance(body, dict) else None


@serve.deployment(
    ray_actor_options={"num_gpus": 1},
    num_replicas=int(os.environ.get("STT_NUM_REPLICAS", "1")),
    # Live streams hold their requests, so several run at once; self.gpu serializes transcriptions.
    max_ongoing_requests=int(os.environ.get("STT_MAX_ONGOING_REQUESTS", "16")),
    max_queued_requests=int(os.environ.get("STT_MAX_QUEUED_REQUESTS", "8")),
)
@serve.ingress(api)
class STT:
    def __init__(self, settings):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE

        self.model_id = settings["model"]
        path = settings["model_dir"] or self.model_id
        logger.info("Loading %s from %s", self.model_id, path)
        self.processor = WhisperProcessor.from_pretrained(path)
        self.model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float16).to("cuda:0").eval()
        self.languages, self.language_codes = LANGUAGES, TO_LANGUAGE_CODE
        self.id_to_language = {i: token.strip("<|>") for token, i in self.model.generation_config.lang_to_id.items()}
        self.device = f"{torch.cuda.get_device_name(0)} / CUDA {torch.version.cuda}"
        self.gpu = asyncio.Lock()
        self.diarizer = None
        if settings["segmentation"]:
            if not settings["verification"]:
                raise ValueError("STT_SEGMENTATION_MODEL needs STT_VERIFICATION_MODEL")
            self.diarizer = Diarizer(settings["segmentation"], settings["verification"], settings["speaker_threshold"])
        # Warm up so the first real request does not pay for CUDA kernel selection.
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), None, "Warm up.")
        logger.info("STT ready; %.2f GB CUDA allocated", torch.cuda.memory_allocated() / 1e9)

    @api.get("/")
    def page(self):
        page = (ROOT / "stt.html").read_text().replace("{{VERSION}}", html.escape(VERSION))
        return reply(200, page.encode(), "text/html; charset=utf-8")

    @api.get("/v1/health")
    def health(self):
        # languages: Whisper's, English name (and aliases such as mandarin) -> code, for serve_meeting's menu
        status = {"status": "ok", "version": VERSION, "model": self.model_id, "device": self.device}
        return reply(200, {**status, "languages": self.language_codes})

    @api.get("/v1/models")
    def models(self):
        return reply(200, {"object": "list", "data": [{"id": self.model_id, "object": "model", "owned_by": "local"}]})

    @api.post("/v1/audio/transcriptions")
    async def transcriptions(self, request: Request):
        try:
            body = await request.body()
            if not 0 < len(body) <= MAX_UPLOAD_BYTES:
                raise ValueError(f"Request must be between 1 and {MAX_UPLOAD_BYTES} bytes")
            fields = multipart_fields(request.headers.get("content-type", ""), body)
            if not fields.get("file"):
                raise ValueError("Missing audio file field")
            response_format = (fields.get("response_format") or b"json").decode()
            if response_format not in ("json", "verbose_json", "text"):
                raise ValueError("response_format must be json, verbose_json, or text")
            language = self.language((fields.get("language") or b"").decode())
            audio = load_audio(fields["file"])
            duration = audio.size / SAMPLE_RATE
            if not 0 < duration <= MAX_AUDIO_SECONDS:
                raise ValueError(f"Audio must be between 0 and {MAX_AUDIO_SECONDS} seconds")
        except (ValueError, TypeError, UnicodeDecodeError, RuntimeError) as exc:
            return error(400, str(exc))
        try:
            started = time.perf_counter()
            words, language = await self.run(audio, language)
            text = joined(words)
            elapsed = time.perf_counter() - started
        except Exception as exc:
            logger.exception("Transcription failed")
            return error(500, str(exc))
        headers = {
            "X-Transcribe-Seconds": f"{elapsed:.2f}",
            "X-Audio-Seconds": f"{duration:.2f}",
            "X-RTF": f"{elapsed / duration:.3f}",
        }
        if response_format == "text":
            return reply(200, text.encode(), "text/plain; charset=utf-8", headers)
        return reply(
            200,
            {"text": text, "language": self.languages.get(language, language), "duration": round(duration, 2)},
            headers=headers,
        )

    @api.websocket("/v1/audio/stream")
    async def stream(self, websocket: WebSocket):
        """Live transcription of one long recording.

        In: 16 kHz mono 16-bit LE PCM as binary messages, then `{"type": "stop"}`. Out: a `segment` (start, end,
        text, language, paragraph, seconds) per piece with text, `error` for a failed piece, then `done`. Each piece
        is prompted with the text before it and keeps the first piece's language. A `partial` (start, text) previews
        the running piece about every PARTIAL_SECONDS when the GPU is free; its `segment` replaces it.
        """
        await websocket.accept()
        try:
            language = self.language(websocket.query_params.get("language", ""))
        except ValueError as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(1008)
            return
        segmenter, pieces = Segmenter(self.detector()), asyncio.Queue[dict | None]()
        state = {"language": language, "context": ""}
        counts = {"pieces": 0, "segments": 0, "partials": 0}

        profiles: list[np.ndarray] = []

        async def speakers(diarizer, audio):
            try:  # on CPU, alongside Whisper on the GPU
                return await asyncio.to_thread(diarizer.turns, audio, profiles)
            except Exception:
                logger.exception("Speaker analysis failed; the piece goes unlabelled")
                return None

        async def transcriber():
            while (piece := await pieces.get()) is not None:
                counts["pieces"] += 1
                audio, seconds = piece["audio"], len(piece["audio"]) / SAMPLE_RATE
                started = time.perf_counter()
                turns = asyncio.create_task(speakers(self.diarizer, audio)) if self.diarizer else None
                try:
                    # Whisper hears the whole piece, so no words are lost at speaker changes; its word times place them.
                    words, found = await self.run(audio, state["language"], state["context"], timed=True)
                except Exception as exc:
                    logger.exception("Transcription failed")
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue
                finally:
                    found_turns = await turns if turns is not None else None
                elapsed = time.perf_counter() - started
                if not (text := joined(words)):
                    continue
                state["language"], state["context"] = found, f"{state['context']} {text}".strip()[-2000:]
                runs = by_speaker(words, found_turns, seconds) if found_turns else [(0, seconds, text, {})]
                paragraph = piece["paragraph"]
                for start, end, run_text, labels in runs:
                    event = {
                        "type": "segment",
                        "start": round(piece["start"] + start, 2),
                        "end": round(piece["start"] + end, 2),
                    }
                    event |= {"text": run_text, "language": self.languages.get(found, found), "paragraph": paragraph}
                    await websocket.send_json({**event, **labels, "seconds": round(elapsed, 2)})
                    counts["segments"] += 1
                    paragraph = False

        async def preview(current):
            try:
                words, _ = await self.run(current["audio"], state["language"], state["context"])
            except Exception:
                logger.exception("Preview failed")
                return
            text = joined(words)
            if text and segmenter.cuts == current["cuts"]:  # the piece is still going
                await websocket.send_json({"type": "partial", "start": round(current["start"], 2), "text": text})
                counts["partials"] += 1

        worker = asyncio.create_task(transcriber())
        partial: asyncio.Task | None = None
        previewed = 0  # stream sample of the last preview
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    data = message["bytes"]
                    samples = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
                    for piece in segmenter.feed(samples):
                        pieces.put_nowait(piece)
                    received = segmenter.start + len(segmenter.audio)
                    idle = (partial is None or partial.done()) and pieces.empty() and not self.gpu.locked()
                    if idle and received - previewed >= PARTIAL_SECONDS * SAMPLE_RATE:
                        previewed = received
                        if (current := segmenter.current()) is not None:
                            partial = asyncio.create_task(preview(current))
                elif control(message.get("text") or "") == "stop":
                    if partial is not None:
                        partial.cancel()
                    for piece in segmenter.flush():
                        pieces.put_nowait(piece)
                    pieces.put_nowait(None)
                    await worker
                    await websocket.send_json({"type": "done"})
                    await websocket.close()
                    break
        except Exception:
            logger.exception("Live transcription failed")
        finally:
            worker.cancel()
            if partial is not None:
                partial.cancel()
            logger.info(
                "Stream ended: %.1f s of audio, %.0f%% speech, %d pieces, %d with text, %d previews, peak %.1f dBFS",
                (segmenter.start + len(segmenter.audio)) / SAMPLE_RATE,
                100 * segmenter.speech_frames / max(1, segmenter.frames),
                counts["pieces"],
                counts["segments"],
                counts["partials"],
                20 * np.log10(segmenter.peak + 1e-9),
            )

    def detector(self):
        """Per-stream Silero VAD (it keeps state): a speech probability per 32 ms frame, on CPU."""
        import torch
        from silero_vad import load_silero_vad

        model = load_silero_vad()

        def probability(frame):
            with torch.no_grad():
                return model(torch.from_numpy(np.ascontiguousarray(frame)), SAMPLE_RATE).item()

        return probability

    def language(self, value):
        """Whisper's language code for a code or English name, or None (detect) when empty."""
        language = value.strip().lower() or None
        if language is not None:
            language = self.language_codes.get(language, language)
            if language not in self.languages:
                raise ValueError(f"Unknown language: {language}")
        return language

    async def run(self, audio, language, prompt="", timed=False):
        async with self.gpu:
            work = asyncio.ensure_future(asyncio.to_thread(self.checked, audio, language, prompt, timed))
            try:
                return await asyncio.shield(work)
            except asyncio.CancelledError:  # e.g. the stream closed; the thread can't be stopped, so keep the GPU
                await asyncio.wait([work])
                raise

    def checked(self, audio, language, prompt="", timed=False):
        """transcribe(), retried if Whisper looped: without the prompt (it often seeds the loop), then sampling at
        LOOP_TEMPERATURE. A loop left after that is kept once, so it reaches neither the transcript nor the next
        piece's prompt."""
        attempts = (
            [(prompt, 0.0), ("", 0.0), ("", LOOP_TEMPERATURE)]
            if prompt.strip()
            else [("", 0.0), ("", LOOP_TEMPERATURE)]
        )
        for given, temperature in attempts:
            words, found = self.transcribe(audio, language, given, timed=timed, temperature=temperature)
            if not looping(text := joined(words)):
                return words, found
            logger.warning(
                "Whisper looped (%d chars, %s prompt, temperature %.1f)",
                len(text),
                "with" if given else "no",
                temperature,
            )
        return [(words[0][0], unloop(text))], found

    def transcribe(self, audio, language, prompt="", timed=False, temperature=0.0):
        """(seconds, text) words and the language code (detected from the first 30 s if not given); `prompt` is the
        text before. `timed` times each word from Whisper's cross-attention, up to 30 s; otherwise the text is one word
        at 0. Up to 30 s, output is capped at TOKENS_PER_SECOND of audio, so a loop ends early."""
        import torch

        extract = self.processor.feature_extractor  # type: ignore[attr-defined]  # set by ProcessorMixin
        inputs = extract(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            truncation=False,
            padding="longest",
            return_attention_mask=True,
        )
        long_form = inputs.input_features.shape[-1] > WINDOW_FRAMES
        if not long_form:  # short audio is padded to the 30 s window the model was trained on
            inputs = extract(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        features = inputs.input_features.to("cuda:0", torch.float16)
        prompt_ids = None
        if prompt.strip():  # <|startofprev|> and the end of the text
            ids = self.processor.get_prompt_ids(prompt, return_tensors="pt")  # type: ignore[attr-defined]
            prompt_ids = torch.cat([ids[:1], ids[1:][-PROMPT_TOKENS:]]).to("cuda:0")
        with torch.inference_mode():
            if language is None:
                detected = self.model.detect_language(input_features=features[..., :WINDOW_FRAMES])
                language = self.id_to_language[int(detected[0])]
            options = {"do_sample": True, "temperature": temperature} if temperature > 0 else {}
            if not long_form:  # with the prompt and 4 start tokens, inside Whisper's 448 positions
                cap = MAX_TARGET_POSITIONS - 4 - (len(prompt_ids) if prompt_ids is not None else 0)
                options["max_new_tokens"] = min(cap, int(audio.size / SAMPLE_RATE * TOKENS_PER_SECOND) + 16)
            timed = timed and not long_form
            tokens = self.model.generate(
                features,
                attention_mask=inputs.attention_mask.to("cuda:0"),
                language=language,
                task="transcribe",
                return_timestamps=long_form,
                return_token_timestamps=timed,
                prompt_ids=prompt_ids,
                **options,
            )
        decode = self.processor.tokenizer.decode  # type: ignore[attr-defined]  # set by ProcessorMixin
        if not timed:
            return [(0.0, decode(tokens[0], skip_special_tokens=True).strip())], language
        times = tokens["token_timestamps"][0].tolist()
        return timed_words(
            lambda unit: decode(unit, skip_special_tokens=True), tokens["sequences"][0].tolist(), times
        ), language


# mypy ignores class decorators (python/mypy#3135)
app = cast(serve.Deployment, STT).bind(settings())
