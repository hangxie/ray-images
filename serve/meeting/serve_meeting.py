"""Ray Serve meeting notes with live CPU segmentation and remote Whisper transcription."""

import asyncio
import html
import io
import json
import logging
import os
import time
import wave
from pathlib import Path
from typing import cast

import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse, Response
from ray import serve
from starlette.exceptions import HTTPException

from caller_log import CallerLog
from diarization import Diarizer
from speech_languages import LANGUAGES, TO_LANGUAGE_CODE

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT.parent / "VERSION"  # written by the image build, shared by all the apps
VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "dev"
SAMPLE_RATE = 16000
PARTIAL_SECONDS = 1.0
# Whisper's decoder holds 448 tokens, prompt included. English and Mandarin stay under 0.45 tokens per UTF-8 byte,
# so 400 bytes keeps the prompt under half of that and leaves room for a 30 s piece's text.
CONTEXT_BYTES = 400
# Whisper sometimes ends at once after a long prompt, though the audio is speech; the retry sends this much of it.
RETRY_BYTES = 100
MIN_TURN_SECONDS = 0.5
# Whisper misdetects language on very short clips; auto-detect only runs from this length up.
MIN_DETECT_SECONDS = 2.0

logger = logging.getLogger("ray.serve")
api = FastAPI()
api.add_middleware(CallerLog)


@api.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse(
        {"error": "Not found" if exc.status_code == 404 else str(exc.detail)},
        exc.status_code,
        headers={"Cache-Control": "no-store"},
    )


def reply(status, body, media_type="application/json"):
    headers = {"Cache-Control": "no-store"}
    if media_type == "application/json":
        return JSONResponse(body, status, headers=headers)
    return Response(body, status, headers=headers, media_type=media_type)


def context_tail(text, limit=CONTEXT_BYTES):
    """The end of `text` that fits `limit` bytes of a Whisper prompt, without a split character at its start."""
    return text.encode()[-limit:].decode(errors="ignore").lstrip()


def settings():
    """Replica settings, read on the head and passed through bind()."""
    env = os.environ.get
    return {
        "segmentation": env("MEETING_SEGMENTATION_MODEL"),
        "verification": env("MEETING_VERIFICATION_MODEL"),
        "speaker_threshold": float(env("MEETING_SPEAKER_THRESHOLD", "0.5")),
        "stt_url": env("MEETING_STT_URL", "http://localhost:8000/v1").rstrip("/"),
        "stt_token": env("MEETING_STT_TOKEN", ""),  # sent as `Authorization: Bearer`; empty sends none
    }


def auth(token):
    return {"Authorization": f"Bearer {token.strip()}"} if token else {}


def speaker_parts(audio, turns):
    """(offset, audio, labels) to transcribe: one per speaker turn, or the whole piece without turns.

    A turn under MIN_TURN_SECONDS is too short for Whisper alone; it joins its neighbour and the longer one's labels.
    """
    if not turns:
        return [(0, audio, {})]
    shortest = MIN_TURN_SECONDS * SAMPLE_RATE
    parts: list[tuple[int, int, dict]] = []
    for start, end, labels in turns:
        if parts and (end - start < shortest or parts[-1][1] - parts[-1][0] < shortest or parts[-1][2] == labels):
            first, last, kept = parts.pop()
            parts.append((first, end, kept if last - first >= end - start else labels))
        else:
            parts.append((start, end, labels))
    return [(start, audio[start:end], labels) for start, end, labels in parts]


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
    num_replicas=int(os.environ.get("MEETING_NUM_REPLICAS", "1")),
    # Meetings mostly wait on STT, so a replica holds many.
    max_ongoing_requests=int(os.environ.get("MEETING_MAX_ONGOING_REQUESTS", "16")),
)
@serve.ingress(api)
class Meeting:
    def __init__(self, settings):
        import httpx

        self.config = settings
        self.whisper = httpx.AsyncClient(timeout=120)
        self.diarizer = None
        if settings["segmentation"] or settings["verification"]:
            if not (settings["segmentation"] and settings["verification"]):
                raise ValueError("Set both meeting speaker model paths")
            self.diarizer = Diarizer(settings["segmentation"], settings["verification"], settings["speaker_threshold"])

    @api.get("/")
    async def page(self):
        languages = TO_LANGUAGE_CODE
        page = (ROOT / "meeting.html").read_text().replace("{{VERSION}}", html.escape(VERSION))
        page = page.replace("{{LANGUAGES}}", json.dumps(languages, sort_keys=True).replace("</", "<\\/"))
        return reply(200, page.encode(), "text/html; charset=utf-8")

    @api.get("/health")
    def health(self):
        return reply(200, {"status": "ok", "version": VERSION, "stt": self.config["stt_url"]})

    @api.websocket("/api/stream")
    async def stream(self, websocket: WebSocket):
        """Live transcription of one long recording or uploaded audio stream.

        In: 16 kHz mono 16-bit LE PCM as binary messages, then `{"type": "stop"}`. Out: a `segment` (start, end,
        text, language, paragraph, seconds) per piece with text, `error` for a failed piece, then `done`. Without a
        fixed language, parts of at least MIN_DETECT_SECONDS detect their own language and shorter ones reuse the last;
        each part is prompted with prior text in that language. A `partial` (start, text) previews the running piece
        about every PARTIAL_SECONDS while no final piece is queued; its `segment` replaces it. Pass `previews=0` to
        skip previews.
        """
        await websocket.accept()
        value = websocket.query_params.get("language", "").strip().lower()
        language = TO_LANGUAGE_CODE.get(value, value) or None
        if language and language not in LANGUAGES:
            await websocket.send_json({"type": "error", "message": f"Unknown language: {language}"})
            await websocket.close(1008)
            return
        previews = websocket.query_params.get("previews", "1") != "0"
        segmenter, pieces = Segmenter(await asyncio.to_thread(self.detector)), asyncio.Queue[dict | None](maxsize=8)
        fixed = language
        last_language: str | None = language
        contexts: dict[str | None, str] = {}
        counts = {"pieces": 0, "segments": 0, "partials": 0}

        profiles: list[np.ndarray] = []

        async def speakers(diarizer, audio):
            try:  # on CPU
                return await asyncio.to_thread(diarizer.turns, audio, profiles)
            except Exception:
                logger.exception("Speaker analysis failed; the piece goes unlabelled")
                return None

        async def transcriber():
            nonlocal last_language
            while (piece := await pieces.get()) is not None:
                counts["pieces"] += 1
                started = time.perf_counter()
                turns = await speakers(self.diarizer, piece["audio"]) if self.diarizer else None
                paragraph = piece["paragraph"]
                # One Whisper request per speaker turn, so text never spans a change of speaker; the prompt carries
                # the words before it.
                for offset, audio, labels in speaker_parts(piece["audio"], turns):
                    req_lang = fixed or (None if len(audio) >= MIN_DETECT_SECONDS * SAMPLE_RATE else last_language)
                    prompt = contexts.get(req_lang or last_language, "")
                    try:
                        segments, found = await self.transcribe(audio, req_lang, prompt, timed=True)
                        # A prompt from the previous language can bias the new one; retry once with its own context.
                        if req_lang is None and prompt and found and found != last_language:
                            prompt = contexts.get(found, "")
                            segments, found = await self.transcribe(audio, found, prompt, timed=True)
                        short = context_tail(prompt, RETRY_BYTES)
                        if not any(t for _, _, t in segments) and short != prompt:
                            segments, found = await self.transcribe(audio, found or req_lang, short, timed=True)
                    except Exception as exc:
                        logger.exception("Transcription failed")
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        continue
                    elapsed = time.perf_counter() - started
                    text = " ".join(text.strip() for _, _, text in segments).strip()
                    if not text:
                        continue
                    last_language = found
                    contexts[found] = context_tail(f"{contexts.get(found, '')} {text}".strip())
                    begin = piece["start"] + offset / SAMPLE_RATE
                    for start, end, run_text in segments:
                        event = {"type": "segment", "start": round(begin + start, 2), "end": round(begin + end, 2)}
                        event |= {"text": run_text, "language": LANGUAGES.get(found, found), "paragraph": paragraph}
                        await websocket.send_json({**event, **labels, "seconds": round(elapsed, 2)})
                        counts["segments"] += 1
                        paragraph = False

        async def preview(current):
            try:
                lang = fixed or last_language
                segments, _ = await self.transcribe(current["audio"], lang, contexts.get(lang, ""))
            except Exception:
                logger.exception("Preview failed")
                return
            text = " ".join(text for _, _, text in segments).strip()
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
                    for piece in await asyncio.to_thread(segmenter.feed, samples):
                        await pieces.put(piece)
                    received = segmenter.start + len(segmenter.audio)
                    idle = (partial is None or partial.done()) and pieces.empty()
                    if previews and idle and received - previewed >= PARTIAL_SECONDS * SAMPLE_RATE:
                        previewed = received
                        if (current := segmenter.current()) is not None:
                            partial = asyncio.create_task(preview(current))
                elif control(message.get("text") or "") == "stop":
                    if partial is not None:
                        partial.cancel()
                    for piece in await asyncio.to_thread(segmenter.flush):
                        await pieces.put(piece)
                    await pieces.put(None)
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
            await asyncio.gather(worker, *([partial] if partial else []), return_exceptions=True)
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

    async def transcribe(self, audio, language, prompt="", timed=False):
        wav = io.BytesIO()
        with wave.open(wav, "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
            output.writeframes(np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes())
        fields = {"model": "whisper", "response_format": "verbose_json"}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        response = await self.whisper.post(
            self.config["stt_url"] + "/audio/transcriptions",
            headers=auth(self.config["stt_token"]),
            data=fields,
            files={"file": ("speech.wav", wav.getvalue(), "audio/wav")},
        )
        response.raise_for_status()
        result = response.json()
        found = result.get("language") or language
        found = TO_LANGUAGE_CODE.get(found, found)
        segments = result.get("segments") if timed else None
        if segments:
            duration = len(audio) / SAMPLE_RATE
            return [
                (max(0, seg["start"]), min(duration, seg["end"]), seg["text"].strip())
                for seg in segments
                if seg["text"].strip() and max(0, seg["start"]) < min(duration, seg["end"])
            ], found
        return [(0.0, len(audio) / SAMPLE_RATE, result["text"].strip())], found


app = cast(serve.Deployment, Meeting).bind(settings())
