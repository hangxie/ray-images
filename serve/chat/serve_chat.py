"""Ray Serve voice chat: speech -> STT -> streamed LLM reply -> TTS per sentence, streamed back to the browser.

`GET /` (chat.html), `GET /health`, `GET /api/voices`, `POST /api/chat` (a recording as MediaRecorder made it, or text;
NDJSON events back, audio as `pcm` or `opus`),
`POST /api/compact` (the conversation folded into a summary). STT, the LLM and TTS are OpenAI-style URLs, so replicas
are CPU-only. Worker threads call them; an interrupt shuts their sockets. `GET /tts/` and `GET /stt/` are consoles for
the TTS and STT APIs, relayed under the same prefixes.
"""

import asyncio
import base64
import contextlib
import html
import http.client
import io
import json
import logging
import os
import queue
import re
import select
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ray import serve
from starlette.exceptions import HTTPException

from caller_log import CallerLog
from speech_languages import LANGUAGES

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT.parent / "VERSION"  # written by the image build, shared by all the apps
VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "dev"
SYSTEM_PROMPT = (
    "You are a friendly voice assistant in a spoken conversation. Reply in the language the user speaks. "
    "Keep answers brief, one to three short sentences, unless asked for more detail. "
    "Your words are read aloud, so use plain spoken sentences only: "
    "no markdown, lists, headings, code, emoji, or URLs. "
    "Write numbers, units, and symbols the way they are said."
)
LANGUAGE_RULE = "Reply in the language of the user's latest message, whatever language earlier turns used."
SUMMARY_HEADING = "Summary of the earlier conversation:"
SUMMARY_REQUEST = (
    "Summarize our conversation so far, with the summary of its earlier part if there is one, as notes for yourself, "
    "to carry it on later without it: what I told you about myself, what we talked about and settled, and anything I "
    "asked you to remember or you promised. "
    "Write plain sentences in the language we mostly used, only the notes, as long as they need to be."
)
SUMMARY_MAX_TOKENS = 1024
KEEP_MESSAGES = 4  # compaction keeps the latest exchanges word for word, so a reply can still refer to them
# Estimate where the LLM reports no usage: about 4 bytes a token in English and 3 in CJK, so it compacts early
BYTES_PER_TOKEN = 3
MAX_REQUEST_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_BYTES = 32 * 1024 * 1024  # a console request: STT's audio file, or TTS's reference audio as base64
BACKEND_TIMEOUT = 120
# how long to wait out a busy TTS (503/429)
TTS_BUSY_WAIT = 20
TTS_BUSY_STATUSES = (429, 503)
TTS_SAMPLE_RATE = 24000  # Omni's pcm rate; its SSE events don't carry one
# What the page can play piece by piece: TTS's PCM as it comes, or Opus this replica encodes it into
CODECS = ("pcm", "opus")
# 32 kb/s: libsndfile's Opus bitrate is (1 - level) * 250 + 6 kb/s; its frames are always 20 ms
OPUS_COMPRESSION = 0.896
# libsndfile writes an Ogg page per 1 s of Opus by default, which would hold each piece back until the next
OPUS_PAGE_MS = 50.0
SFC_SET_OGG_PAGE_LATENCY = 0x1303  # sndfile.h; soundfile has no wrapper
TTS_LANGUAGES = {
    "english",
    "chinese",
    "japanese",
    "korean",
    "german",
    "french",
    "russian",
    "portuguese",
    "spanish",
    "italian",
}
# What the TTS and STT consoles reach through this replica, with its token, by method and engine path; nothing else
CONSOLE_PATHS = {
    "tts": {
        ("GET", "version"),
        ("GET", "openapi.json"),
        ("GET", "v1/models"),
        ("GET", "v1/audio/voices"),
        ("POST", "v1/audio/speech"),
    },
    "stt": {
        ("GET", "version"),
        ("GET", "openapi.json"),
        ("GET", "v1/models"),
        ("POST", "v1/audio/transcriptions"),
        ("POST", "v1/audio/translations"),
    },
}
# Not copied from an engine's answer: they describe that connection, not the content relayed
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "server", "date"}
POOL_IDLE_PER_ORIGIN = 8  # idle keep-alive connections kept per backend; more are closed
DRAIN_TIMEOUT = 5  # how long to wait for the rest of a TTS stream after its `done` before giving up on reuse

# Chunks end at sentence stops (ASCII ones before a space, so "3.14" stays whole), or at a comma when long or
# first, so playback starts sooner. Full-width marks are CJK punctuation (RUF001).
HARD_STOPS = set("。！？；…\n")  # noqa: RUF001
SOFT_STOPS = set(".!?;")
PAUSES = set("，,、：:")  # noqa: RUF001
CLOSERS = set("\"'”’」』）)]")  # noqa: RUF001
TRAILING = CLOSERS | HARD_STOPS | SOFT_STOPS  # kept with the stop they follow, as in "……" or "?!"
FIRST_CHUNK_CHARS = 12
MAX_CHUNK_CHARS = 150
MIN_SPOKEN_CHARS = 2

MARKDOWN = [
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),  # [text](url) -> text
    (re.compile(r"https?://\S+"), ""),
    (re.compile(r"^\s{0,3}(#{1,6}|[-*+]|\d+[.)])\s+", re.M), ""),  # headings, bullets, numbered items
    (re.compile(r"[*_`~#|>]+"), ""),
    (re.compile("[\U0001f000-\U0001faff☀-➿️‍]"), ""),  # emoji and their joiners
    (re.compile(r"\s+"), " "),
]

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


def settings():
    """Replica settings, read on the head and passed through bind()."""
    env = os.environ.get
    return {
        "stt_url": env("CHAT_STT_URL", "http://localhost:5005/v1").rstrip("/"),
        "llm_url": env("CHAT_LLM_URL", "http://localhost:8080/v1").rstrip("/"),
        "llm_model": env("CHAT_LLM_MODEL", "qwen3.5-9b-q8-uncensored"),
        "llm_max_tokens": int(env("CHAT_LLM_MAX_TOKENS", "512")),
        "context_tokens": int(env("CHAT_CONTEXT_TOKENS", "16384")),
        "tts_url": env("CHAT_TTS_URL", "http://localhost:5004/v1").rstrip("/"),
        "voice": env("CHAT_VOICE", ""),
        "system_prompt": env("CHAT_SYSTEM_PROMPT") or SYSTEM_PROMPT,
        # Sent as `Authorization: Bearer` to that backend; empty sends none.
        "tokens": {name: env(f"CHAT_{name}_TOKEN", "") for name in ("STT", "LLM", "TTS")},
    }


def spoken(text):
    """Strip markdown, links and emoji before TTS."""
    for pattern, replacement in MARKDOWN:
        text = pattern.sub(replacement, text)
    return text.strip()


class Chunker:
    """Split streamed LLM text into chunks to synthesize while the rest generates."""

    def __init__(self):
        self.buffer, self.first = "", True

    def feed(self, text, final=False):
        self.buffer += text
        chunks, start = [], 0
        i = 0
        while i < len(self.buffer):
            c, length = self.buffer[i], i + 1 - start
            cut = (
                c in HARD_STOPS
                or (c in SOFT_STOPS and (i + 1 < len(self.buffer) and self.buffer[i + 1].isspace()))
                or (c in PAUSES and length >= (FIRST_CHUNK_CHARS if self.first else MAX_CHUNK_CHARS))
            )
            if cut:
                end = i + 1
                while end < len(self.buffer) and self.buffer[end] in TRAILING:
                    end += 1
                if end == len(self.buffer) and not final:
                    break  # the next token may still continue this run of punctuation
                if len(spoken(self.buffer[start:end])) >= MIN_SPOKEN_CHARS:
                    chunks.append(self.buffer[start:end])
                    start, self.first = end, False
                i = end
            else:
                i += 1
        self.buffer = self.buffer[start:]
        if final and spoken(self.buffer):
            chunks.append(self.buffer)
            self.buffer = ""
        return [chunk for chunk in map(spoken, chunks) if chunk]


class BackendError(Exception):
    def __init__(self, name, status, message):
        super().__init__(f"{name} returned {status}: {message}")
        self.status = status


class Pool:
    """Idle keep-alive backend connections shared by a replica's turns, saving a TLS handshake per call.

    A connection comes back only after its response was read to the end.
    """

    def __init__(self):
        self.idle: dict[tuple[str, str], list[http.client.HTTPConnection]] = {}
        self.lock = threading.Lock()

    def get(self, url, timeout):
        """A connection for `url`'s origin and whether it is a reused one; a new one is not connected yet."""
        parts = urlsplit(url)
        key = (parts.scheme, parts.netloc)
        while True:
            with self.lock:
                connection = self.idle.get(key, []).pop() if self.idle.get(key) else None
            if connection is None:
                cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
                return cls(parts.netloc, timeout=timeout), parts, False
            if alive(connection):
                connection.timeout = timeout
                cast(socket.socket, connection.sock).settimeout(timeout)
                return connection, parts, True
            connection.close()

    def put(self, connection, parts):
        with self.lock:
            idle = self.idle.setdefault((parts.scheme, parts.netloc), [])
            if len(idle) < POOL_IDLE_PER_ORIGIN:
                idle.append(connection)
                return
        connection.close()


def alive(connection):
    """Whether an idle connection can take a request: a readable socket means the server closed it (or sent junk)."""
    sock = connection.sock
    if sock is None:
        return False
    try:
        return not select.select([sock], [], [], 0)[0]
    except (OSError, ValueError):
        return False


# Errors from a pooled connection the server already closed; not timeouts, since the server may still be working.
STALE = (ConnectionError, http.client.BadStatusLine)


def reusable(response):
    return response.isclosed() and not response.will_close


class Turn:
    """One request's pipeline: events for the browser, and the backend connections to cut on interrupt.

    The backend workers are threads; `emit` hands their events to the response's event loop.
    """

    def __init__(self, loop, tokens, pool):
        self.loop, self.tokens, self.pool = loop, tokens, pool
        self.events: asyncio.Queue[dict] = asyncio.Queue()
        self.cancelled = threading.Event()
        # Sockets kept here: http.client drops `connection.sock` on `Connection: close` while the response still reads.
        self.connections: dict[http.client.HTTPConnection, tuple[socket.socket, object]] = {}
        self.lock = threading.Lock()

    def emit(self, **event):
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)

    def request(self, name, url, body, content_type, timeout=BACKEND_TIMEOUT):
        """POST to a backend and return its response once the status is 2xx; the connection is tracked until closed."""
        headers = {"Content-Type": content_type, **auth(self.tokens[name])}
        while True:
            connection, parts, reused = self.pool.get(url, timeout)
            if not reused:
                connection.connect()
            with self.lock:
                if self.cancelled.is_set():
                    connection.close()
                    raise ConnectionAbortedError("turn cancelled")
                self.connections[connection] = (cast(socket.socket, connection.sock), parts)
            try:
                connection.request("POST", parts.path + (f"?{parts.query}" if parts.query else ""), body, headers)
                response = connection.getresponse()
                break
            except (OSError, http.client.HTTPException) as exc:
                self.close(connection)
                # A reused connection the server closed before the request arrived: try again on a new one.
                if not reused or self.cancelled.is_set() or not isinstance(exc, STALE):
                    raise
        if not 200 <= response.status < 300:
            detail = response.read(2000).decode(errors="replace")
            try:
                error = json.loads(detail).get("error", detail)
                detail = error.get("message", detail) if isinstance(error, dict) else error
            except (ValueError, AttributeError):
                pass
            self.close(connection, response)
            raise BackendError(name, response.status, detail)
        return connection, response

    def close(self, connection, response=None):
        """Done with a connection: back to the pool when `response` was read to the end, else closed."""
        with self.lock:
            _, parts = self.connections.pop(connection, (None, None))
            keep = response is not None and parts is not None and reusable(response) and not self.cancelled.is_set()
        if keep:
            self.pool.put(connection, parts)
        else:
            connection.close()

    def cancel(self):
        """Abort every in-flight backend request; TTS drops a synthesis whose client disconnects."""
        with self.lock:
            self.cancelled.set()
            sockets = [sock for sock, _ in self.connections.values()]
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)


def auth(token):
    return {"Authorization": f"Bearer {token.strip()}"} if token else {}


def console_page(name, languages):
    """A console page with its version, shared script and language suggestions filled in."""
    page = (ROOT / name).read_text().replace("{{VERSION}}", html.escape(VERSION))
    page = page.replace("{{CONSOLE}}", (ROOT / "console.js").read_text())
    return page.replace("{{LANGUAGES}}", json.dumps(languages).replace("</", "<\\/"))


def engine_url(base, path):
    """`base` is the engine's API URL, `/v1` included; a path outside `v1/` is from the engine's root."""
    return base + path.removeprefix("v1") if path.startswith("v1/") else f"{base.removesuffix('/v1')}/{path}"


async def relay(config, console, path, request):
    """A console's call to its engine with the replica's token, answered as the engine streams it."""
    import httpx  # replica only: the head never relays

    if (request.method, path) not in CONSOLE_PATHS[console]:
        return reply(404, {"error": "Not found"})
    name = console.upper()
    headers = auth(config["tokens"][name])
    if "content-type" in request.headers:
        headers["Content-Type"] = request.headers["content-type"]
    try:
        body = await read_body(request, MAX_UPLOAD_BYTES) if request.method == "POST" else None
    except ValueError as exc:
        return reply(400, {"error": str(exc)})
    # A client per request: the answer outlives this call, and a shared one would outlive its event loop in tests.
    client = httpx.AsyncClient(timeout=httpx.Timeout(BACKEND_TIMEOUT, connect=10))
    url = engine_url(config[f"{console}_url"], path)
    try:
        answer = await client.send(
            client.build_request(request.method, url, content=body, headers=headers), stream=True
        )
    except httpx.HTTPError as exc:
        await client.aclose()
        return reply(502, {"error": f"{name} unavailable: {exc}"})

    async def relayed():
        try:
            async for data in answer.aiter_raw():
                yield data
        finally:  # also when the browser goes away, which closes the engine's request too
            await answer.aclose()
            await client.aclose()

    kept = {key: value for key, value in answer.headers.items() if key.lower() not in HOP_HEADERS}
    return StreamingResponse(relayed(), answer.status_code, headers=kept)


def tts_get(pool, config, path):
    """GET a JSON document from the TTS service; a non-2xx answer (busy, down) raises BackendError."""
    while True:
        connection, parts, reused = pool.get(config["tts_url"], 10)
        try:
            connection.request("GET", parts.path + path, headers=auth(config["tokens"]["TTS"]))
            response = connection.getresponse()
            body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            if not reused or not isinstance(exc, STALE):
                raise
            continue
        if reusable(response):
            pool.put(connection, parts)
        else:
            connection.close()
        if not 200 <= response.status < 300:
            raise BackendError("TTS", response.status, body[:200].decode(errors="replace"))
        return json.loads(body)


async def read_body(request, limit):
    """The request body, refused past `limit` bytes without holding an oversized upload in memory."""
    too_large = ValueError(f"Request must be between 1 and {limit} bytes")
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > limit):
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise too_large
    if not body:
        raise too_large
    return bytes(body)


def recording_file(audio):
    """A recording's file extension and type, by its container's first bytes."""
    if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        return "wav", "audio/wav"
    if audio[:4] == b"OggS":
        return "ogg", "audio/ogg"
    if audio[:4] == b"\x1a\x45\xdf\xa3":  # EBML, as WebM starts
        return "webm", "audio/webm"
    if audio[4:8] == b"ftyp":
        return "m4a", "audio/mp4"
    raise ValueError("audio must be WebM, Ogg, MP4 or WAV")


def transcribe(config, turn, audio, extension, content_type):
    boundary = uuid.uuid4().hex
    body = b"".join(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.{extension}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            audio,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    connection, response = turn.request(
        "STT", f"{config['stt_url']}/audio/transcriptions", body, f"multipart/form-data; boundary={boundary}"
    )
    try:
        return json.loads(response.read())
    finally:
        turn.close(connection, response)


def llm_body(config, messages, stream, max_tokens):
    body = {
        "model": config["llm_model"],
        "messages": messages,
        "stream": stream,
        "max_tokens": max_tokens,
        # Thinking would be a long silent pause before the first word.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return json.dumps(body).encode()


def usage_of(raw):
    """An LLM's token counts, with how much of the prompt its cache served; None where it reported none."""
    if not isinstance(raw, dict):
        return None
    prompt, completion = raw.get("prompt_tokens"), raw.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    details = raw.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached if isinstance(cached, int) else None,
    }


def context_size(messages, reply, usage):
    """The conversation's tokens once this reply joins it: as the LLM counted them, else estimated from bytes."""
    if usage is not None:
        return usage["prompt_tokens"] + usage["completion_tokens"]
    size = sum(len(m["content"].encode()) for m in messages) + len(reply.encode())
    return size // BYTES_PER_TOKEN


def run_llm(config, turn, messages, chunks):
    """Stream the reply as text events and hand finished chunks to the TTS worker; None marks the end."""
    reply, usage = "", None
    body = llm_body(config, messages, True, config["llm_max_tokens"])
    try:
        for attempt in (1, 2):  # one retry, but only before any text has arrived
            try:
                connection, response = turn.request(
                    "LLM", f"{config['llm_url']}/chat/completions", body, "application/json"
                )
                break
            except (OSError, BackendError) as exc:
                if attempt == 2 or turn.cancelled.is_set() or (isinstance(exc, BackendError) and exc.status < 500):
                    raise
                time.sleep(1)
        chunker, finished = Chunker(), False
        try:
            while line := response.readline():
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if event.get("error"):  # a failure after the 200, as llama.cpp and LiteLLM send it
                    error = event["error"]
                    raise BackendError("LLM", 200, error.get("message", error) if isinstance(error, dict) else error)
                if event.get("usage"):  # the last chunk's, with no choices
                    usage = usage_of(event["usage"])
                choices = event.get("choices") or [{}]
                text = (choices[0].get("delta") or {}).get("content")
                if text:
                    if not reply:
                        turn.emit(type="llm_first_token")
                    reply += text
                    turn.emit(type="text", delta=text)
                    for chunk in chunker.feed(text):
                        chunks.put(chunk)
        finally:
            turn.close(connection, response)
        if not finished:
            raise BackendError("LLM", 200, "stream ended before [DONE]")
        for chunk in chunker.feed("", final=True):
            chunks.put(chunk)
    except Exception as exc:
        if not turn.cancelled.is_set():
            turn.emit(type="error", stage="llm", message=str(exc))
    finally:
        turn.emit(type="llm_done", reply=reply, usage=usage)
        chunks.put(None)


def summarize(config, turn, messages):
    """The conversation, as the turns sent it plus a request for notes, folded into a summary by the LLM."""
    body = llm_body(config, [*messages, {"role": "user", "content": SUMMARY_REQUEST}], False, SUMMARY_MAX_TOKENS)
    connection, response = turn.request("LLM", f"{config['llm_url']}/chat/completions", body, "application/json")
    try:
        answer = json.loads(response.read())
    finally:
        turn.close(connection, response)
    summary = answer["choices"][0]["message"]["content"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("LLM returned no summary")
    return summary.strip()


def run_tts(config, turn, chunks, voice, language, codec):
    """Synthesize chunks in order, one at a time, each streamed in `codec` over SSE so playback starts early."""
    failed = False
    try:
        index = 0
        while (text := chunks.get()) is not None:
            if failed or turn.cancelled.is_set():
                continue  # drain until the LLM worker finishes
            request = {
                "model": "tts",
                "task_type": "Base",
                "input": text,
                "voice": voice,
                "language": language,
                "response_format": "pcm",
            }
            body = json.dumps({**request, "stream_format": "sse"}).encode()
            deadline = time.monotonic() + TTS_BUSY_WAIT
            try:
                while True:
                    try:
                        connection, response = turn.request(
                            "TTS", f"{config['tts_url']}/audio/speech", body, "application/json"
                        )
                        break
                    except BackendError as exc:
                        if (
                            exc.status not in TTS_BUSY_STATUSES
                            or time.monotonic() > deadline
                            or turn.cancelled.is_set()
                        ):
                            raise
                        time.sleep(0.3)
                try:
                    if not response.getheader("Content-Type", "").startswith("text/event-stream"):
                        raise BackendError("TTS", response.status, "answered without an event stream")
                    if stream_tts(turn, response, index, text, codec):
                        finish(connection, response)
                finally:
                    turn.close(connection, response)
                index += 1
            except Exception as exc:
                failed = True
                if not turn.cancelled.is_set():
                    turn.emit(type="error", stage="tts", message=str(exc))
    finally:
        turn.emit(type="tts_done")


def finish(connection, response):
    """Read a stream to its chunked end so the connection is reusable and TTS doesn't see it abandoned."""
    with contextlib.suppress(OSError, http.client.HTTPException, ValueError):
        if connection.sock is not None:
            connection.sock.settimeout(DRAIN_TIMEOUT)
        response.read()


class OpusStream:
    """One sentence's 16-bit PCM as a streamed Ogg Opus file; `feed` and `close` return the new whole Ogg pages."""

    def __init__(self, sample_rate):
        import soundfile as sf  # replica only: the head never encodes

        self.buffer, self.sent = io.BytesIO(), 0
        self.file = sf.SoundFile(
            self.buffer, "w", sample_rate, 1, "OPUS", format="OGG", compression_level=OPUS_COMPRESSION
        )
        latency = sf._ffi.new("double*", OPUS_PAGE_MS)  # returns 0 whether or not it took; tests check the pages
        sf._snd.sf_command(self.file._file, SFC_SET_OGG_PAGE_LATENCY, latency, sf._ffi.sizeof("double"))

    def feed(self, pcm):
        self.file.write(np.frombuffer(pcm, dtype="<i2"))
        return self.drain()

    def close(self):
        self.file.close()  # writes the last page; closing again does nothing
        return self.drain()

    def drain(self):
        with self.buffer.getbuffer() as view:  # released before libsndfile writes again, so the buffer can grow
            data = bytes(view[self.sent :])
        self.sent += len(data)
        return data


def stream_tts(turn, response, index, text, codec):
    """Forward TTS's PCM as `audio` events, text on the first; False if the turn was cancelled.

    A `pcm` event is one piece as TTS sent it, with its sample rate and length; an `opus` one is the whole Ogg pages
    encoded so far, one Ogg stream per chunk.
    """
    opus = OpusStream(TTS_SAMPLE_RATE) if codec == "opus" else None
    part = 0

    def emit(**audio):
        nonlocal part
        turn.emit(type="audio", index=index, part=part, text=text if part == 0 else None, **audio)
        part += 1

    try:
        for line in response:
            if turn.cancelled.is_set():
                return False
            if not line.startswith(b"data:"):
                continue  # the blank line ending each event
            event = json.loads(line[5:])
            if event["type"] == "speech.audio.delta":
                pcm = base64.b64decode(event["audio"])
                if opus is None:
                    seconds = round(len(pcm) / 2 / TTS_SAMPLE_RATE, 2)
                    emit(pcm=event["audio"], sample_rate=TTS_SAMPLE_RATE, seconds=seconds)
                elif pages := opus.feed(pcm):
                    emit(opus=base64.b64encode(pages).decode())
            elif event["type"] in ("speech.audio.error", "error"):
                raise BackendError("TTS", 500, event["error"]["message"])
            elif event["type"] == "speech.audio.done":
                if opus is not None and (pages := opus.close()):
                    emit(opus=base64.b64encode(pages).decode())
                return True
        raise BackendError("TTS", 502, "stream ended without finishing")
    finally:
        if opus is not None:
            opus.close()


def reply_language(text, detected=None):
    """Language to answer in: from the script of the text when it is unambiguous, else the STT-detected language."""
    if re.search(r"[぀-ヿ]", text):
        return "japanese"
    if re.search(r"[가-힯]", text):
        return "korean"
    if re.search(r"[一-鿿]", text):
        return "chinese"
    return LANGUAGES.get(detected, detected) or None


def system_message(prompt, summary):
    """The system prompt, unchanged through a conversation's turns so the LLM's prefix cache keeps serving them."""
    text = f"{prompt}\n{LANGUAGE_RULE}"
    return f"{text}\n\n{SUMMARY_HEADING}\n{summary}" if summary else text


def user_message(text, language):
    """The user's message as the LLM and the page's history get it, ending with this turn's reply language.

    Small models otherwise copy the history's language; at the end, it leaves the cached history as it was.
    """
    return f"{text}\n\n(Reply in {language.capitalize()}.)" if language else text


def history(messages):
    """Validated user/assistant turns from the browser, most recent last."""
    if not isinstance(messages, list):
        raise ValueError("history must be a list")
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"]
    ]


def conversation(req, config):
    """A request's system message and earlier turns, as /api/chat and /api/compact both read them."""
    prompt = req.get("system_prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("system_prompt must be a string")
    summary = req.get("summary", "")
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")
    system = system_message(prompt.strip() or config["system_prompt"], summary.strip())
    return system, history(req.get("history", []))


def kept(past):
    """How many of the latest messages compaction keeps word for word: the last few, from a user message."""
    start = max(0, len(past) - KEEP_MESSAGES)
    while start < len(past) and past[start]["role"] != "user":
        start += 1
    return len(past) - start


def line(event):
    return json.dumps(event, ensure_ascii=False) + "\n"


@serve.deployment(
    num_replicas=int(os.environ.get("CHAT_NUM_REPLICAS", "1")),
    # Turns mostly wait on backends, so a replica holds many.
    max_ongoing_requests=int(os.environ.get("CHAT_MAX_ONGOING_REQUESTS", "16")),
)
@serve.ingress(api)
class Chat:
    def __init__(self, settings):
        self.config = settings
        self.pool = Pool()

    @api.get("/")
    def page(self):
        page = (ROOT / "chat.html").read_text().replace("{{VERSION}}", html.escape(VERSION))
        page = page.replace("{{AUDIO_STREAM}}", (ROOT.parent / "common" / "audio_stream.js").read_text())
        return reply(200, page.encode(), "text/html; charset=utf-8")

    @api.get("/tts/")
    def tts_page(self):
        page = console_page("tts.html", ["auto", *sorted(TTS_LANGUAGES)])
        return reply(200, page.encode(), "text/html; charset=utf-8")

    @api.get("/stt/")
    def stt_page(self):
        page = console_page("stt.html", LANGUAGES)
        return reply(200, page.encode(), "text/html; charset=utf-8")

    @api.api_route("/tts/{path:path}", methods=["GET", "POST"])
    async def tts_api(self, path: str, request: Request):
        return await relay(self.config, "tts", path, request)

    @api.api_route("/stt/{path:path}", methods=["GET", "POST"])
    async def stt_api(self, path: str, request: Request):
        return await relay(self.config, "stt", path, request)

    @api.get("/health")
    def health(self):
        c = self.config
        return reply(
            200,
            {
                "status": "ok",
                "version": VERSION,
                "stt": c["stt_url"],
                "llm": c["llm_url"],
                "llm_model": c["llm_model"],
                "tts": c["tts_url"],
                "voice": c["voice"],
            },
        )

    @api.get("/api/voices")
    async def voices(self):
        try:
            listed = await asyncio.to_thread(tts_get, self.pool, self.config, "/audio/voices")
            voices = listed["voices"]
            if not isinstance(voices, list) or not all(isinstance(v, str) for v in voices):
                raise ValueError("TTS /audio/voices has a voice without a string id")
        except (OSError, ValueError, TypeError, KeyError, BackendError) as exc:
            return reply(502, {"error": f"TTS unavailable: {exc}"})
        default = self.config["voice"]
        return reply(
            200, {"voices": voices, "default": default if default in voices else (voices[0] if voices else "")}
        )

    @api.post("/api/chat")
    async def chat(self, request: Request):
        started = time.perf_counter()
        try:
            req = json.loads(await read_body(request, MAX_REQUEST_BYTES))
            audio = base64.b64decode(req["audio"], validate=True) if req.get("audio") else None
            if audio:
                recording_file(audio)
            text = req.get("text") if isinstance(req.get("text"), str) else ""
            if not audio and not text.strip():
                raise ValueError("Send audio or text")
            voice = req.get("voice") or self.config["voice"]
            if not isinstance(voice, str) or not voice:
                raise ValueError("Select a voice")
            system, past = conversation(req, self.config)
            codec = req.get("codec", "pcm")
            if codec not in CODECS:
                raise ValueError(f"codec must be one of: {', '.join(CODECS)}")
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return reply(400, {"error": str(exc)})
        turn = Turn(asyncio.get_running_loop(), self.config["tokens"], self.pool)
        return StreamingResponse(
            self.converse(turn, started, audio, text, voice, past, codec, system),
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @api.post("/api/compact")
    async def compact(self, request: Request):
        """The conversation folded into a summary, and how many of its latest messages stay as they are."""
        try:
            req = json.loads(await read_body(request, MAX_REQUEST_BYTES))
            system, past = conversation(req, self.config)
            summary = req.get("summary", "").strip()
        except (ValueError, TypeError, AttributeError) as exc:
            return reply(400, {"error": str(exc)})
        keep = kept(past)
        if keep == len(past):  # nothing older to fold
            return reply(200, {"summary": summary, "keep": keep})
        # The turns' own messages, so the request reuses their cached prefix.
        messages = [{"role": "system", "content": system}, *past]
        turn = Turn(asyncio.get_running_loop(), self.config["tokens"], self.pool)
        try:
            summary = await asyncio.to_thread(summarize, self.config, turn, messages)
        except (OSError, http.client.HTTPException, BackendError, ValueError, LookupError, TypeError) as exc:
            return reply(502, {"error": f"Compaction failed: {exc}"})
        finally:
            turn.cancel()
        return reply(200, {"summary": summary, "keep": keep})

    async def converse(self, turn, started, audio, text, voice, past, codec, system):
        """The turn's events, ending with `done`; Serve cancels this when the client disconnects."""
        timings, finished = {}, False
        try:
            detected = None
            if audio:
                extension, content_type = recording_file(audio)
                logger.info("Recording: %s, %d bytes", extension, len(audio))
                try:
                    result = await asyncio.to_thread(transcribe, self.config, turn, audio, extension, content_type)
                except Exception as exc:
                    finished = True
                    yield line({"type": "error", "stage": "stt", "message": str(exc)})
                    return
                timings["stt"] = round(time.perf_counter() - started, 2)
                text = (result.get("text") or "").strip()
                detected = result.get("language")
                transcript = {"text": text, "language": detected, "seconds": timings["stt"], "format": extension}
                yield line({"type": "transcript", **transcript})
                if not text:
                    finished = True
                    yield line({"type": "done", "reply": "", "timings": timings})
                    return
            reply_in = reply_language(text, detected)
            language = reply_in if reply_in in TTS_LANGUAGES else "auto"
            user = {"role": "user", "content": user_message(text, reply_in)}
            yield line({"type": "user", "content": user["content"]})  # what the page keeps, byte for byte
            messages = [{"role": "system", "content": system}, *past, user]
            chunks: queue.Queue[str | None] = queue.Queue()
            threading.Thread(target=run_llm, args=(self.config, turn, messages, chunks), daemon=True).start()
            threading.Thread(
                target=run_tts, args=(self.config, turn, chunks, voice, language, codec), daemon=True
            ).start()
            reply_text, usage = "", None
            while True:
                event = await turn.events.get()
                kind = event["type"]
                elapsed = round(time.perf_counter() - started, 2)
                if kind == "llm_first_token":
                    timings["llm_first_token"] = elapsed
                elif kind == "llm_done":
                    reply_text, usage = event["reply"], event["usage"]
                    timings["llm_done"] = elapsed
                elif kind == "tts_done":
                    break
                else:
                    if kind == "audio" and "first_audio" not in timings:
                        timings["first_audio"] = event["first_audio"] = elapsed
                    yield line(event)
            finished = True
            compact = context_size(messages, reply_text, usage) >= self.config["context_tokens"]
            yield line({"type": "done", "reply": reply_text, "timings": timings, "usage": usage, "compact": compact})
        finally:
            turn.cancel()
            if not finished:
                logger.info("POST /api/chat interrupted: client disconnected")


# mypy ignores class decorators (python/mypy#3135)
app = cast(serve.Deployment, Chat).bind(settings())
