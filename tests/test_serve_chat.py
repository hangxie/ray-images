"""serve_chat's routes and turn pipeline, all real, against fake STT, LLM and TTS servers on loopback."""

import asyncio
import base64
import gc
import http.client
import io
import itertools
import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import pytest
import soundfile as sf
from conftest import serve_client

import serve_chat

OPENAPI = json.loads((Path(__file__).with_name("data") / "speech_openapi.json").read_text())


class Backends:
    """Fake STT (/v1), LLM (/llm), and TTS (/tts) on one loopback server, recording what they were sent."""

    def __init__(self):
        self.transcript = {"text": "Hello.", "language": "english"}
        self.stt_status = 200
        self.llm_status = 200
        self.reply = ["Hello there. ", "How are ", "you today?"]
        self.llm_end = "done"  # after the reply: "done" ([DONE]), "error" (an SSE error event), "eof"
        self.usage: dict[str, Any] | None = None  # sent in a last chunk when the request asks for it
        self.summary: Any = "They said hello."  # the content of a non-streamed reply
        self.tts_busy = 0  # answer this many TTS requests with 503 first
        self.tts_plain = False  # answer with a whole clip instead of an event stream
        self.tts_error = None  # after the first piece, end the stream with this error
        self.tts_hold = None  # an Event: after the first piece, wait for the client to hang up and set it
        self.discovery: list[int] = []  # statuses for the next TTS /health and /audio/voices requests, then 200
        self.requests: list[tuple[str, Any]] = []
        self.headers: list[tuple[str, dict[str, str]]] = []  # (method and path, headers) of every request
        self.ports: list[tuple[str, int]] = []  # (request, client port): which connection each request came on
        backends = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, as the Gateway's Envoy speaks it

            def log_message(self, *args):
                pass

            def send(self, status, body, content_type="application/json", headers=None):
                body = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def start_stream(self, content_type, headers=None):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

            def chunk(self, data):
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def do_GET(self):
                backends.ports.append(("GET " + self.path, self.client_address[1]))
                backends.requests.append(("GET " + self.path, self.headers.get("Authorization")))
                backends.headers.append(("GET " + self.path, dict(self.headers)))
                if backends.discovery:
                    return self.send(backends.discovery.pop(0), {"error": "busy"})
                if self.path in ("/tts/version", "/version"):
                    return self.send(200, {"version": "0.34.0"})
                if self.path in ("/tts/openapi.json", "/openapi.json"):
                    return self.send(200, OPENAPI)
                if self.path == "/v1/models":
                    return self.send(
                        200, {"data": [{"id": "whisper", "root": "/m/openai/whisper", "max_model_len": 448}]}
                    )
                if self.path == "/tts/health":
                    return self.send(200, {"status": "ok", "languages": ["auto", "chinese", "english"]})
                if self.path == "/tts/audio/voices":
                    voices = ["alice", "bob"]
                    return self.send(200, {"voices": voices})
                self.send(404, {"error": "Not found"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                backends.ports.append((self.path, self.client_address[1]))
                backends.headers.append(("POST " + self.path, dict(self.headers)))
                if self.path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
                    backends.requests.append(("stt", body))
                    if backends.stt_status != 200:
                        return self.send(backends.stt_status, {"error": {"message": "STT broke"}})
                    return self.send(200, backends.transcript)
                payload = json.loads(body)
                if self.path == "/llm/chat/completions":
                    backends.requests.append(("llm", payload))
                    if backends.llm_status != 200:
                        return self.send(backends.llm_status, {"error": {"message": "bad model"}})
                    if not payload["stream"]:
                        message = {"role": "assistant", "content": backends.summary}
                        return self.send(200, {"choices": [{"message": message}], "usage": backends.usage})
                    self.start_stream("text/event-stream")
                    for delta in backends.reply:
                        event = {"choices": [{"delta": {"content": delta}}]}
                        self.chunk(b"data: " + json.dumps(event).encode() + b"\n\n")
                    if backends.usage is not None and payload.get("stream_options", {}).get("include_usage"):
                        last = {"choices": [], "usage": backends.usage}
                        self.chunk(b"data: " + json.dumps(last).encode() + b"\n\n")
                    if backends.llm_end == "error":
                        self.chunk(b'data: {"error": {"message": "context overflow", "code": 500}}\n\n')
                    elif backends.llm_end == "done":
                        self.chunk(b"data: [DONE]\n\n")
                    self.chunk(b"")
                    return None
                backends.requests.append(("tts", payload))
                if backends.tts_busy:
                    backends.tts_busy -= 1
                    return self.send(503, {"error": "busy"})
                if backends.tts_plain:
                    return self.send(200, b"\0\0" * 2400, "audio/pcm")
                self.start_stream("text/event-stream", {"X-Sample-Rate": "24000"})
                pcm = base64.b64encode(b"\0\0" * 2400).decode()  # 0.1 s at 24 kHz
                for _ in range(2):
                    self.chunk(b"data: " + json.dumps({"type": "speech.audio.delta", "audio": pcm}).encode() + b"\n\n")
                    if backends.tts_error is not None:
                        error = {"type": "speech.audio.error", "error": {"message": backends.tts_error}}
                        self.chunk(b"data: " + json.dumps(error).encode() + b"\n\n")
                        self.chunk(b"")
                        return None
                    if backends.tts_hold is not None:
                        self.connection.recv(1)  # returns once the client shuts the connection
                        backends.tts_hold.set()
                        self.close_connection = True
                        return None
                self.chunk(b'data: {"type": "speech.audio.done", "usage": {}}\n\n')
                self.chunk(b"")
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def sent(self, kind):
        return [body for name, body in self.requests if name == kind]


@pytest.fixture
def backends():
    backends = Backends()
    yield backends
    backends.server.shutdown()


def make_replica(backends, **overrides):
    replica = object.__new__(cast(Any, serve_chat.Chat).func_or_class)
    replica.config = {
        "stt_url": f"{backends.url}/v1",
        "llm_url": f"{backends.url}/llm",
        "llm_model": "tiny-llm",
        "llm_max_tokens": 64,
        "context_tokens": 16384,
        "tts_url": f"{backends.url}/tts",
        "voice": "bob",
        "system_prompt": "Be brief.",
        "tokens": {"STT": "", "LLM": "", "TTS": ""},
        **overrides,
    }
    replica.languages = None
    replica.pool = serve_chat.Pool()
    return replica


@pytest.fixture
def replica(backends):
    return make_replica(backends)


@pytest.fixture
def client(replica):
    # Free earlier tests' replicas now: Serve's async __del__ can't warn from inside asyncio, as a console relay runs.
    gc.collect()
    yield serve_client(serve_chat, replica)
    serve_chat.api.dependency_overrides.clear()


def chat(client, **body):
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines()]


def types(events):
    return [e["type"] for e in events]


WAV = base64.b64encode(b"RIFF....WAVEfmt ").decode()


def test_spoken_strips_markdown_links_and_emoji():
    text = "## Title\n- **Bold** [link](https://x.y) and https://a.b/c 😀 done"
    assert serve_chat.spoken(text) == "Title Bold link and done"


def test_chunker_cuts_sentences_as_text_streams():
    chunker = serve_chat.Chunker()
    assert chunker.feed("Pi is 3.14, about") == []  # "3.14" is not a stop, and the comma comes too early
    assert chunker.feed(" that. Next") == ["Pi is 3.14, about that."]
    assert chunker.feed("?!") == []  # the next token may continue the run of punctuation
    assert chunker.feed(" And", final=False) == ["Next?!"]
    assert chunker.feed(" done", final=True) == ["And done"]


def test_chunker_first_chunk_may_end_at_a_comma():
    chunker = serve_chat.Chunker()
    assert chunker.feed("Well, that is a long start, and more") == ["Well, that is a long start,"]
    assert chunker.feed(", still going", final=True) == ["and more, still going"]  # later commas don't cut


def test_chunker_cjk_stops():
    assert serve_chat.Chunker().feed("你好。今天怎么样？好", final=True) == ["你好。", "今天怎么样？", "好"]  # noqa: RUF001


@pytest.mark.parametrize(
    ("text", "detected", "language"),
    [
        ("こんにちは", None, "japanese"),
        ("안녕", "english", "korean"),
        ("你好", None, "chinese"),
        ("Hi", "french", "french"),
    ],
)
def test_reply_language(text, detected, language):
    assert serve_chat.reply_language(text, detected) == language
    assert serve_chat.reply_language("Hi") is None


def test_the_reply_language_ends_the_user_message():
    assert serve_chat.user_message("你好", "chinese") == "你好\n\n(Reply in Chinese.)"
    assert serve_chat.user_message("Hi", None) == "Hi"
    assert serve_chat.system_message("P", "") == f"P\n{serve_chat.LANGUAGE_RULE}"
    assert serve_chat.system_message("P", "S").endswith(f"\n\n{serve_chat.SUMMARY_HEADING}\nS")


def test_history_keeps_every_valid_turn():
    messages: list[Any] = [{"role": "user", "content": f"m{i}"} for i in range(25)]
    messages += [{"role": "system", "content": "x"}, {"role": "assistant", "content": ""}, "junk"]
    past = serve_chat.history(messages)
    assert past == [{"role": "user", "content": f"m{i}"} for i in range(25)]
    with pytest.raises(ValueError):
        serve_chat.history("nope")


@pytest.mark.parametrize(
    ("roles", "keep"),
    [("uauaua", 4), ("ua", 2), ("uauaa", 3), ("uaaaaa", 0), ("", 0)],
)
def test_compaction_keeps_the_latest_messages_from_a_user_one(roles, keep):
    past = [{"role": {"u": "user", "a": "assistant"}[r], "content": "x"} for r in roles]
    assert serve_chat.kept(past) == keep


def test_settings(monkeypatch):
    for name, value in {
        "CHAT_STT_URL": "http://stt/v1/",
        "CHAT_LLM_URL": "http://llm/v1",
        "CHAT_LLM_MODEL": "big",
        "CHAT_LLM_MAX_TOKENS": "100",
        "CHAT_CONTEXT_TOKENS": "8192",
        "CHAT_TTS_URL": "http://tts/v1/",
        "CHAT_VOICE": "alice",
        "CHAT_SYSTEM_PROMPT": "Talk.",
        "CHAT_LLM_TOKEN": "secret",
    }.items():
        monkeypatch.setenv(name, value)
    assert serve_chat.settings() == {
        "stt_url": "http://stt/v1",
        "llm_url": "http://llm/v1",
        "llm_model": "big",
        "llm_max_tokens": 100,
        "context_tokens": 8192,
        "tts_url": "http://tts/v1",
        "voice": "alice",
        "system_prompt": "Talk.",
        "tokens": {"STT": "", "LLM": "secret", "TTS": ""},
    }


def test_page_uses_relative_urls(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "fetch('api/chat'" in response.text and "fetch('api/voices')" in response.text
    assert "fetch('/" not in response.text  # absolute URLs would miss the route prefix
    assert f'<span id="version">{serve_chat.VERSION}</span>' in response.text


def test_health(client, backends):
    assert client.get("/health").json() == {
        "status": "ok",
        "version": serve_chat.VERSION,
        "stt": f"{backends.url}/v1",
        "llm": f"{backends.url}/llm",
        "llm_model": "tiny-llm",
        "tts": f"{backends.url}/tts",
        "voice": "bob",
    }


def test_voices(client):
    assert client.get("/api/voices").json() == {"voices": ["alice", "bob"], "default": "bob"}


def test_voices_default_to_the_first_when_unset(backends):
    client = serve_client(serve_chat, make_replica(backends, voice=""))
    try:
        assert client.get("/api/voices").json() == {"voices": ["alice", "bob"], "default": "alice"}
    finally:
        serve_chat.api.dependency_overrides.clear()


def test_voices_when_tts_is_down(backends):
    client = serve_client(serve_chat, make_replica(backends, tts_url="http://127.0.0.1:9"))
    try:
        response = client.get("/api/voices")
    finally:
        serve_chat.api.dependency_overrides.clear()
    assert response.status_code == 502
    assert response.json()["error"].startswith("TTS unavailable")


def test_tokens_are_sent_to_their_backend(backends):
    tokens = {"STT": "", "LLM": "", "TTS": "tts-pat"}
    client = serve_client(serve_chat, make_replica(backends, tokens=tokens))
    try:
        client.get("/api/voices")
    finally:
        serve_chat.api.dependency_overrides.clear()
    assert ("GET /tts/audio/voices", "Bearer tts-pat") in backends.requests


def test_token_trailing_newline_is_stripped(backends):
    tokens = {"STT": "", "LLM": "", "TTS": "tts-pat\n"}
    client = serve_client(serve_chat, make_replica(backends, tokens=tokens))
    try:
        client.get("/api/voices")
    finally:
        serve_chat.api.dependency_overrides.clear()
    assert ("GET /tts/audio/voices", "Bearer tts-pat") in backends.requests


def test_unknown_route_is_json_404(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json() == {"error": "Not found"}


def test_text_turn(client, backends):
    events = chat(client, text="Hi", history=[{"role": "assistant", "content": "Earlier."}])
    # Text and audio interleave as the threads run (the first delta is already a sentence); each keeps its own order.
    assert [e["delta"] for e in events if e["type"] == "text"] == backends.reply
    audio = [e for e in events if e["type"] == "audio"]
    assert [(e["index"], e["part"]) for e in audio] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [e["text"] for e in audio] == ["Hello there.", None, "How are you today?", None]
    assert audio[0]["sample_rate"] == 24000 and audio[0]["seconds"] == 0.1
    assert len(base64.b64decode(audio[0]["pcm"])) == 4800
    assert "first_audio" in audio[0] and "first_audio" not in audio[1]
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "Hello there. How are you today?"
    assert {"llm_first_token", "llm_done", "first_audio"} <= done["timings"].keys()
    assert done["usage"] is None and done["compact"] is False
    assert events[0] == {"type": "user", "content": "Hi"}  # typed Latin text names no language

    (llm,) = backends.sent("llm")
    assert llm["model"] == "tiny-llm" and llm["max_tokens"] == 64 and llm["stream"] is True
    assert llm["stream_options"] == {"include_usage": True}
    assert llm["chat_template_kwargs"] == {"enable_thinking": False}
    assert llm["messages"][0] == {"role": "system", "content": serve_chat.system_message("Be brief.", "")}
    assert llm["messages"][1:] == [{"role": "assistant", "content": "Earlier."}, {"role": "user", "content": "Hi"}]
    assert backends.sent("tts") == [
        {
            "model": "tts",
            "task_type": "Base",
            "input": text,
            "voice": "bob",
            "language": "auto",
            "response_format": "pcm",
            "stream_format": "sse",
        }
        for text in ("Hello there.", "How are you today?")
    ]
    assert backends.sent("stt") == []


def ogg_pages(data):
    """The Ogg pages in `data`, which must be whole pages and nothing else."""
    pages, at = [], 0
    while at < len(data):
        assert data[at : at + 4] == b"OggS"
        segments = data[at + 26]
        end = at + 27 + segments + sum(data[at + 27 : at + 27 + segments])
        assert end <= len(data)
        pages.append(data[at:end])
        at = end
    return pages


def test_opus_turn(client, backends):
    """TTS still sends PCM; the replica streams each sentence to the page as its own Ogg Opus file."""
    events = chat(client, text="Hi", codec="opus")
    audio = [e for e in events if e["type"] == "audio"]
    assert [tts["response_format"] for tts in backends.sent("tts")] == ["pcm", "pcm"]
    assert not any({"pcm", "sample_rate", "seconds"} & e.keys() for e in audio)
    assert [e["text"] for e in audio if e["part"] == 0] == ["Hello there.", "How are you today?"]
    for index in (0, 1):
        sentence = [e for e in audio if e["index"] == index]
        assert [e["part"] for e in sentence] == list(range(len(sentence)))
        pieces = [base64.b64decode(e["opus"]) for e in sentence]
        pages = [ogg_pages(piece) for piece in pieces]  # every event is whole pages
        assert len(pages[0]) > 2  # the first piece's audio is not held back behind OpusHead and OpusTags
        samples, rate = sf.read(io.BytesIO(b"".join(pieces)), dtype="int16")
        assert len(samples) / rate == pytest.approx(0.2, abs=0.02)  # both 0.1 s pieces
    assert events[-1]["type"] == "done"


def test_voice_and_language_follow_the_request(client, backends):
    backends.reply = ["你好。"]
    chat(client, text="你好吗", voice="alice", system_prompt="Ask questions.")
    (llm,) = backends.sent("llm")
    assert llm["messages"][0]["content"] == serve_chat.system_message("Ask questions.", "")
    assert llm["messages"][-1]["content"] == "你好吗\n\n(Reply in Chinese.)"
    assert [(t["voice"], t["language"]) for t in backends.sent("tts")] == [("alice", "chinese")]


def test_audio_turn(client, backends):
    events = chat(client, audio=WAV, system_prompt="   ")
    assert events[0] == {
        "type": "transcript",
        "text": "Hello.",
        "language": "english",
        "seconds": events[0]["seconds"],
        "format": "wav",
    }
    assert events[1] == {"type": "user", "content": "Hello.\n\n(Reply in English.)"}
    assert events[-1]["type"] == "done" and "stt" in events[-1]["timings"]
    (stt,) = backends.sent("stt")
    assert b'name="response_format"\r\n\r\nverbose_json' in stt
    assert base64.b64decode(WAV) in stt
    (llm,) = backends.sent("llm")
    assert llm["messages"][-1] == {"role": "user", "content": "Hello.\n\n(Reply in English.)"}
    assert llm["messages"][0]["content"] == serve_chat.system_message("Be brief.", "")
    assert {t["language"] for t in backends.sent("tts")} == {"english"}


@pytest.mark.parametrize(
    ("data", "extension", "content_type"),
    [
        (b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01webm", "webm", "audio/webm"),  # Chrome's MediaRecorder
        (b"OggS\x00\x02" + bytes(22), "ogg", "audio/ogg"),  # Firefox's
        (b"\x00\x00\x00\x1cftypiso5", "m4a", "audio/mp4"),  # Safari's
        (b"RIFF....WAVEfmt ", "wav", "audio/wav"),
    ],
)
def test_recording_reaches_stt_as_its_container(client, backends, caplog, data, extension, content_type):
    caplog.set_level(logging.INFO, "ray.serve")
    events = chat(client, audio=base64.b64encode(data).decode())
    (stt,) = backends.sent("stt")
    assert f'name="file"; filename="speech.{extension}"\r\nContent-Type: {content_type}\r\n\r\n'.encode() + data in stt
    assert events[0]["format"] == extension
    assert f"Recording: {extension}, {len(data)} bytes" in caplog.messages


def test_turns_extend_the_previous_prompt(client, backends):
    """Kept as the page keeps them, each turn's prompt starts with the last one's, whatever the language."""
    past: list[dict[str, str]] = []
    for transcript in [{"text": "Hello.", "language": "en"}, None, {"text": "你好", "language": "zh"}, None]:
        if transcript:
            backends.transcript = transcript
        events = chat(client, history=past, summary="They met.", **({"audio": WAV} if transcript else {"text": "Hi"}))
        (user,) = [e["content"] for e in events if e["type"] == "user"]
        past += [{"role": "user", "content": user}, {"role": "assistant", "content": events[-1]["reply"]}]
    prompts = [llm["messages"] for llm in backends.sent("llm")]
    for previous, prompt in itertools.pairwise(prompts):
        assert prompt[: len(previous)] == previous
        assert len(prompt) == len(previous) + 2
    assert "They met." in prompts[0][0]["content"]


def test_done_reports_usage_and_asks_for_compaction(backends):
    backends.usage = {"prompt_tokens": 50, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 40}}
    for context_tokens, compact in [(58, True), (59, False)]:
        client = serve_client(serve_chat, make_replica(backends, context_tokens=context_tokens))
        try:
            done = chat(client, text="Hi")[-1]
        finally:
            serve_chat.api.dependency_overrides.clear()
        assert done["usage"] == {"prompt_tokens": 50, "completion_tokens": 8, "cached_tokens": 40}
        assert done["compact"] is compact


def test_compaction_without_usage_estimates_from_bytes(client, replica, backends):
    events = chat(client, text="Hi")
    (llm,) = backends.sent("llm")
    size = sum(len(m["content"].encode()) for m in llm["messages"]) + len(events[-1]["reply"].encode())
    assert serve_chat.context_size(llm["messages"], events[-1]["reply"], None) == size // serve_chat.BYTES_PER_TOKEN
    replica.config["context_tokens"] = size // serve_chat.BYTES_PER_TOKEN
    assert chat(client, text="Hi")[-1]["compact"] is True


HISTORY = [
    {"role": role, "content": f"{role} {i}"} for i in range(3) for role in ("user", "assistant")
]  # three exchanges


def test_compact_folds_all_but_the_latest_exchanges(client, backends):
    response = client.post("/api/compact", json={"history": HISTORY, "summary": "Old.", "system_prompt": "Talk."})
    assert response.status_code == 200
    assert response.json() == {"summary": "They said hello.", "keep": 4}
    (llm,) = backends.sent("llm")
    # The conversation as its turns sent it, then the request, so the LLM's cache serves all but the request.
    assert llm["messages"] == [
        {"role": "system", "content": serve_chat.system_message("Talk.", "Old.")},
        *HISTORY,
        {"role": "user", "content": serve_chat.SUMMARY_REQUEST},
    ]
    assert llm["stream"] is False and "stream_options" not in llm
    assert llm["max_tokens"] == serve_chat.SUMMARY_MAX_TOKENS
    assert llm["chat_template_kwargs"] == {"enable_thinking": False}


def test_compact_with_nothing_to_fold(client, backends):
    response = client.post("/api/compact", json={"history": HISTORY[:4], "summary": "Old."})
    assert response.json() == {"summary": "Old.", "keep": 4}
    assert backends.sent("llm") == []


@pytest.mark.parametrize(("status", "summary"), [(500, "x"), (200, ""), (200, None)])
def test_compact_failure_is_502(client, backends, status, summary):
    backends.llm_status, backends.summary = status, summary
    response = client.post("/api/compact", json={"history": HISTORY})
    assert response.status_code == 502
    assert response.json()["error"].startswith("Compaction failed: ")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"[", "Expecting value"),
        (b'{"history": "x"}', "history must be a list"),
        (b'{"summary": 3}', "summary must be a string"),
        (b'{"system_prompt": 3}', "system_prompt must be a string"),
    ],
)
def test_invalid_compact_requests(client, body, message):
    response = client.post("/api/compact", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert message in response.json()["error"]


def test_empty_transcript_ends_the_turn(client, backends):
    backends.transcript = {"text": "  ", "language": "english"}
    events = chat(client, audio=WAV)
    assert types(events) == ["transcript", "done"]
    assert events[-1]["reply"] == ""
    assert backends.sent("llm") == []


def test_stt_error(client, backends):
    backends.stt_status = 500
    assert chat(client, audio=WAV) == [{"type": "error", "stage": "stt", "message": "STT returned 500: STT broke"}]


def test_llm_error_still_finishes(client, backends):
    backends.llm_status = 400
    events = chat(client, text="Hi")
    assert types(events) == ["user", "error", "done"]
    assert events[1] == {"type": "error", "stage": "llm", "message": "LLM returned 400: bad model"}
    assert len(backends.sent("llm")) == 1  # 4xx is not retried
    assert backends.sent("tts") == []


def test_busy_tts_is_retried(client, backends):
    backends.tts_busy = 2
    events = chat(client, text="Hi")
    assert "error" not in types(events)
    assert len([e for e in events if e["type"] == "audio"]) == 4
    assert len(backends.sent("tts")) == 4  # two 503s, then one request per chunk


def test_tts_stream_error(client, backends):
    backends.tts_error = "CUDA out of memory"
    events = chat(client, text="Hi")
    assert [e["part"] for e in events if e["type"] == "audio"] == [0]  # the turn stops speaking at the error
    assert {"type": "error", "stage": "tts", "message": "TTS returned 500: CUDA out of memory"} in events
    assert events[-1]["type"] == "done"


def test_tts_without_an_event_stream_is_an_error(client, backends):
    backends.tts_plain = True
    events = chat(client, text="Hi")
    error = {"type": "error", "stage": "tts", "message": "TTS returned 200: answered without an event stream"}
    assert error in events
    assert not [e for e in events if e["type"] == "audio"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"", "Request must be between"),
        (b"[", "Expecting value"),
        (b'{"text": "  "}', "Send audio or text"),
        (b'{"audio": "not base64!"}', "base64"),
        (b'{"audio": "SUQzBAA="}', "audio must be WebM, Ogg, MP4 or WAV"),  # an MP3's ID3 tag
        (b'{"text": "Hi", "history": "x"}', "history must be a list"),
        (b'{"text": "Hi", "system_prompt": 3}', "system_prompt must be a string"),
        (b'{"text": "Hi", "summary": ["x"]}', "summary must be a string"),
        (b'{"text": "Hi", "voice": 3}', "Select a voice"),
        (b'{"text": "Hi", "codec": "wav"}', "codec must be one of: pcm, opus"),
        (b'["Hi"]', "attribute"),
    ],
)
def test_invalid_requests(client, body, message):
    response = client.post("/api/chat", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert message in response.json()["error"]


def test_turn_needs_a_voice(backends):
    client = serve_client(serve_chat, make_replica(backends, voice=""))
    try:
        response = client.post("/api/chat", json={"text": "Hi"})
    finally:
        serve_chat.api.dependency_overrides.clear()
    assert response.status_code == 400
    assert response.json() == {"error": "Select a voice"}


def test_disconnect_cancels_backend_requests(backends, replica):
    """A client that goes away mid-reply cancels the turn, which shuts its in-flight TTS connection."""
    backends.tts_hold = threading.Event()

    async def main():
        turn = serve_chat.Turn(asyncio.get_running_loop(), replica.config["tokens"], replica.pool)
        events, first = [], asyncio.Event()

        async def consume():
            async for item in replica.converse(turn, time.perf_counter(), None, "Hi", "bob", [], "pcm", "Be brief."):
                events.append(json.loads(item))
                if events[-1]["type"] == "audio":
                    first.set()

        consumer = asyncio.ensure_future(consume())
        await asyncio.wait_for(first.wait(), 5)
        consumer.cancel()  # what Serve does to the response when the client disconnects
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert turn.cancelled.is_set()
        assert await asyncio.to_thread(backends.tts_hold.wait, 5)  # TTS saw its client hang up
        assert "done" not in types(events)

    asyncio.run(main())


def test_busy_tts_voices_is_502(client, backends):
    backends.discovery = [503]
    response = client.get("/api/voices")
    assert response.status_code == 502
    assert response.json() == {"error": 'TTS unavailable: TTS returned 503: {"error": "busy"}'}


def test_whisper_language_codes(client, backends):
    backends.transcript = {"text": "Ni hao", "language": "zh"}
    chat(client, audio=WAV)
    assert all(t["language"] == "chinese" for t in backends.sent("tts"))
    assert all(path != "GET /tts/health" for path, _ in backends.requests)


def test_oversized_request_is_refused_by_content_length(client, monkeypatch):
    monkeypatch.setattr(serve_chat, "MAX_REQUEST_BYTES", 100)
    response = client.post("/api/chat", content=b"x" * 101, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "Request must be between 1 and 100 bytes"}


def test_oversized_chunked_request_is_refused_while_reading(client, monkeypatch):
    monkeypatch.setattr(serve_chat, "MAX_REQUEST_BYTES", 100)

    def chunks():  # no Content-Length: httpx sends it chunked
        for _ in range(50):
            yield b"x" * 10

    response = client.post("/api/chat", content=chunks(), headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "Request must be between 1 and 100 bytes"}


def body_request(chunks, headers=()):
    """A Starlette request whose body arrives as `chunks`, recording how many of them were received."""
    from starlette.requests import Request

    received = []

    async def receive():
        received.append(1)
        more = len(received) < len(chunks)
        return {"type": "http.request", "body": chunks[len(received) - 1], "more_body": more}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "headers": [(k.encode(), v.encode()) for k, v in headers],
    }
    return Request(scope, receive), received


def test_read_body_stops_reading_past_the_limit():
    request, received = body_request([b"x" * 10] * 50)
    with pytest.raises(ValueError, match="between 1 and 100 bytes"):
        asyncio.run(serve_chat.read_body(request, 100))
    assert len(received) == 11  # stopped at the chunk that crossed the limit, not after all 50


def test_read_body_refuses_a_declared_oversize_without_reading():
    request, received = body_request([b"x" * 10], headers=[("content-length", "101")])
    with pytest.raises(ValueError, match="between 1 and 100 bytes"):
        asyncio.run(serve_chat.read_body(request, 100))
    assert received == []


@pytest.mark.parametrize(
    ("end", "message"),
    [("error", "LLM returned 200: context overflow"), ("eof", "LLM returned 200: stream ended before [DONE]")],
)
def test_llm_stream_failure_after_200_is_an_error(client, backends, end, message):
    backends.reply, backends.llm_end = ["Hello there. ", "And then"], end
    events = chat(client, text="Hi")
    assert {"type": "error", "stage": "llm", "message": message} in events
    assert events[-1]["type"] == "done" and events[-1]["reply"] == "Hello there. And then"
    assert [t["input"] for t in backends.sent("tts")] == ["Hello there."]  # the unfinished sentence is not spoken


def test_backend_connections_are_reused(client, backends):
    """TTS sentences and later turns reuse kept-alive connections instead of opening one per call."""
    chat(client, audio=WAV)
    chat(client, audio=WAV)
    tts = [port for path, port in backends.ports if path == "/tts/audio/speech"]
    assert len(tts) == 4
    assert len(set(tts)) < len(tts)
    stt = [port for path, port in backends.ports if path == "/v1/audio/transcriptions"]
    assert len(stt) == 2 and stt[1] in tts[:2]  # turn 2 starts on the connection turn 1 left in the pool


def test_stale_pooled_connection_is_retried(client, backends, replica):
    """A pooled connection the server has since dropped costs a retry on a new connection, not an error."""
    listener = socket.create_server(("127.0.0.1", 0))

    def hang_up():  # accepts, then closes as soon as a request arrives, like a server whose idle timeout just hit
        conn, _ = listener.accept()
        conn.recv(65536)
        conn.close()

    threading.Thread(target=hang_up, daemon=True).start()
    stale = http.client.HTTPConnection("127.0.0.1", listener.getsockname()[1], timeout=5)
    stale.connect()
    parts = urlsplit(backends.url)
    replica.pool.idle[(parts.scheme, parts.netloc)] = [stale]
    events = chat(client, audio=WAV)
    assert "error" not in types(events) and events[-1]["type"] == "done"
    assert len(backends.sent("stt")) == 1
    listener.close()


def test_cancelled_turn_pools_nothing(backends, replica):
    """Connections of an interrupted turn were shut, so none of them may go back to the pool."""
    test_disconnect_cancels_backend_requests(backends, replica)
    assert not any(replica.pool.idle.values())


def test_timeout_on_a_pooled_connection_is_not_retried(client, backends, replica, monkeypatch):
    """A pooled connection that times out may still have the request running, so the turn fails instead of resending."""
    listener = socket.create_server(("127.0.0.1", 0))
    held = []

    def hold():  # accepts and reads the request, then never answers
        conn, _ = listener.accept()
        conn.recv(65536)
        held.append(conn)

    threading.Thread(target=hold, daemon=True).start()
    slow = http.client.HTTPConnection("127.0.0.1", listener.getsockname()[1], timeout=5)
    slow.connect()
    parts = urlsplit(backends.url)
    replica.pool.idle[(parts.scheme, parts.netloc)] = [slow]
    monkeypatch.setattr(serve_chat, "BACKEND_TIMEOUT", 0.3)
    monkeypatch.setattr(serve_chat.Turn.request, "__defaults__", (0.3,))
    events = chat(client, audio=WAV)
    assert events[0]["type"] == "error" and events[0]["stage"] == "stt"
    assert backends.sent("stt") == []  # not resent to a new connection
    listener.close()


CALLER = {"X-Consumer": "svc", "X-Auth-Request-Email": "a@example.com", "Authorization": "Bearer secret"}


def caller_lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "ray.serve" and r.getMessage().endswith(" email=a@example.com")
    ]


def test_caller_is_logged(client, caplog):
    caplog.set_level(logging.INFO, "ray.serve")
    assert client.get("/health", headers=CALLER).status_code == 200
    assert (
        client.post("/api/chat", content=b"x" * 101, headers={**CALLER, "Content-Type": "application/json"}).status_code
        == 400
    )
    health, chat = caller_lines(caplog)
    assert health.startswith("GET /health 200 ") and health.endswith(" consumer=svc email=a@example.com")
    assert chat.startswith("POST /api/chat 400 ")
    assert "secret" not in caplog.text


@pytest.mark.parametrize(
    ("path", "title", "languages"),
    [("/tts/", "Text to speech", '"english"'), ("/stt/", "Speech to text", '"zh": "chinese"')],
)
def test_console_pages(client, path, title, languages):
    page = client.get(path)
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert f'<h1>{title} <span id="version">{serve_chat.VERSION}</span></h1>' in page.text
    assert "function buildForm(" in page.text and languages in page.text and "{{" not in page.text


def test_console_relays_with_the_replica_token(client, replica, backends):
    replica.config["tokens"] = {"STT": "stt-token", "LLM": "", "TTS": "tts-token"}
    browser = {"Authorization": "Bearer from-the-browser", "Cookie": "_oauth2_proxy=session"}
    assert client.get("/tts/version", headers=browser).json() == {"version": "0.34.0"}
    assert client.get("/stt/v1/models", headers=browser).json()["data"][0]["id"] == "whisper"
    assert client.get("/tts/openapi.json").json() == OPENAPI
    sent = dict(backends.headers)
    assert sent["GET /tts/version"]["Authorization"] == "Bearer tts-token" and "Cookie" not in sent["GET /tts/version"]
    assert sent["GET /v1/models"]["Authorization"] == "Bearer stt-token"


def test_console_relays_a_speech_stream(client, backends):
    response = client.post("/tts/v1/audio/speech", json={"input": "Hi", "voice": "bob", "stream_format": "sse"})
    assert response.status_code == 200 and response.headers["content-type"] == "text/event-stream"
    assert response.headers["x-sample-rate"] == "24000" and "transfer-encoding" not in response.headers
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    assert [e["type"] for e in events] == ["speech.audio.delta", "speech.audio.delta", "speech.audio.done"]
    assert backends.sent("tts") == [{"input": "Hi", "voice": "bob", "stream_format": "sse"}]


@pytest.mark.parametrize("endpoint", ["transcriptions", "translations"])
def test_console_relays_an_upload_untouched(client, backends, endpoint):
    response = client.post(
        f"/stt/v1/audio/{endpoint}", files={"file": ("a.wav", b"RIFF....WAVE")}, data={"language": "en"}
    )
    assert response.status_code == 200 and response.json() == backends.transcript
    (body,) = backends.sent("stt")
    sent = dict(backends.headers)[f"POST /v1/audio/{endpoint}"]
    boundary = sent["Content-Type"].partition("boundary=")[2]
    assert sent["Content-Type"].startswith("multipart/form-data") and boundary.encode() in body
    assert b'name="file"; filename="a.wav"' in body and b"RIFF....WAVE" in body and b'name="language"' in body


def test_console_passes_engine_errors_on(client, backends):
    backends.stt_status = 400
    response = client.post("/stt/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF")})
    assert response.status_code == 400 and response.json() == {"error": {"message": "STT broke"}}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/tts/v1/chat/completions"),
        ("POST", "/tts/version"),
        ("GET", "/stt/v1/audio/speech"),
        ("GET", "/tts/v1/audio/speech"),
    ],
)
def test_console_relays_only_its_engine_calls(client, backends, method, path):
    assert client.request(method, path).status_code == 404
    assert backends.headers == []


def test_console_engine_down_is_502(client, replica):
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    replica.config["tts_url"] = f"http://127.0.0.1:{port}/v1"
    response = client.get("/tts/v1/audio/voices")
    assert response.status_code == 502 and response.json()["error"].startswith("TTS unavailable")


def test_console_upload_limit(client, backends, monkeypatch):
    monkeypatch.setattr(serve_chat, "MAX_UPLOAD_BYTES", 100)
    response = client.post("/stt/v1/audio/transcriptions", files={"file": ("a.wav", b"x" * 200)})
    assert response.status_code == 400 and "between 1 and 100 bytes" in response.json()["error"]
    assert backends.headers == []


def test_engine_url():
    assert serve_chat.engine_url("https://tts.example/v1", "v1/audio/speech") == "https://tts.example/v1/audio/speech"
    assert serve_chat.engine_url("https://tts.example/v1", "version") == "https://tts.example/version"
    assert serve_chat.engine_url("http://h/tts", "openapi.json") == "http://h/tts/openapi.json"
