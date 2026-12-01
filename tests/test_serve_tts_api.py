"""serve_tts's HTTP surface on a replica with a fake Qwen3TTSModel."""

import asyncio
import base64
import io
import json
import logging
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import CODE_GROUPS, serve_client, tone, wav_bytes

import serve_tts

RATE = 24000


class FakeTTS:
    """Qwen3TTSModel as the replica uses it: one token per word, and a tone per synthesis."""

    def __init__(self, decoder=None):
        self.calls = []
        self.processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text: text.split()))
        self.model = SimpleNamespace(
            speech_tokenizer=SimpleNamespace(
                model=SimpleNamespace(decoder=decoder), get_output_sample_rate=lambda: RATE
            )
        )
        self.audio = tone(seconds=1.5, rate=RATE, amplitude=0.05)

    def create_voice_clone_prompt(self, ref_audio, ref_text):
        self.calls.append(("prompt", ref_audio, ref_text))
        return [SimpleNamespace(ref_code=torch.zeros((5, CODE_GROUPS), dtype=torch.long))]

    def generate_voice_clone(self, **kwargs):
        self.calls.append(("generate", kwargs))
        return [self.audio], RATE


def make_replica(voices_dir, tts=None):
    replica = object.__new__(cast(Any, serve_tts.TTS).func_or_class)
    replica.model_id = "Qwen/tiny"
    replica.voices_dir = voices_dir
    replica.tts = tts or FakeTTS()
    replica.job = None
    replica.cuda_graphs = True
    replica.stream_context = 300
    replica.prompts = {}
    replica.languages = ["auto", "chinese", "english"]
    replica.sampling = dict(serve_tts.SAMPLING)
    replica.device = "CPU / CUDA none"
    return replica


@pytest.fixture
def voices_dir(tmp_path):
    (tmp_path / "alice.wav").write_bytes(wav_bytes(tone(seconds=1.0, rate=RATE, amplitude=0.1), RATE))
    (tmp_path / "alice.txt").write_text("Hello there.", encoding="utf-8")
    (tmp_path / "bob.wav").write_bytes(wav_bytes(tone(seconds=1.0, rate=RATE), RATE))  # no transcript
    (tmp_path / "empty.wav").write_bytes(wav_bytes(tone(seconds=1.0, rate=RATE), RATE))
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def replica(voices_dir, no_cuda):
    return make_replica(voices_dir)


@pytest.fixture
def client(replica):
    yield serve_client(serve_tts, replica)
    serve_tts.api.dependency_overrides.clear()


def tts(client, **body):
    body = {"model": "tts-1", "input": "Hello world.", "voice": "alice", "response_format": "wav", **body}
    return client.post("/v1/audio/speech", json=body)


def openai_error(message, kind="invalid_request_error"):
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


def test_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert b"<html" in response.content.lower()
    assert f'<span id="version">{serve_tts.VERSION}</span>' in response.text


def test_health(client):
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert body["version"] == serve_tts.VERSION
    assert body["model"] == "Qwen/tiny"
    assert body["languages"] == ["auto", "chinese", "english"]
    assert body["sampling"]["top_k"] == {"default": 50, "min": 0, "max": 1024, "integer": True}
    assert body["sampling"]["max_tokens"]["default"] is None
    assert body["speed"] == {"default": 1.0, "min": 0.5, "max": 2.0}
    assert body["volume"] == {"default": -20.0, "min": -40.0, "max": -9.0}


def test_voices_need_a_transcript(client):
    voices = [{"id": "alice", "name": "alice"}, {"id": "empty", "name": "empty"}]
    assert client.get("/v1/audio/voices").json() == {"voices": voices}


def test_models(client):
    body = client.get("/v1/models").json()
    assert body == {"object": "list", "data": [{"id": "Qwen/tiny", "object": "model", "owned_by": "local"}]}


def test_unknown_route_is_json_404(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json() == openai_error("Not found")
    assert response.headers["cache-control"] == "no-store"


def test_synthesize_wav(client, replica):
    response = tts(client, seed=7, language="english", temperature=0.5, top_k=20)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["cache-control"] == "no-store"
    audio, rate = sf.read(io.BytesIO(response.content))
    assert rate == RATE
    assert audio.size == replica.tts.audio.size
    assert float(response.headers["X-Audio-Seconds"]) == pytest.approx(1.5)
    assert float(response.headers["X-Loudness-LUFS"]) == pytest.approx(-20.0, abs=0.1)
    assert response.headers["X-Loudness-Limited"] == "false"
    assert response.headers["X-Token-Limited"] == "false"
    assert response.headers["X-Peak-CUDA-GB"] == "1.50"
    for header in ("X-Synthesis-Seconds", "X-RTF"):
        float(response.headers[header])

    (_, call) = replica.tts.calls[-1]
    assert call["text"] == "Hello world."
    assert call["language"] == "english"
    assert call["do_sample"] is True and call["temperature"] == 0.5
    assert call["top_k"] == 20 and call["top_p"] == 1.0 and call["repetition_penalty"] == 1.05
    assert call["max_new_tokens"] == serve_tts.MIN_SPEECH_TOKEN_BUDGET  # 2 words is under the minimum budget


def test_synthesize_defaults(client, replica):
    assert tts(client).status_code == 200
    (_, call) = replica.tts.calls[-1]
    assert call["language"] == "Auto"
    assert call["temperature"] == 0.9


def test_greedy_leaves_temperature_unset(client, replica):
    assert tts(client, temperature=0).status_code == 200
    (_, call) = replica.tts.calls[-1]
    assert call["do_sample"] is False and call["temperature"] is None


def test_speed_and_volume(client, replica):
    response = tts(client, speed=2.0, volume=-30)
    assert response.status_code == 200
    assert float(response.headers["X-Audio-Seconds"]) == pytest.approx(0.75)
    assert float(response.headers["X-Loudness-LUFS"]) == pytest.approx(-30.0, abs=0.1)


def test_loud_target_is_limited(client, replica):
    replica.tts.audio = replica.tts.audio.copy()
    replica.tts.audio[100] = 0.5  # a click that would clip at the gain the tone needs
    response = tts(client, volume=-9)
    assert response.status_code == 200
    assert response.headers["X-Loudness-Limited"] == "true"


def test_token_budget_scales_with_text(client, replica):
    text = " ".join(["word"] * 100)
    assert tts(client, input=text).status_code == 200
    (_, call) = replica.tts.calls[-1]
    assert call["max_new_tokens"] == 100 * serve_tts.SPEECH_TOKEN_BUDGET_PER_TEXT_TOKEN


def test_explicit_max_tokens(client, replica):
    assert tts(client, max_tokens=500).status_code == 200
    assert replica.tts.calls[-1][1]["max_new_tokens"] == 500


def test_text_too_long_for_max_tokens(client):
    response = tts(client, input=" ".join(["word"] * 30), max_tokens=100)
    assert response.status_code == 413
    assert response.json() == openai_error("Text is 30 tokens; at most 25 fit in max_tokens")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"input": ""}, "Enter between 1 and 20000 characters"),
        ({"input": "   "}, "Enter between 1 and 20000 characters"),
        ({"input": "x" * 20_001}, "Enter between 1 and 20000 characters"),
        ({"input": 5}, "Enter between 1 and 20000 characters"),
        ({"voice": "bob"}, "Select a reference voice with an exact transcript"),
        ({"voice": "../alice"}, "Select a reference voice with an exact transcript"),
        ({"seed": -1}, "Seed must be between 0 and 4294967295"),
        ({"seed": 2**32}, "Seed must be between 0 and 4294967295"),
        ({"stream_format": "sse", "speed": 1.5}, "speed is not supported when streaming"),
        ({"response_format": "aac"}, "response_format must be one of: mp3, opus, flac, wav, pcm"),
        ({"stream_format": "ndjson"}, "stream_format must be audio or sse"),
        ({"opus_page_ms": 20}, "opus_page_ms must be between 50 and 1600"),
        ({"opus_page_ms": 1601}, "opus_page_ms must be between 50 and 1600"),
        ({"opus_page_ms": "NaN"}, "opus_page_ms must be between 50 and 1600"),
        ({"opus_page_ms": 100}, "opus_page_ms requires streamed opus"),
        (
            {"stream_format": "audio", "response_format": "flac"},
            "A streamed response_format must be one of: mp3, opus, wav, pcm",
        ),
        ({"voice": "alloy"}, "Select a reference voice with an exact transcript"),
        ({"speed": 0.4}, "speed must be between 0.5 and 2.0"),
        ({"speed": 2.1}, "speed must be between 0.5 and 2.0"),
        ({"volume": -41}, "volume must be between -40.0 and -9.0 LUFS"),
        ({"volume": -8}, "volume must be between -40.0 and -9.0 LUFS"),
        ({"language": "klingon"}, "Language must be one of: auto, chinese, english"),
        ({"temperature": 1.6}, "temperature must be between 0.0 and 1.5"),
        ({"top_k": -1}, "top_k must be between 0 and 1024"),
        ({"top_p": 0.01}, "top_p must be between 0.05 and 1.0"),
        ({"repetition_penalty": 0.9}, "repetition_penalty must be between 1.0 and 3.0"),
        ({"max_tokens": 0}, "max_tokens must be between 1 and 4096"),
        ({"max_tokens": 4097}, "max_tokens must be between 1 and 4096"),
        ({"speed": "fast"}, "could not convert string to float: 'fast'"),
    ],
)
def test_invalid_requests(client, replica, body, message):
    response = tts(client, **body)
    assert response.status_code == 400
    assert response.json() == openai_error(message)
    assert response.headers["cache-control"] == "no-store"
    assert not [c for c in replica.tts.calls if c[0] == "generate"]


@pytest.mark.parametrize("content", [b"", b"x" * 100_001, b"not json", b"[]", b'{"voice": "alice"}'])
def test_malformed_bodies(client, content):
    response = client.post("/v1/audio/speech", content=content)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_empty_transcript_fails_per_request(client):
    response = tts(client, voice="empty")
    assert response.status_code == 500
    assert response.json() == openai_error("Reference transcript is empty", "server_error")


@pytest.mark.parametrize(
    ("audio", "message"),
    [
        (np.zeros(0, dtype=np.float32), "Model generated no audio"),
        (np.full(100, np.nan, dtype=np.float32), "Model generated non-finite audio"),
    ],
)
def test_bad_model_output_is_500(client, replica, audio, message):
    replica.tts.audio = audio
    response = tts(client)
    assert response.status_code == 500
    assert response.json() == openai_error(message, "server_error")


def test_prompts_are_cached_until_files_change(client, replica, voices_dir):
    assert tts(client).status_code == 200
    assert tts(client).status_code == 200
    prompts = [c for c in replica.tts.calls if c[0] == "prompt"]
    assert prompts == [("prompt", str(voices_dir / "alice.wav"), "Hello there.")]

    (voices_dir / "alice.txt").write_text("Changed.", encoding="utf-8")
    assert tts(client).status_code == 200
    prompts = [c for c in replica.tts.calls if c[0] == "prompt"]
    assert prompts[-1] == ("prompt", str(voices_dir / "alice.wav"), "Changed.")


def test_disconnect_stops_generation(replica):
    """A cancelled request (client gone) sets the job's stop event and waits for generation to end."""
    started, stopped = threading.Event(), threading.Event()

    def generate(text, voice, seed, speed, volume, language, sampling, job, response_format):
        started.set()
        assert job.stop.wait(5)
        stopped.set()
        raise serve_tts.ClientGone

    replica.generate = generate

    async def main():
        body = json.dumps({"input": "Hello", "voice": "alice"}).encode()

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        from starlette.requests import Request

        request = Request({"type": "http", "method": "POST", "path": "/v1/audio/speech", "headers": []}, receive)
        task = asyncio.ensure_future(replica.speech(request))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()  # generation finished before the handler gave the replica back

    asyncio.run(main())


def sse(response):
    return [json.loads(event.removeprefix("data: ")) for event in response.text.split("\n\n") if event]


def streaming_replica(voices_dir, tiny_decoder, frames=30, error=None):
    """A replica whose talker streams `frames` random codec frames, then finishes or raises `error`."""
    replica = make_replica(voices_dir, FakeTTS(tiny_decoder))
    generated = torch.randint(0, 32, (frames, CODE_GROUPS))

    def run(text, voice, seed, language, sampling, job):
        replica.started = time.perf_counter()
        for frame in generated:
            job.stream.frame(frame)
        if error is not None:
            raise error
        job.token_limited = True
        job.stream.flush()
        raise serve_tts.StreamFinished

    replica.run = run
    return replica


def stream(replica, **body):
    client = serve_client(serve_tts, replica)
    try:
        return tts(client, **body)
    finally:
        serve_tts.api.dependency_overrides.clear()


def test_stream_sse(voices_dir, no_cuda, tiny_decoder):
    replica = streaming_replica(voices_dir, tiny_decoder)
    response = stream(replica, stream_format="sse", response_format="pcm", volume=-25)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Sample-Rate"] == str(RATE)
    events = sse(response)
    assert [e["type"] for e in events] == [*["speech.audio.delta"] * 3, "speech.audio.done"]  # 12 + 12 + 6 frames
    pcm = b"".join(base64.b64decode(e["audio"]) for e in events[:-1])
    samples = 30 * int(tiny_decoder.total_upsample)
    assert len(pcm) == 2 * samples
    done = events[-1]
    assert done["usage"] == {"input_tokens": 2, "output_tokens": 30, "total_tokens": 32}
    assert done["audio_seconds"] == pytest.approx(samples / RATE, abs=0.01)
    assert done["token_limited"] is True
    assert done["peak_cuda_gb"] == 1.5
    reference = serve_tts.integrated_loudness(tone(seconds=1.0, rate=RATE, amplitude=0.1), RATE)
    assert done["gain_db"] == pytest.approx(-25 - reference, abs=0.1)
    assert {"synthesis_seconds", "first_audio_seconds", "rtf", "clipped_samples"} <= done.keys()


@pytest.mark.parametrize(
    ("response_format", "media_type"),
    [("pcm", "audio/pcm"), ("wav", "audio/wav"), ("mp3", "audio/mpeg"), ("opus", "audio/ogg")],
)
@pytest.mark.parametrize("stream_format", ["audio", "sse"])
def test_stream_formats(voices_dir, no_cuda, tiny_decoder, response_format, media_type, stream_format):
    """Each format, streamed piece by piece, decodes to the whole clip."""
    replica = streaming_replica(voices_dir, tiny_decoder, frames=150)
    response = stream(replica, stream_format=stream_format, response_format=response_format)
    assert response.status_code == 200, response.text
    if stream_format == "sse":
        data = b"".join(base64.b64decode(e["audio"]) for e in sse(response) if e["type"] == "speech.audio.delta")
    else:
        assert response.headers["content-type"] == media_type
        data = response.content
    samples = 150 * int(tiny_decoder.total_upsample)
    if response_format == "pcm":
        assert len(data) == 2 * samples
        return
    info = sf.info(io.BytesIO(data))
    assert info.samplerate == RATE
    decoded = sf.read(io.BytesIO(data))[0].size
    if response_format == "wav":
        assert decoded == samples
    else:  # MP3 and Opus add encoder delay and padding
        assert decoded == pytest.approx(samples, abs=2000)
        assert info.frames == pytest.approx(samples, abs=2000)


def ogg_granule(data):
    """The last granule position (48 kHz samples) in a run of whole Ogg pages."""
    position, granule = 0, 0
    while position < len(data):
        assert data[position : position + 4] == b"OggS"
        segments = data[position + 26]
        granule = max(granule, struct.unpack_from("<q", data, position + 6)[0])
        position += 27 + segments + sum(data[position + 27 : position + 27 + segments])
    return granule


def noise(seconds):
    samples = np.random.default_rng(0).normal(0, 0.1, int(seconds * RATE))
    return (np.clip(samples, -1, 1) * 32767).astype("<i2")


@pytest.mark.parametrize("page_ms", [50, 100, 200])
def test_stream_opus_sends_each_piece(page_ms):
    """Each fed piece comes out in whole Ogg pages, short of at most a page and the packet in progress."""
    encoder = serve_tts.StreamEncoder("opus", RATE, page_ms)
    piece = serve_tts.STREAM_FRAMES * RATE * 2 // 25  # 12.5 Hz codec frames
    audio, data = noise(5), b""
    for start in range(0, audio.size, piece):
        data += encoder.feed(audio[start : start + piece].tobytes())
        fed_ms = 1000 * min(start + piece, audio.size) / RATE
        assert ogg_granule(data) / 48 >= fed_ms - page_ms - 40
    data += encoder.close()
    assert sf.info(io.BytesIO(data)).frames == audio.size
    position, previous, longest = 0, 0, 0
    while position < len(data):
        segments = data[position + 26]
        granule = struct.unpack_from("<q", data, position + 6)[0]
        if not data[position + 5] & 4:  # final page includes encoder padding
            longest = max(longest, granule - previous)
        previous = granule
        position += 27 + segments + sum(data[position + 27 : position + 27 + segments])
    assert longest == ((page_ms + 19) // 20) * 960


def test_stream_opus_page_request(client, replica):
    page_sizes = []

    async def record(options, response_format, stream_format, opus_page_ms):
        page_sizes.append(opus_page_ms)
        return serve_tts.Response(status_code=200)

    replica.stream_speech = record
    response = tts(client, stream_format="sse", response_format="opus", opus_page_ms=200)
    assert response.status_code == 200
    assert page_sizes == [200]


@pytest.mark.parametrize(("level", "target"), [(serve_tts.OPUS_COMPRESSION, 32), (0.5, 131)])
@pytest.mark.parametrize("stream", [False, True])
def test_opus_bitrate(monkeypatch, level, target, stream):
    """Clips and streams follow OPUS_COMPRESSION; libopus's own default (~27 kb/s here) would not."""
    monkeypatch.setattr(serve_tts, "OPUS_COMPRESSION", level)
    audio = noise(10)
    if stream:
        encoder = serve_tts.StreamEncoder("opus", RATE)
        data = encoder.feed(audio.tobytes()) + encoder.close()
    else:
        data = serve_tts.encode(audio.astype(np.float32) / 32767, RATE, "opus")[0]
    overhead = 3.7 if stream else 0  # three 20 ms packets per page at the 50 ms minimum
    assert 8 * len(data) / 10 / 1000 == pytest.approx(target + overhead, rel=0.12)


@pytest.mark.parametrize("stream_format", ["audio", "sse"])
def test_stream_error_before_audio_is_500(voices_dir, no_cuda, tiny_decoder, stream_format):
    replica = streaming_replica(voices_dir, tiny_decoder, frames=0, error=RuntimeError("CUDA out of memory"))
    response = stream(replica, stream_format=stream_format)
    assert response.status_code == 500
    assert response.json() == openai_error("CUDA out of memory", "server_error")


def test_stream_error_after_audio(voices_dir, no_cuda, tiny_decoder):
    replica = streaming_replica(voices_dir, tiny_decoder, frames=20, error=RuntimeError("CUDA out of memory"))
    events = sse(stream(replica, stream_format="sse"))
    assert [e["type"] for e in events] == ["speech.audio.delta", "error"]
    assert events[-1]["error"] == openai_error("CUDA out of memory", "server_error")["error"]


def test_raw_stream_error_after_audio_ends_it_unfinished(voices_dir, no_cuda, tiny_decoder):
    replica = streaming_replica(voices_dir, tiny_decoder, frames=20, error=RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        stream(replica, stream_format="audio")


def test_stream_without_hook_is_an_error(voices_dir, no_cuda, tiny_decoder):
    """generate_voice_clone returning normally means the talker hooks did not run."""
    replica = make_replica(voices_dir, FakeTTS(tiny_decoder))
    replica.run = lambda *a: setattr(replica, "started", 0.0)
    response = stream(replica, stream_format="sse")
    assert response.status_code == 500
    assert response.json() == openai_error("Generation ended without streaming", "server_error")


def test_finished_stream_is_not_abandoned(voices_dir, no_cuda, tiny_decoder, monkeypatch):
    """The thread emits `done` just before it returns; a stream that got there is not logged as a disconnect."""
    replica = streaming_replica(voices_dir, tiny_decoder, frames=6)
    generate_stream = replica.generate_stream

    def slow_return(*args, **kwargs):
        generate_stream(*args, **kwargs)
        time.sleep(0.3)  # still running when the response body sees `done`

    replica.generate_stream = slow_return
    logged = []
    monkeypatch.setattr(serve_tts.logger, "info", lambda message, *args: logged.append(message))
    events = sse(stream(replica, stream_format="sse"))
    assert events[-1]["type"] == "speech.audio.done"
    assert not [m for m in logged if "abandoned" in m]


def stream_options(replica):
    sampling = {name: d for name, (_, d, _, _) in replica.sampling.items()}
    return {
        "text": "Hello",
        "voice": "alice",
        "seed": 0,
        "speed": 1.0,
        "volume": -23.0,
        "language": "auto",
        "sampling": sampling,
        "text_tokens": 1,
    }


def test_stream_disconnect_stops_generation(voices_dir, no_cuda, tiny_decoder):
    """A streamed request whose client goes away sets the job's stop event and waits for generation to end."""
    replica = make_replica(voices_dir, FakeTTS(tiny_decoder))
    stopped = threading.Event()

    def run(text, voice, seed, language, sampling, job):
        """Streams one piece, then waits as the talker hook would until the disconnect stops it."""
        replica.started = time.perf_counter()
        for frame in torch.randint(0, 32, (serve_tts.STREAM_FRAMES, CODE_GROUPS)):
            job.stream.frame(frame)
        assert job.stop.wait(5)
        stopped.set()
        raise serve_tts.ClientGone

    replica.run = run

    async def main():
        response = await replica.stream_speech(stream_options(replica), "pcm", "audio")
        pieces, first = [], asyncio.Event()

        async def consume():
            async for piece in response.body_iterator:
                pieces.append(piece)
                first.set()

        consumer = asyncio.ensure_future(consume())
        await asyncio.wait_for(first.wait(), 5)
        consumer.cancel()  # what Starlette does to the response body when the client disconnects
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert stopped.is_set()  # generation finished before the response gave the replica back
        assert len(pieces) == 1  # nothing after the disconnect

    asyncio.run(main())


def test_stream_disconnect_before_audio_stops_generation(voices_dir, no_cuda, tiny_decoder):
    """A client that leaves while the first piece is still being generated stops generation too."""
    replica = make_replica(voices_dir, FakeTTS(tiny_decoder))
    started, stopped = threading.Event(), threading.Event()

    def run(text, voice, seed, language, sampling, job):
        replica.started = time.perf_counter()
        started.set()
        assert job.stop.wait(5)
        stopped.set()
        raise serve_tts.ClientGone

    replica.run = run

    async def main():
        task = asyncio.ensure_future(replica.stream_speech(stream_options(replica), "mp3", "sse"))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    asyncio.run(main())


@pytest.mark.parametrize(
    ("response_format", "media_type", "container"),
    [
        (None, "audio/mpeg", "MP3"),
        ("opus", "audio/ogg", "OGG"),
        ("flac", "audio/flac", "FLAC"),
        ("wav", "audio/wav", "WAV"),
    ],
)
def test_formats(client, replica, response_format, media_type, container):
    body: dict[str, Any] = {"model": "tts-1", "input": "Hello world.", "voice": "alice", "instructions": "Cheerfully."}
    if response_format:
        body["response_format"] = response_format
    response = client.post("/v1/audio/speech", json={**body, "speed": 1.5})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == media_type
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["X-Sample-Rate"] == str(RATE)
    assert float(response.headers["X-Audio-Seconds"]) == pytest.approx(1.0)
    info = sf.info(io.BytesIO(response.content))
    assert info.format == container and info.samplerate == RATE
    assert info.duration == pytest.approx(1.0, abs=0.1)


def test_pcm(client, replica):
    response = tts(client, response_format="pcm")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert len(response.content) == 2 * replica.tts.audio.size


CALLER = {"X-Consumer": "svc", "X-Auth-Request-Email": "a@example.com", "Authorization": "Bearer secret"}


def caller_lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "ray.serve" and r.getMessage().endswith(" email=a@example.com")
    ]


def test_caller_is_logged(client, caplog):
    caplog.set_level(logging.INFO, "ray.serve")
    assert client.get("/v1/health", headers=CALLER).status_code == 200
    body = {"input": "Hello world.", "voice": "alice"}
    assert client.post("/v1/audio/speech", json=body, headers=CALLER).status_code == 200
    health, synth = caller_lines(caplog)
    assert health.startswith("GET /v1/health 200 ") and health.endswith(" consumer=svc email=a@example.com")
    assert synth.startswith("POST /v1/audio/speech 200 ")
    assert "secret" not in caplog.text
