"""serve_meeting's transcription API and live stream, on a replica with a fake Whisper."""

import json
import logging
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from conftest import serve_client, tone

import serve_meeting
from speech_languages import TO_LANGUAGE_CODE


@pytest.fixture
def replica(monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1e9)  # no previews, except in test_stream_previews
    replica = object.__new__(cast(Any, serve_meeting.Meeting).func_or_class)
    replica.diarizer = None
    replica.calls = []
    replica.config = {"stt_url": "http://localhost:9/v1", "stt_token": "test"}
    replica.detector = lambda: loud  # exact cuts; Silero itself is tested on real speech below

    async def transcribe(audio, language, prompt="", **_):
        replica.calls.append((audio, language))
        return [(0.0, len(audio) / 16000, "Hello world.")], language or "fr"

    replica.transcribe = transcribe
    return replica


@pytest.fixture
def client(replica):
    yield serve_client(serve_meeting, replica)
    serve_meeting.api.dependency_overrides.clear()


FRAME = serve_meeting.Segmenter.FRAME / 16000  # seconds


def speech(seconds, amplitude=0.1):
    """A tone: speech to the `loud` detector, which the cutting-rule tests use."""
    return tone(seconds=seconds, rate=16000, amplitude=amplitude)


def silence(seconds):
    return np.zeros(round(seconds * 16000), dtype=np.float32)


def loud(frame):
    """A stand-in for Silero VAD with exact answers: a frame louder than -40 dBFS is speech."""
    return 0.9 if np.sqrt(np.mean(np.square(frame))) > 0.01 else 0.0


def segment(audio, segmenter=None, step=1600):
    """Pieces of `audio` fed in 0.1 s chunks, as the page sends them, then flushed."""
    segmenter = segmenter or serve_meeting.Segmenter(loud)
    pieces = [p for i in range(0, len(audio), step) for p in segmenter.feed(audio[i : i + step])]
    return pieces + segmenter.flush()


def spans(pieces):
    return [(round(p["start"], 2), round(p["end"], 2), p["paragraph"]) for p in pieces]


def test_short_speech_is_one_piece_trimmed_to_speech():
    pieces = segment(np.concatenate([silence(1.0), speech(2.0), silence(1.0)]))
    # Speech in frames 31 (0.992 s, which holds its first 8 ms) to 93; 10 frames (0.32 s) of margin each side.
    assert spans(pieces) == [(round(21 * FRAME, 2), round(104 * FRAME, 2), True)]
    assert pieces[0]["audio"].size == 83 * 512


def test_pause_after_min_seconds_ends_a_piece():
    # The 0.2 s pause at 3 s is too early; the one at 6 s ends the piece once 8 quiet frames (0.256 s) have gone by.
    audio = np.concatenate([speech(3.0), silence(0.2), speech(2.8), silence(0.5), speech(2.0)])
    pieces = spans(segment(audio))
    assert len(pieces) == 2 and pieces[0][:1] == (0.0,) and pieces[1][2] is False
    assert 6.0 < pieces[0][1] < 6.3 and pieces[0][1] == pieces[1][0]


def test_long_speech_is_cut_at_the_frame_least_like_speech_by_max_seconds():
    audio = speech(20.0, amplitude=0.2)
    dip = round(9.0 / FRAME)  # one frame that isn't speech, too short for a pause
    audio[dip * 512 : (dip + 1) * 512] = 0
    assert spans(segment(audio)) == [
        (0.0, round((dip + 1) * FRAME, 2), True),
        (round((dip + 1) * FRAME, 2), 20.0, False),
    ]


def test_silence_is_dropped_and_a_long_gap_starts_a_paragraph():
    audio = np.concatenate([speech(1.0), silence(12.0), speech(1.0), silence(1.0), speech(1.0)])
    pieces = spans(segment(audio, serve_meeting.Segmenter(loud, min_seconds=1.0)))
    assert [(round(start), paragraph) for start, _, paragraph in pieces] == [(0, True), (13, True), (15, False)]


def test_no_speech_gives_no_pieces():
    assert segment(silence(30.0)) == []
    assert segment(np.concatenate([silence(5.0), speech(0.1), silence(5.0)])) == []


def test_short_runs_of_speech_do_not_count():
    # 0.2 s blips (a beat, a clatter) from 3 s to 6 s, between sentences at 0 s and 7 s: they make no piece, and the
    # sentences are still apart enough for two paragraphs.
    blips = np.concatenate([np.concatenate([speech(0.2), silence(0.4)]) for _ in range(5)])
    audio = np.concatenate([speech(2.0), silence(1.0), blips, silence(1.0), speech(2.0)])
    pieces = spans(segment(audio, serve_meeting.Segmenter(loud, min_seconds=1.0)))
    assert [p[2] for p in pieces] == [True, True]
    assert pieces[0][1] < 2.4 and pieces[1][0] > 6.6


CLIP = Path(__file__).with_name("data") / "speech.flac"  # two sentences 0.5 s apart, from macOS `say`


def music(seconds, level_db, rng):
    """Music with a beat, which a loudness detector took for continuous speech."""
    t = np.arange(round(seconds * 16000)) / 16000
    chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7)]
    bar = (t // 2).astype(int) % len(chords)
    beat = 0.05 + 0.95 * np.exp(-((t % 0.5) * 12))
    out = sum(np.sin(2 * np.pi * np.array([c[k] for c in chords])[bar] * t) for k in range(3)) * beat
    out = out + rng.standard_normal(t.size) * np.exp(-(((t + 0.25) % 0.5) * 40)) * 0.5
    return (out * 10 ** (level_db / 20) / np.sqrt(np.mean(out**2))).astype(np.float32)


@pytest.fixture(scope="module")
def silero():
    return cast(Any, serve_meeting.Meeting).func_or_class.detector


def test_silero_finds_paragraphs_under_music(silero):
    import soundfile as sf

    clip, _ = sf.read(CLIP, dtype="float32")
    voice = np.concatenate([clip, silence(3.0), clip, silence(3.0), clip])
    starts = [0.0, clip.size / 16000 + 3, 2 * (clip.size / 16000 + 3)]
    rng = np.random.default_rng(0)
    for level in (None, -45, -35, -25, -20):
        audio = voice if level is None else voice + music(voice.size / 16000, level, rng)
        pieces = segment(audio, serve_meeting.Segmenter(silero(None)))
        paragraphs = [p["start"] for p in pieces if p["paragraph"]]
        assert len(paragraphs) == 3 and all(abs(p - s) < 0.5 for p, s in zip(paragraphs, starts, strict=True)), (
            level,
            spans(pieces),
        )


def test_silero_drops_music_noise_and_silence(silero):
    rng = np.random.default_rng(1)
    for audio in (music(30.0, -20, rng), (rng.standard_normal(30 * 16000) * 0.03).astype(np.float32), silence(30.0)):
        assert segment(audio, serve_meeting.Segmenter(silero(None))) == []


def pcm(audio):
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def stream(client, audio, query=""):
    """Events of a live transcription of `audio`, sent in 0.1 s chunks."""
    events: list[dict] = []
    with client.websocket_connect(f"/api/stream{query}") as ws:
        for i in range(0, len(audio), 1600):
            ws.send_bytes(pcm(audio[i : i + 1600]))
        ws.send_text(json.dumps({"type": "stop"}))
        while not events or events[-1]["type"] != "done":
            events.append(ws.receive_json())
    return events


def test_stream_transcribes_pieces_with_context(client, replica):
    prompts = []

    async def transcribe(audio, language, prompt="", **_):
        prompts.append((prompt, language))
        return [(0.0, len(audio) / 16000, f"Piece {len(prompts)}.")], language or "fr"

    replica.transcribe = transcribe
    audio = np.concatenate([speech(5.5), silence(3.0), speech(2.0), silence(0.5), speech(1.0)])
    events = stream(client, audio)
    assert [e.pop("seconds") >= 0 for e in events[:-1]] == [True] * 3
    assert events == [
        {"type": "segment", "start": 0.0, "end": 5.76, "text": "Piece 1.", "language": "french", "paragraph": True},
        {"type": "segment", "start": 8.16, "end": 10.78, "text": "Piece 2.", "language": "french", "paragraph": True},
        {"type": "segment", "start": 10.78, "end": 12.0, "text": "Piece 3.", "language": "french", "paragraph": False},
        {"type": "done"},
    ]
    # Each piece gets the text so far as its prompt; parts at least MIN_DETECT_SECONDS re-detect, shorter ones reuse.
    assert prompts == [("", None), ("Piece 1.", None), ("Piece 1. Piece 2.", "fr")]


def test_stream_switches_language_and_keeps_context_per_language(client, replica):
    calls: list[tuple[str | None, str]] = []
    # Piece 1 is en, piece 2 switches to zh (and retries without the en prompt), piece 3 switches back to en.
    detected = ["en", "zh", "en"]
    piece = 0

    async def transcribe(audio, language, prompt="", **_):
        nonlocal piece
        calls.append((language, prompt))
        if language is None:
            lang = detected[piece]
            piece += 1
        else:
            lang = language
        if lang == "zh":
            text = "污染" if "Hello." in prompt else "你好。"
        else:
            text = "Polluted" if "你好。" in prompt else ("Back." if "Hello." in prompt else "Hello.")
        return [(0.0, len(audio) / 16000, text)], lang

    replica.transcribe = transcribe
    audio = np.concatenate([speech(5.5), silence(3.0), speech(5.5), silence(3.0), speech(5.5)])
    events = [e for e in stream(client, audio) if e["type"] == "segment"]
    assert [(e["language"], e["text"]) for e in events] == [
        ("english", "Hello."),
        ("chinese", "你好。"),
        ("english", "Back."),
    ]
    assert calls == [
        (None, ""),
        (None, "Hello."),
        ("zh", ""),
        (None, "你好。"),
        ("en", "Hello."),
    ]


def test_stream_fixed_language_never_redetects(client, replica):
    audio = np.concatenate([speech(5.5), silence(3.0), speech(5.5)])
    events = [e for e in stream(client, audio, "?language=zh") if e["type"] == "segment"]
    assert [e["language"] for e in events] == ["chinese", "chinese"]
    assert [lang for _, lang in replica.calls] == ["zh", "zh"]


def test_stream_previews_reuse_last_detected_language(client, replica, monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1.0)
    calls: list[tuple[bool, str | None]] = []

    async def transcribe(audio, language, prompt="", timed=False, **_):
        calls.append((timed, language))
        return [(0.0, len(audio) / 16000, "你好。")], language or "zh"

    replica.transcribe = transcribe
    stream(client, np.concatenate([speech(6.0), silence(1.0), speech(6.0), silence(1.0)]))
    finals = [i for i, (timed, _) in enumerate(calls) if timed]
    assert len(finals) == 2
    # Both final pieces detect fresh; previews after the first final reuse its detected language.
    assert calls[finals[0]] == (True, None) and calls[finals[1]] == (True, None)
    later_previews = [lang for timed, lang in calls[finals[0] + 1 : finals[1]] if not timed]
    assert later_previews and all(lang == "zh" for lang in later_previews)


@pytest.mark.parametrize(("text", "kept"), [("word " * 200, 399), ("今天天气很好。" * 100, 133)])
def test_context_keeps_the_end_that_fits_a_whisper_prompt(text, kept):
    tail = serve_meeting.context_tail(text.strip())
    assert len(tail) == kept and text.strip().endswith(tail)
    assert len(tail.encode()) <= serve_meeting.CONTEXT_BYTES


def test_stream_context_stays_within_the_prompt_limit(client, replica):
    prompts = []

    async def transcribe(audio, language, prompt="", **_):
        prompts.append(prompt)
        return [(0.0, len(audio) / 16000, "很长的会议记录。" * 30)], "zh"

    replica.transcribe = transcribe
    stream(client, np.concatenate([speech(5.5), silence(3.0), speech(5.5), silence(3.0), speech(1.0)]))
    assert len(prompts) == 3 and prompts[0] == ""
    assert all(0 < len(p.encode()) <= serve_meeting.CONTEXT_BYTES for p in prompts[1:])


def test_stream_previews_the_piece_being_spoken(client, replica, monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1.0)
    seen = []

    async def transcribe(audio, language, prompt="", **_):
        seen.append(audio.size / 16000)
        return [(0.0, len(audio) / 16000, f"{audio.size / 16000:.1f} s.")], "en"

    replica.transcribe = transcribe
    events = stream(client, np.concatenate([speech(8.0), silence(1.0), speech(3.0)]))
    partials = [e for e in events if e["type"] == "partial"]
    segments = [e for e in events if e["type"] == "segment"]
    assert [s["start"] for s in segments] == [0.0, 8.67]
    assert len(partials) >= 3
    for p in partials:  # each previews a piece that later ends, and comes before it
        segment_at = next(i for i, e in enumerate(events) if e["type"] == "segment" and e["start"] == p["start"])
        assert events.index(p) < segment_at
    texts = [float(p["text"].split()[0]) for p in partials if p["start"] == 0.0]
    assert texts == sorted(texts) and texts[-1] < 8.3  # growing previews of the first piece, never past its end


def test_stream_language_is_given(client, replica):
    events = stream(client, speech(1.0), "?language=English")
    assert events[0]["language"] == "english" and replica.calls[-1][1] == "en"


def test_stt_token_trailing_newline_is_stripped(client, replica, monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1e9)
    replica.config = {"stt_url": "http://localhost:9/v1", "stt_token": "test\n"}
    import httpx

    seen = []

    def whisper(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"language": "en", "segments": []})

    del replica.transcribe
    replica.whisper = httpx.AsyncClient(transport=httpx.MockTransport(whisper))
    stream(client, speech(1.0))
    assert seen == ["Bearer test"]


def test_stream_skips_empty_text(client, replica):
    async def empty(*args, **kwargs):
        return [], "en"

    replica.transcribe = empty
    assert stream(client, speech(1.0)) == [{"type": "done"}]


def test_stream_retries_an_empty_turn_with_a_shorter_prompt(client, replica):
    first, prompts = " ".join(["Word"] * 40) + ".", []

    async def transcribe(audio, language, prompt="", **_):
        prompts.append(prompt)
        if len(prompt.encode()) > serve_meeting.RETRY_BYTES:
            return [], "en"  # Whisper ending at once after a long prompt
        return [(0.0, len(audio) / 16000, "Recovered." if prompt else first)], "en"

    replica.transcribe = transcribe
    events = stream(client, np.concatenate([speech(5.5), silence(3.0), speech(1.0)]))
    assert [e["text"] for e in events if e["type"] == "segment"] == [first, "Recovered."]
    assert prompts == ["", first, serve_meeting.context_tail(first, serve_meeting.RETRY_BYTES)]


def test_stream_reports_failed_pieces_and_goes_on(client, replica):
    prompts = []

    async def transcribe(audio, language, prompt="", **_):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise RuntimeError("CUDA error")
        return [(0.0, len(audio) / 16000, "Later.")], "en"

    replica.transcribe = transcribe
    events = stream(client, np.concatenate([speech(5.5), silence(3.0), speech(1.0)]))
    assert [e["type"] for e in events] == ["error", "segment", "done"]
    assert events[0]["message"] == "CUDA error"
    assert prompts == ["", ""]


def test_stream_rejects_unknown_language(client, replica):
    with client.websocket_connect("/api/stream?language=klingon") as ws:
        assert ws.receive_json() == {"type": "error", "message": "Unknown language: klingon"}
    assert not replica.calls


def test_stream_ignores_other_text_messages(client, replica):
    with client.websocket_connect("/api/stream") as ws:
        ws.send_text("not json")
        ws.send_text(json.dumps(["stop"]))
        ws.send_bytes(pcm(speech(1.0)) + b"\x00")  # the odd byte is dropped
        ws.send_text(json.dumps({"type": "stop"}))
        assert ws.receive_json()["type"] == "segment"
        assert ws.receive_json() == {"type": "done"}
    assert replica.calls[0][0].size == 16000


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
    with client.websocket_connect("/api/stream", headers=CALLER) as ws:
        ws.send_text(json.dumps({"type": "stop"}))
        assert ws.receive_json() == {"type": "done"}
    health, stream = caller_lines(caplog)
    assert health.startswith("GET /health 200 ") and health.endswith(" consumer=svc email=a@example.com")
    assert stream.startswith("WS /api/stream accepted ")
    assert "secret" not in caplog.text


def test_stream_speaker_turns(client, replica):
    one, both = {"speaker": 1, "overlap": False}, {"speaker": None, "overlap": True}

    class TwoTurns:
        def turns(self, audio, profiles):
            return [(0, 24000, one), (24000, len(audio), both)]

    calls = []

    async def transcribe(audio, language, prompt="", **_):
        calls.append((audio.size, prompt))
        return [(0.0, audio.size / 16000, "Hello there," if len(calls) == 1 else "no you.")], "en"

    replica.diarizer, replica.transcribe = TwoTurns(), transcribe
    first, second, done = stream(client, speech(3))
    assert calls == [(24000, ""), (24000, "Hello there,")]  # one request per turn, prompted with the text before it
    assert (first["text"], first["start"], first["end"], first["speaker"], first["overlap"]) == (
        "Hello there,",
        0,
        1.5,
        1,
        False,
    )
    assert (second["text"], second["start"], second["end"], second["speaker"], second["overlap"]) == (
        "no you.",
        1.5,
        3,
        None,
        True,
    )
    assert first["paragraph"] and not second["paragraph"]
    assert done == {"type": "done"}


def test_speaker_parts_join_short_turns_and_repeats():
    a, b = {"speaker": 1, "overlap": False}, {"speaker": 2, "overlap": False}
    audio = np.zeros(64000, dtype=np.float32)
    # 0.25 s of b between two turns of a joins the turn before it; a's two turns then become one.
    parts = serve_meeting.speaker_parts(audio, [(0, 16000, a), (16000, 20000, b), (20000, 40000, a), (40000, 64000, b)])
    assert [(offset, part.size, labels) for offset, part, labels in parts] == [(0, 40000, a), (40000, 24000, b)]
    # A short first turn takes the labels of the longer turn it joins.
    parts = serve_meeting.speaker_parts(audio, [(0, 4000, a), (4000, 64000, b)])
    assert [(offset, part.size, labels) for offset, part, labels in parts] == [(0, 64000, b)]
    assert [(o, p.size, labels) for o, p, labels in serve_meeting.speaker_parts(audio, None)] == [(0, 64000, {})]


def test_stream_without_speakers_when_analysis_fails(client, replica):
    class Broken:
        def turns(self, audio, profiles):
            raise RuntimeError("onnx")

    replica.diarizer = Broken()
    first, done = stream(client, speech(1))
    assert first["text"] == "Hello world." and "speaker" not in first and done == {"type": "done"}


def test_only_final_segments_are_timed(client, replica, monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1.0)
    calls: list[bool] = []

    async def transcribe(audio, language, prompt="", timed=False, **_):
        calls.append(timed)
        return [(0.0, len(audio) / 16000, "Hi.")], "en"

    replica.transcribe = transcribe
    events = stream(client, np.concatenate([speech(6.0), silence(1.0)]))
    assert any(e["type"] == "partial" for e in events)
    assert calls.count(True) == 1 and calls[-1]  # previews untimed, the piece's segment timed


def test_stream_skips_previews_when_disabled(client, replica, monkeypatch):
    monkeypatch.setattr(serve_meeting, "PARTIAL_SECONDS", 1.0)
    events = stream(client, np.concatenate([speech(6.0), silence(1.0)]), "?previews=0")
    assert not any(e["type"] == "partial" for e in events)
    assert [e["type"] for e in events] == ["segment", "done"]


def test_stream_transcribes_file_sized_chunks_with_speakers(client, replica):
    one, two = {"speaker": 1, "overlap": False}, {"speaker": 2, "overlap": False}

    class TwoTurns:
        def turns(self, audio, profiles):
            half = len(audio) // 2
            return [(0, half, one), (half, len(audio), two)]

    replica.diarizer = TwoTurns()
    audio = speech(4.0)
    events: list[dict] = []
    with client.websocket_connect("/api/stream?previews=0") as ws:
        for i in range(0, len(audio), 32000):  # 2 s chunks, as file upload sends
            ws.send_bytes(pcm(audio[i : i + 32000]))
        ws.send_text(json.dumps({"type": "stop"}))
        while not events or events[-1]["type"] != "done":
            events.append(ws.receive_json())
    assert [e["type"] for e in events] == ["segment", "segment", "done"]
    assert [(e["speaker"], e["start"], e["end"]) for e in events[:2]] == [(1, 0.0, 2.0), (2, 2.0, 4.0)]


def page_languages(page):
    found = re.search(r"const LANGUAGE_CODES = (\{.*?\});", page)
    assert found
    return json.loads(found.group(1))


def test_page_uses_relative_urls(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert "new URL('api/stream', location.href)" in response.text
    assert "fetch(" not in response.text  # the page uses only its stream
    assert f'<span id="version">{serve_meeting.VERSION}</span>' in response.text


def test_page_language_menu_has_whisper_languages(client):
    codes = page_languages(client.get("/").text)
    assert codes == TO_LANGUAGE_CODE and codes["mandarin"] == "zh"
    presets = re.findall(r'<option value="([a-z]+)">', client.get("/").text)
    assert presets == ["english", "chinese", "spanish", "french", "korean", "japanese", "other"]
    assert all(p in codes for p in presets[:-1])  # each preset is a name STT accepts


def test_stop_flushes_whisper_request_before_done(client, replica):
    import io
    import wave
    from email.parser import BytesParser
    from email.policy import default

    import httpx

    def whisper(request):
        assert request.url == "http://localhost:9/v1/audio/transcriptions"
        assert request.headers["Authorization"] == "Bearer test"
        header = f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode()
        parts = BytesParser(policy=default).parsebytes(header + request.content)
        fields = {
            p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in parts.iter_parts()
        }
        assert fields["model"] == b"whisper" and fields["language"] == b"en"
        assert fields["response_format"] == b"verbose_json"
        audio = fields["file"]
        assert isinstance(audio, bytes)
        with wave.open(io.BytesIO(audio)) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (1, 16000, 16000)
        return httpx.Response(
            200, json={"language": "en", "segments": [{"start": 0.1, "end": 0.9, "text": " Last words."}]}
        )

    del replica.transcribe
    replica.whisper = httpx.AsyncClient(transport=httpx.MockTransport(whisper))
    final, done = stream(client, speech(1), "?language=en")
    assert (final["type"], final["start"], final["end"], final["text"]) == ("segment", 0.1, 0.9, "Last words.")
    assert done == {"type": "done"}
