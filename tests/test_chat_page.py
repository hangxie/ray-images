"""chat.html's script, as `GET /` serves it, run in node against fake browser APIs (tests/chat_page.js)."""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_serve_chat import backends, client, replica  # noqa: F401  # fixtures

import serve_tts

NODE = shutil.which("node")
RATE = 24000


def opus_events(index, text, pieces):
    """A sentence as the chat app relays Opus: TTS's streamed Ogg pages, one event per piece."""
    encoder = serve_tts.StreamEncoder("opus", RATE)
    noise = np.random.default_rng(index).normal(0, 0.1, pieces * 23040)
    pcm = (np.clip(noise, -1, 1) * 32767).astype("<i2")
    data = [encoder.feed(pcm[start : start + 23040].tobytes()) for start in range(0, pcm.size, 23040)]
    data[-1] += encoder.close()
    return [
        {"type": "audio", "index": index, "part": part, "text": text if part == 0 else None, "opus": b64(piece)}
        for part, piece in enumerate(data)
    ]


def b64(data):
    return base64.b64encode(data).decode()


# Opus frame length in microseconds by TOC configuration (RFC 6716 3.1): SILK, hybrid, CELT
FRAME_US = [10_000, 20_000, 40_000, 60_000] * 3 + [10_000, 20_000] * 2 + [2_500, 5_000, 10_000, 20_000] * 4


def audio_packets(events):
    """Opus audio packets as the page should find them (headers skipped): their count and total microseconds."""
    data = b"".join(base64.b64decode(event["opus"]) for event in events)
    packets, packet, at = [], b"", 0
    while at < len(data):
        segments = data[at + 26]
        body = at + 27 + segments
        for size in data[at + 27 : at + 27 + segments]:
            packet += data[body : body + size]
            body += size
            if size < 255:
                packets.append(packet)
                packet = b""
        at = body
    audio = [p for p in packets if p[:8] not in (b"OpusHead", b"OpusTags")]
    frames = [[1, 2, 2, p[1] & 0x3F][p[0] & 3] for p in audio]
    return len(audio), sum(n * FRAME_US[p[0] >> 3] for n, p in zip(frames, audio, strict=True))


def turn(audio):
    return [
        {"type": "text", "delta": "Hello there. How are you?"},
        *audio,
        {"type": "done", "reply": "", "timings": {}},
    ]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_script(client, tmp_path):  # noqa: F811
    page = client.get("/").text
    found = re.search(r"<script>(.*)</script>", page, re.S)
    assert found
    script = tmp_path / "chat.js"
    script.write_text(found.group(1))
    opus = opus_events(0, "Hello there.", 2) + opus_events(1, "How are you?", 3)
    packets, microseconds = audio_packets(opus)
    pcm = [{"type": "audio", "index": 0, "part": 0, "text": "Hi.", "pcm": b64(b"\0\0" * 2400), "sample_rate": RATE}]
    fixtures = tmp_path / "turns.json"
    fixtures.write_text(
        json.dumps({"opus": turn(opus), "pcm": turn(pcm), "packets": packets, "microseconds": microseconds})
    )
    harness = Path(__file__).with_name("chat_page.js")
    result = subprocess.run(
        [str(NODE), str(harness), str(script), str(fixtures)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
