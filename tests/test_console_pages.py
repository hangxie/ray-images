"""The TTS and STT consoles: FastAPI route attachment and browser scripts run in node against the engines' schema."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import speech_ui

NODE = shutil.which("node")


def app_for(*tasks: str) -> FastAPI:
    app = FastAPI()
    speech_ui.attach(app, tasks)
    return app


@pytest.mark.parametrize(
    ("task", "title"),
    [("speech", "Text to speech"), ("transcription", "Speech to text")],
)
def test_console_page_attached_for_speech_tasks(task, title):
    app = app_for(task)
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert f'<h1>{title} <span id="version">{speech_ui.VERSION}</span></h1>' in response.text
    assert "<nav>" not in response.text
    assert "/" not in app.openapi()["paths"]


@pytest.mark.parametrize("tasks", [("generate",), ("embed",), ()])
def test_no_console_attached_for_other_tasks(tasks):
    app = app_for(*tasks)
    assert TestClient(app).get("/").status_code == 404


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_console_scripts(tmp_path):
    scripts = []
    for task, name in (("speech", "tts"), ("transcription", "stt")):
        found = re.search(r"<script>(.*)</script>", TestClient(app_for(task)).get("/").text, re.S)
        assert found
        script = tmp_path / f"{name}.js"
        script.write_text(found.group(1))
        scripts.append(str(script))
    spec = Path(__file__).with_name("data") / "speech_openapi.json"
    harness = Path(__file__).with_name("console_page.js")
    result = subprocess.run([str(NODE), str(harness), *scripts, str(spec)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
