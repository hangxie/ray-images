"""Web consoles for vLLM's TTS and STT endpoints, served at `GET /` when the engine exposes them."""

import html
import json
from collections.abc import Iterable
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import Response

from speech_languages import LANGUAGES

ROOT = Path(__file__).resolve().parent
VERSION_FILE = ROOT.parent / "VERSION"  # written by the image build, shared by all the apps
VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "dev"
TTS_LANGUAGES = (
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
)


def console_page(name: str, languages: object) -> bytes:
    """A console page with its version, shared script and language suggestions filled in."""
    page = (ROOT / name).read_text().replace("{{VERSION}}", html.escape(VERSION))
    page = page.replace("{{CONSOLE}}", (ROOT / "console.js").read_text())
    return page.replace("{{LANGUAGES}}", json.dumps(languages).replace("</", "<\\/")).encode()


def attach(app: FastAPI, supported_tasks: Iterable[str]) -> None:
    """Register `GET /` with the TTS or STT console when `supported_tasks` includes speech or transcription."""
    tasks = set(supported_tasks)
    if "speech" in tasks:
        page = console_page("tts.html", ["auto", *sorted(TTS_LANGUAGES)])
    elif "transcription" in tasks:
        page = console_page("stt.html", LANGUAGES)
    else:
        return

    @app.get("/", include_in_schema=False)
    def speech_console() -> Response:
        return Response(page, 200, headers={"Cache-Control": "no-store"}, media_type="text/html; charset=utf-8")
