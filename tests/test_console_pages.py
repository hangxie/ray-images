"""The TTS and STT consoles' scripts, as served, run by node against fake browser APIs and the engines' schema."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_serve_chat import backends, client, replica  # noqa: F401  # fixtures

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_console_scripts(client, tmp_path):  # noqa: F811
    scripts = []
    for page in ("tts", "stt"):
        found = re.search(r"<script>(.*)</script>", client.get(f"/{page}/").text, re.S)
        assert found
        script = tmp_path / f"{page}.js"
        script.write_text(found.group(1))
        scripts.append(str(script))
    spec = Path(__file__).with_name("data") / "speech_openapi.json"
    harness = Path(__file__).with_name("console_page.js")
    result = subprocess.run([str(NODE), str(harness), *scripts, str(spec)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
