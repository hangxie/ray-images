"""TTS page settings and streamed responses exercised against fake browser APIs."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_chat_page import opus_events
from test_serve_tts_api import client, replica, voices_dir  # noqa: F401


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_script(client, tmp_path):  # noqa: F811
    page = client.get("/").text
    assert "<details><summary>Advanced settings</summary>" in page
    found = re.search(r"<script>(.*)</script>", page, re.S)
    assert found
    script = tmp_path / "tts.js"
    script.write_text(found.group(1))
    opus = tmp_path / "opus.json"
    opus.write_text(json.dumps(opus_events(0, "Hello", 2)))
    result = subprocess.run(
        [str(shutil.which("node")), str(Path(__file__).with_name("tts_page.js")), str(script), str(opus)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
