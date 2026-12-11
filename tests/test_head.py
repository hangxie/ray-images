"""What the head needs: apps import without model packages, settings go through bind(), and the app pickles."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from ray import cloudpickle

import serve_chat
import serve_meeting

SERVE = Path(__file__).resolve().parent.parent / "serve"
APPS = [SERVE / name for name in ("common", "chat", "meeting")]
REPLICA_ONLY = [
    "torch",
    "torchaudio",
    "transformers",
    "qwen_tts",
    "soundfile",
    "accelerate",
    "librosa",
    "gradio",
    "silero_vad",
]
# The head's environment as far as the apps can tell: a finder that refuses the replica-only packages. (Entries of None
# in sys.modules would not do: scipy looks torch up there and expects a module.)
HEAD = """
import sys


class Head:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {blocked!r}:
            raise ImportError(f"{{name}} is not installed on the head")


sys.meta_path.insert(0, Head())
import serve_chat, serve_meeting

print(serve_chat.app, serve_meeting.app)
"""


def test_apps_import_without_replica_packages():
    """Module-level imports leave the model packages to the replica (AGENTS.md, Serve app imports)."""
    code = HEAD.format(blocked=REPLICA_ONLY)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, APPS))}  # as the image sets it
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", [serve_chat, serve_meeting])
def test_app_pickles(module):
    """Serve pickles the ingress app and replica class by value with their globals: nothing unpicklable there."""
    restored = cloudpickle.loads(cloudpickle.dumps(module.api))
    assert {r.path for r in restored.routes} == {r.path for r in module.api.routes}
    cloudpickle.loads(cloudpickle.dumps(module.app._bound_deployment.func_or_class))


def test_chat_deployment_options():
    """Chat holds no model: no GPU."""
    deployment = cast(Any, serve_chat.Chat)
    assert not deployment.ray_actor_options.get("num_gpus")
    assert "runtime_env" not in deployment.ray_actor_options
    assert deployment.max_ongoing_requests == 16  # each open turn is one ongoing request


def test_meeting_deployment_options():
    """Meeting notes holds no model either: a page change must not need a GPU replica."""
    deployment = cast(Any, serve_meeting.Meeting)
    assert not deployment.ray_actor_options.get("num_gpus")
    assert "runtime_env" not in deployment.ray_actor_options
    assert deployment.max_ongoing_requests == 16  # each open meeting is one ongoing request


def test_apps_bind_head_settings():
    """Settings reach replicas only as bind() arguments."""
    assert serve_chat.app._bound_deployment.init_args == (serve_chat.settings(),)
    assert serve_meeting.app._bound_deployment.init_args == (serve_meeting.settings(),)


def test_apps_share_version_file():
    """The build writes one VERSION file beside the app directories, and every app reads it."""
    assert {m.VERSION_FILE for m in (serve_chat, serve_meeting)} == {SERVE / "VERSION"}
