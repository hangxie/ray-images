"""CPU audio and Serve route fixtures."""

import io

import numpy as np
import soundfile as sf


def tone(seconds=1.0, rate=24000, freq=220.0, amplitude=0.1):
    t = np.arange(round(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def wav_bytes(samples, rate, subtype="PCM_16"):
    out = io.BytesIO()
    sf.write(out, samples, rate, format="WAV", subtype=subtype)
    return out.getvalue()


def serve_client(module, instance):
    """A TestClient for a Serve app's FastAPI ingress, with `instance` as the replica its routes are bound to."""
    from fastapi.testclient import TestClient

    servable = next(
        r.dependant.dependencies[0].call
        for r in module.api.routes
        if getattr(r, "dependant", None) and r.dependant.dependencies
    )
    module.api.dependency_overrides[servable] = lambda: instance
    return TestClient(module.api)
