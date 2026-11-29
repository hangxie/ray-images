"""Pyannote 3.0 speaker segmentation and WeSpeaker speaker matching on finished 16 kHz meeting pieces, on CPU."""

from itertools import pairwise

import numpy as np
from scipy.ndimage import median_filter

RATE = 16_000
FRAME = 270  # Pyannote's frame stride in samples; each frame covers 991 samples
FRAME_CENTER = 495
# Pyannote's seven classes are silence, three individual speakers, and the three possible pairs.
ACTIVE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
MIN_SECONDS = 0.5  # less solo speech than this gives no usable embedding
EMBED_THREADS = 4  # 8 s of speech: 2.2 s on one thread, 0.65 s on four (Apple M-series core)
MARGIN = 0.15  # below the threshold, short speech may still join its closest speaker


def intervals(active, samples):
    """Split at speaker changes. Place a cut in the middle of any intervening silence."""
    active = median_filter(active.astype(np.uint8), size=(11, 1), mode="nearest")
    voiced = np.flatnonzero(active.any(axis=1))
    if not len(voiced):
        return [(0, samples, ())]
    groups = np.split(voiced, np.flatnonzero(np.any(np.diff(active[voiced], axis=0), axis=1)) + 1)
    cuts = [0, *(FRAME_CENTER + int(a[-1] + b[0]) * FRAME // 2 for a, b in pairwise(groups)), samples]
    return [(cuts[i], cuts[i + 1], tuple(np.flatnonzero(active[g[0]]))) for i, g in enumerate(groups)]


def match(vector, seconds, profiles, excluded, threshold, new_seconds):
    """This recording's speaker for a normalized embedding of `seconds` of solo speech, or None.

    Profiles are length-weighted sums of embeddings. Only `new_seconds` or more start a new speaker; shorter speech
    joins the closest one within MARGIN below `threshold` without changing it, so noisy scraps don't add speakers."""
    scores = [float(vector @ p / np.linalg.norm(p)) if i not in excluded else -1.0 for i, p in enumerate(profiles)]
    best = int(np.argmax(scores)) if scores else None
    if best is not None and scores[best] >= threshold:
        profiles[best] += vector * seconds
        return best
    if seconds >= new_seconds:
        profiles.append(vector * seconds)
        return len(profiles) - 1
    if best is not None and scores[best] >= threshold - MARGIN:
        return best
    return None


class Diarizer:
    def __init__(self, segmentation, verification, threshold=0.35, new_seconds=2.0):
        import onnxruntime as ort  # type: ignore[import-untyped]

        def session(path, threads):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        self.segment = session(segmentation, 1)  # about 0.2 s per 10 s piece
        self.voice = session(verification, EMBED_THREADS)
        self.threshold, self.new_seconds = threshold, new_seconds

    def embed(self, speech):
        """WeSpeaker embedding: Kaldi fbank of 16-bit-scaled samples, mean-normalized over time."""
        import torch
        import torchaudio.compliance.kaldi as kaldi  # type: ignore[import-untyped]

        wave = torch.from_numpy(np.ascontiguousarray(speech, dtype=np.float32) * 32768)[None]
        feats = kaldi.fbank(wave, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=RATE)
        feats = (feats - feats.mean(0)).numpy()[None]
        vector = self.voice.run(None, {self.voice.get_inputs()[0].name: feats})[0][0]
        return vector / np.linalg.norm(vector)

    def turns(self, audio, profiles):
        """(start, end, labels) turns of a piece; `profiles` carries this recording's speakers between pieces."""
        scores = self.segment.run(["y"], {"x": audio[None, None, :]})[0]
        spans = intervals(ACTIVE[scores[0].argmax(axis=1)], len(audio))
        # Slot numbers only mean something within this piece. Embed all of each slot's solo speech, longest first.
        solo: dict[tuple, list] = {}
        for start, end, slots in spans:
            if len(slots) == 1:
                solo.setdefault(slots, []).append(audio[start:end])
        ids: dict[tuple, int] = {}
        for slots, chunks in sorted(solo.items(), key=lambda item: -sum(map(len, item[1]))):
            speech = np.concatenate(chunks)
            if len(speech) < MIN_SECONDS * RATE:
                continue
            found = match(
                self.embed(speech), len(speech) / RATE, profiles, ids.values(), self.threshold, self.new_seconds
            )
            if found is not None:
                ids[slots] = found
        turns: list[tuple[int, int, dict]] = []
        for start, end, slots in spans:
            labels = {"speaker": ids[slots] + 1 if slots in ids else None, "overlap": len(slots) > 1}
            if turns and turns[-1][2] == labels:
                start = turns.pop()[0]
            turns.append((start, end, labels))
        return turns
