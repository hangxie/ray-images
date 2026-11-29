import numpy as np

from diarization import intervals, match


def test_turns_cover_audio_through_overlap_and_silence():
    active = np.repeat([[1, 0], [1, 1], [0, 0], [0, 1]], 20, axis=0)
    assert intervals(active, 25800) == [(0, 5760, (0,)), (5760, 13860, (0, 1)), (13860, 25800, (1,))]
    assert intervals(active * 0, 25800) == [(0, 25800, ())]


def test_returning_speaker_and_distinct_local_slots():
    profiles: list[np.ndarray] = []
    a, b = np.eye(2)
    assert match(a, 3, profiles, [], 0.35, 2) == 0
    assert match(b, 3, profiles, [], 0.35, 2) == 1
    assert match(a, 3, profiles, [1], 0.35, 2) == 0
    assert match(a, 3, profiles, [0], 0.35, 2) == 2


def test_short_speech_never_starts_a_speaker():
    profiles: list[np.ndarray] = []
    a, b = np.eye(2)
    assert match(a, 1, profiles, [], 0.35, 2) is None and not profiles
    assert match(a, 2, profiles, [], 0.35, 2) == 0
    near = np.array([0.3, 0.954])  # cosine 0.3 with a: below the threshold, within the margin
    assert match(near, 1, profiles, [], 0.35, 2) == 0
    assert np.allclose(profiles[0], 2 * a)  # short speech doesn't move the profile
    assert match(b, 1, profiles, [], 0.35, 2) is None
    assert match(b, 2, profiles, [], 0.35, 2) == 1
