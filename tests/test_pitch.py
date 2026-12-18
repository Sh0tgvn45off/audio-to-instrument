import mido
import numpy as np
import pytest

from audio_to_instrument.midi import export_midi
from audio_to_instrument.notes import (
    Note,
    assign_velocities,
    detect_onsets,
    hz_to_midi,
    track_to_notes,
)
from audio_to_instrument.pitch import PitchTrack


def test_a4_is_midi_69():
    assert hz_to_midi(440.0) == pytest.approx(69.0)


def test_a3_is_midi_57():
    assert hz_to_midi(220.0) == pytest.approx(57.0)


def test_zero_frequency_is_unvoiced():
    assert hz_to_midi(0.0) == 0.0


def _track(midis: list[float], step: float = 0.05) -> PitchTrack:
    frequencies = np.array(
        [440.0 * (2.0 ** ((m - 69.0) / 12.0)) for m in midis],
        dtype=np.float32,
    )
    times = np.arange(len(midis), dtype=np.float32) * step
    voiced = np.ones(len(midis), dtype=bool)
    confidence = np.ones(len(midis), dtype=np.float32)
    return PitchTrack(times, frequencies, voiced, confidence)


def test_pitch_jitter_does_not_create_extra_notes():
    track = _track([69.0, 69.2, 68.8, 69.1, 69.0, 69.2])
    notes = track_to_notes(track, min_duration=0.05)
    assert len(notes) == 1
    assert notes[0].midi_note == 69


def test_note_change_requires_persistence():
    track = _track([69.0, 69.0, 71.0, 69.0, 69.0, 69.0, 71.0, 71.0, 71.0])
    notes = track_to_notes(track, min_duration=0.05, change_frames=3)
    assert [n.midi_note for n in notes] == [69, 71]


def test_velocity_is_relative_to_note_amplitude():
    samples = np.concatenate(
        [
            np.ones(1000, dtype=np.float32) * 0.2,
            np.ones(1000, dtype=np.float32) * 0.8,
        ]
    )
    notes = [
        Note(60, 0.0, 0.05),
        Note(62, 0.05, 0.10),
    ]
    result = assign_velocities(notes, samples, 20000)
    assert result[1].velocity > result[0].velocity


def test_midi_export_keeps_velocity_and_ends_notes_before_repeats(tmp_path):
    path = tmp_path / "repeat.mid"
    export_midi([Note(67, 0.0, 0.5, 60), Note(67, 0.5, 1.0, 110)], str(path))
    messages = [m for m in mido.MidiFile(path).tracks[0] if m.type in ("note_on", "note_off")]
    assert [(m.type, m.velocity) for m in messages] == [
        ("note_on", 60),
        ("note_off", 0),
        ("note_on", 110),
        ("note_off", 0),
    ]


def test_onset_separates_repeated_notes_at_the_same_pitch():
    track = _track([67.0] * 50, step=0.01)
    assert len(track_to_notes(track)) == 1

    notes = track_to_notes(track, onset_times=np.array([0.25], dtype=np.float32))
    assert [n.midi_note for n in notes] == [67, 67]
    assert notes[0].end <= notes[1].start


def _tone(seconds: float, sample_rate: int = 22050) -> np.ndarray:
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    phase = 2 * np.pi * 220.0 * time + 2.0 * np.sin(2 * np.pi * 5.5 * time)
    envelope = np.minimum(1, time / 0.02) * np.minimum(1, (seconds - time) / 0.05)
    return sum(np.sin(k * phase) / k for k in range(1, 6)) * envelope


def test_held_note_with_vibrato_has_no_inner_onsets():
    onsets = detect_onsets(_tone(2.0), 22050)
    assert not np.any((onsets > 0.1) & (onsets < 1.9))


def test_repeated_tone_has_an_onset_at_the_second_attack():
    onsets = detect_onsets(np.concatenate([_tone(0.5), _tone(0.5)]), 22050)
    assert np.any(np.abs(onsets - 0.5) < 0.05)
