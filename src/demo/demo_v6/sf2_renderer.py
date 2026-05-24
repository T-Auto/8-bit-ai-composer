"""
SF2 offline piano renderer using tinysoundfont.
Converts flat note-list JSON → numpy audio → WAV/MP3.

Supports:
  - Polyphonic chord events: {"chord": ["C3","E3","G3"], "b": 0.0, "d": 2.0, "v": 0.7}
  - MIDI velocity (0-127)
  - Sustain pedal simulation (notes held slightly past their nominal duration)
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf


SAMPLE_RATE = 44100
VELOCITY_MAX = 127

_NOTE_MAP = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}


def note_to_midi(note_str: str) -> int:
    """'C4' -> 60, 'D#3' -> 51."""
    note_str = note_str.strip()
    try:
        return int(note_str)
    except ValueError:
        pass
    base = note_str.rstrip("0123456789-")
    oct_str = note_str[len(base):]
    if base not in _NOTE_MAP:
        raise ValueError(f"Unknown note: {note_str}")
    try:
        octave = int(oct_str)
    except ValueError:
        raise ValueError(f"Unknown note: {note_str}")
    return _NOTE_MAP[base] + (octave + 1) * 12


class Sf2Renderer:
    """Offline piano renderer via tinysoundfont + SoundFont."""

    def __init__(self, sf2_path: str | None = None, preset: int = 0):
        """
        Args:
            sf2_path: Path to .sf2 file. Defaults to GeneralUser-GS.sf2 in assets/.
            preset: MIDI program number. 0=Acoustic Grand Piano.
        """
        from tinysoundfont import Synth

        if sf2_path is None:
            sf2_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))))),
                "assets", "soundfonts", "GeneralUser-GS.sf2",
            )
        self.sf2_path = sf2_path
        self.preset = preset
        self._synth = Synth()
        self._synth.samplerate = SAMPLE_RATE
        self._sfid = self._synth.sfload(sf2_path)
        self._synth.program_select(0, self._sfid, 0, preset)

    # ── public API ──────────────────────────────────────────

    def render(self, composition: dict, volume: float = 0.75,
               sustain: float = 0.15) -> np.ndarray:
        """Render a flat composition to a mono float32 numpy array.

        Args:
            composition: {"bpm": 120, "tracks": [{"instrument": "piano", "notes": [...]}]}
            volume: output gain 0.0-1.0
            sustain: extra sustain time in seconds (simulates pedal)
        """
        bpm = composition.get("bpm", 120)
        tracks = composition.get("tracks", [])

        if not tracks:
            return np.zeros(int(SAMPLE_RATE * 2), dtype=np.float32)

        beat_dur = 60.0 / bpm

        # ── Collect all note events ──
        events: list[tuple[int, str, float, float, float]] = []  # (sample, type, midi, dur_s, vel)
        # type: "on" or "off"

        for track in tracks:
            for note in track.get("notes", []):
                # Chord event
                if "chord" in note:
                    pitches = note["chord"]
                    b_beat = float(note.get("b", 0.0))
                    d_beat = float(note.get("d", 1.0))
                    vel = float(note.get("v", 0.7))
                    start_sample = int(b_beat * beat_dur * SAMPLE_RATE)
                    dur_samples = int(d_beat * beat_dur * SAMPLE_RATE)
                    midi_vel = max(1, min(127, int(vel * 127)))
                    for p in pitches:
                        midi = note_to_midi(str(p))
                        events.append((start_sample, "on", midi, 0, midi_vel))
                        off_sample = start_sample + dur_samples + int(sustain * SAMPLE_RATE)
                        events.append((off_sample, "off", midi, 0, 0))
                # Single note event
                elif "n" in note:
                    b_beat = float(note.get("b", 0.0))
                    d_beat = float(note.get("d", 0.25))
                    vel = float(note.get("v", 0.7))
                    try:
                        midi = note_to_midi(str(note["n"]))
                    except (ValueError, KeyError):
                        continue
                    start_sample = int(b_beat * beat_dur * SAMPLE_RATE)
                    dur_samples = int(d_beat * beat_dur * SAMPLE_RATE)
                    midi_vel = max(1, min(127, int(vel * 127)))
                    events.append((start_sample, "on", midi, 0, midi_vel))
                    off_sample = start_sample + dur_samples + int(sustain * SAMPLE_RATE)
                    events.append((off_sample, "off", midi, 0, 0))

        if not events:
            return np.zeros(int(SAMPLE_RATE * 2), dtype=np.float32)

        # Sort by sample time, "off" before "on" at same sample
        events.sort(key=lambda e: (e[0], 0 if e[1] == "off" else 1))

        total_samples = max(e[0] for e in events) + int(SAMPLE_RATE * 2)  # 2s tail

        # ── Reset synth state ──
        self._synth.sounds_off()
        self._synth.notes_off(0)  # all notes off on channel 0

        # ── Continuous-pass rendering ──
        # We process events sequentially. For each event, we first generate
        # audio up to the event's sample position (capturing it), then
        # insert the event. This way no audio is ever discarded.
        audio = np.zeros(total_samples, dtype=np.float32)
        audio_pos = 0  # samples already written to audio[]

        for ev_sample, ev_type, ev_midi, _, ev_vel in events:
            if ev_sample > audio_pos:
                # Generate audio from current position to event position
                n = ev_sample - audio_pos
                chunk = self._generate_mono(n)
                n_copy = min(len(chunk), n)
                audio[audio_pos:audio_pos + n_copy] = chunk[:n_copy] * volume
                audio_pos += n_copy

            # Insert the event
            if ev_type == "on":
                self._synth.noteon(0, ev_midi, ev_vel)
            else:
                self._synth.noteoff(0, ev_midi)

        # Generate tail after the last event (reverb tail, release)
        tail = total_samples - audio_pos
        if tail > 0:
            chunk = self._generate_mono(tail)
            n_copy = min(len(chunk), tail)
            audio[audio_pos:audio_pos + n_copy] = chunk[:n_copy] * volume

        # Normalize
        peak = float(np.max(np.abs(audio)))
        if peak > 0.99:
            audio = audio / peak * 0.95

        return audio.astype(np.float32)

    def save_wav(self, audio: np.ndarray, path: str) -> str:
        sf.write(path, audio, SAMPLE_RATE)
        return path

    def save_mp3(self, audio: np.ndarray, path: str, bitrate: str = "192k") -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            self.save_wav(audio, wav_path)
            subprocess.run(
                ["ffmpeg", "-y", "-i", wav_path, "-b:a", bitrate, path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
        finally:
            os.unlink(wav_path)
        return path

    # ── internal ────────────────────────────────────────────

    def _generate_mono(self, n_samples: int) -> np.ndarray:
        """Generate N samples from the synth, return as mono float32."""
        if n_samples <= 0:
            return np.array([], dtype=np.float32)
        buf = self._synth.generate(n_samples)
        if buf is None or len(buf) == 0:
            return np.zeros(n_samples, dtype=np.float32)
        # stereo float32 interleaved → mono
        arr = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
        return arr.mean(axis=1)

    def reload(self, preset: int) -> None:
        """Switch MIDI program (instrument)."""
        self.preset = preset
        self._synth.program_select(0, self._sfid, 0, preset)
