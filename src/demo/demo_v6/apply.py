#!/usr/bin/env python
"""
Apply: render a saved LLM output JSON to WAV + MP3.

Usage:
    python apply.py <path_to_json.txt> [--sustain 0.2] [--volume 0.75]
    python apply.py input/太空电梯.txt
    python apply.py input/太空电梯.txt --sustain 0.3 --volume 0.8

The JSON file can contain the raw LLM output (macro format or flat format).
Output files are saved next to the input file as xxx.wav and xxx.mp3.
"""

import json
import os
import re
import sys
import time

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _PROJ_ROOT)

from src.demo.macro_expander import expand_macro_json, is_macro_format
from src.demo.tracker_ir_expander import expand_tracker_ir, is_tracker_ir
from src.demo.demo_v6.sf2_renderer import Sf2Renderer


def load_json(path: str) -> dict:
    """Load JSON from file, handling markdown-wrapped or raw JSON."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try code block extraction
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try find outermost { ... }
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("No valid JSON found in file.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Render piano JSON to WAV/MP3")
    parser.add_argument("json_path", help="Path to the JSON/txt file from LLM")
    parser.add_argument("--sustain", type=float, default=0.2,
                        help="Sustain pedal time in seconds (default: 0.2)")
    parser.add_argument("--volume", type=float, default=0.75,
                        help="Output volume 0.0-1.0 (default: 0.75)")
    parser.add_argument("--sf2", type=str, default=None,
                        help="Path to .sf2 SoundFont file (default: GeneralUser-GS)")
    parser.add_argument("--preset", type=int, default=0,
                        help="MIDI program number (0=piano, default: 0)")
    args = parser.parse_args()

    if not os.path.exists(args.json_path):
        print(f"[ERROR] File not found: {args.json_path}")
        sys.exit(1)

    # ── Load ──
    print(f"[load] {args.json_path}")
    data = load_json(args.json_path)

    # ── Expand ──
    if is_tracker_ir(data):
        n_sec = len(data.get("sections", []))
        n_pat = len(data.get("patterns", {}))
        print(f"[expand] Tracker IR: {n_sec} sections, {n_pat} patterns → flat")
        data = expand_tracker_ir(data)
    elif is_macro_format(data):
        n_pat = len(data.get("patterns", {}))
        print(f"[expand] Macro format: {n_pat} patterns → flat")
        data = expand_macro_json(data)
    elif "tracks" in data:
        print("[info] Already flat format, no expansion needed")
    else:
        print("[ERROR] Unrecognized JSON format. Needs 'patterns'+'arrangement', 'sections', or 'tracks'.")
        sys.exit(1)

    bpm = data.get("bpm", "?")
    tracks = data.get("tracks", [])
    total_notes = sum(len(t.get("notes", [])) for t in tracks)
    print(f"[info] {bpm} BPM, {len(tracks)} tracks, {total_notes} notes")

    # ── Render ──
    print(f"[render] SoundFont piano (sustain={args.sustain}s, volume={args.volume})...")
    t0 = time.time()

    renderer = Sf2Renderer(sf2_path=args.sf2, preset=args.preset)
    audio = renderer.render(data, volume=args.volume, sustain=args.sustain)

    render_time = time.time() - t0
    duration = len(audio) / 44100
    print(f"[render] Done in {render_time:.1f}s. Duration: {duration:.1f}s")

    # ── Output paths ──
    input_dir = os.path.dirname(os.path.abspath(args.json_path))
    base_name = os.path.splitext(os.path.basename(args.json_path))[0]
    wav_path = os.path.join(input_dir, f"{base_name}.wav")
    mp3_path = os.path.join(input_dir, f"{base_name}.mp3")

    # ── Save ──
    print(f"[save] WAV → {wav_path}")
    renderer.save_wav(audio, wav_path)
    wav_size = os.path.getsize(wav_path)

    print(f"[save] MP3 → {mp3_path}")
    renderer.save_mp3(audio, mp3_path)
    mp3_size = os.path.getsize(mp3_path)

    print(f"\nDone! WAV: {wav_size/1024:.0f} KB | MP3: {mp3_size/1024:.0f} KB | {duration:.1f}s")
    print(f"  {wav_path}")
    print(f"  {mp3_path}")


if __name__ == "__main__":
    main()
