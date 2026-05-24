#!/usr/bin/env python
"""
8-Bit AI Composer V6 — Piano Edition

Interactive CLI:
  1. Describe the piano music you want
  2. DeepSeek LLM generates a structured composition with chord system
  3. Rendered to MP3 via SoundFont (sampled grand piano)
  4. Refine with feedback, reset to start fresh

Requires: .env with CHAT_API_KEY (DeepSeek API key)
"""

import os
import sys
import time

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _PROJ_ROOT)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from colorama import Fore, Style, init as colorama_init

from src.demo.macro_expander import expand_macro_json, is_macro_format
from src.demo.demo_v6.llm_client import V6Composer, DEEPSEEK_FLASH_MODEL, DEEPSEEK_MODEL
from src.demo.demo_v6.sf2_renderer import Sf2Renderer

colorama_init(autoreset=True)

C = {
    "dim": Style.DIM, "bold": Style.BRIGHT,
    "r": Fore.RED, "g": Fore.GREEN, "b": Fore.BLUE,
    "c": Fore.CYAN, "y": Fore.YELLOW, "m": Fore.MAGENTA,
    "w": Fore.WHITE, "reset": Style.RESET_ALL,
}

LOG_PREFIX = f"{C['dim']}[{C['c']}8-bit v6 Piano{C['dim']}]{C['reset']}"


def log(level: str, msg: str) -> None:
    tag = {
        "info": f"{C['c']}INFO{C['reset']}",
        "ok":   f"{C['g']}OK{C['reset']}",
        "err":  f"{C['r']}ERR{C['reset']}",
        "llm":  f"{C['y']}LLM{C['reset']}",
        "warn": f"{C['y']}WARN{C['reset']}",
        "music":f"{C['m']}MUSIC{C['reset']}",
    }.get(level, level.upper())
    print(f"{LOG_PREFIX} [{tag}] {msg}")


def print_banner() -> None:
    print()
    print(f"{C['g']}{C['bold']}  ╔══════════════════════════════════════╗")
    print(f"  ║     {C['c']}8-BIT AI COMPOSER V6 — Piano{C['g']}          ║")
    print(f"  ║     {C['dim']}Melody-First + Chord System + SF2{C['g']}       ║")
    print(f"  ╚══════════════════════════════════════╝{C['reset']}")
    print(f"  {C['dim']}Commands: exit | reset | flash | [your music idea]{C['reset']}")
    print()


def print_composition_summary(comp: dict) -> None:
    bpm = comp.get("bpm", "?")
    tracks = comp.get("tracks", [])
    total_notes = sum(len(t.get("notes", [])) for t in tracks)
    total_beats = 0.0
    for t in tracks:
        for n in t.get("notes", []):
            end = n.get("b", 0) + n.get("d", 0)
            if end > total_beats:
                total_beats = end
    duration = total_beats / bpm * 60 if bpm else 0

    print(f"\n  {C['bold']}Composition Summary{C['reset']}")
    print(f"  {C['dim']}├─ BPM:{C['reset']}      {bpm}")
    print(f"  {C['dim']}├─ Tracks:{C['reset']}   {len(tracks)}")
    print(f"  {C['dim']}├─ Notes:{C['reset']}    {total_notes}")
    print(f"  {C['dim']}├─ Length:{C['reset']}   {total_beats:.1f} beats (~{duration:.1f}s)")
    for i, t in enumerate(tracks):
        inst = t.get("instrument", "?")
        n_count = len(t.get("notes", []))
        pitches = {n["n"] for n in t.get("notes", []) if "n" in n}
        note_range = ""
        if pitches:
            sorted_p = sorted(pitches, key=lambda x: (x[-1], x[:-1]))
            note_range = f" {C['dim']}[{sorted_p[0]}..{sorted_p[-1]}]{C['reset']}"
        print(f"  {C['dim']}├─ Track {i+1}:{C['reset']}  {inst} ({n_count} notes){note_range}")


def save_output(base_name: str, output_dir: str) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "._- " else "_" for c in base_name)
    safe_name = safe_name.strip()[:50] or "composition"
    ts = time.strftime("%H%M%S")
    return (os.path.join(output_dir, f"{safe_name}_{ts}.wav"),
            os.path.join(output_dir, f"{safe_name}_{ts}.mp3"))


def main() -> int:
    print_banner()

    from dotenv import load_dotenv
    load_dotenv(os.path.join(_BASE_DIR, '.env'))
    if not os.getenv("CHAT_API_KEY"):
        log("err", "CHAT_API_KEY not found in .env. Please set your DeepSeek API key.")
        return 1

    log("info", "Initializing V6 piano composer...")
    composer = V6Composer()
    current_model = composer.model

    log("info", "Loading SoundFont piano...")
    renderer = Sf2Renderer()
    log("info", f"SoundFont: {os.path.basename(renderer.sf2_path)}")

    output_dir = os.path.join(_BASE_DIR, "output")

    log("ok", f"Ready! [{current_model}] Describe your piano piece.")
    log("info", f"Output: {output_dir}/")
    print()

    session_count = 0

    while True:
        try:
            user_input = input(f"  {C['g']}>>{C['reset']} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        lower = user_input.lower()

        if lower == "exit":
            log("info", "Goodbye!")
            break

        if lower == "reset":
            composer.reset()
            session_count = 0
            log("ok", "Conversation reset. Starting fresh.")
            continue

        if lower == "flash":
            composer = V6Composer(model=DEEPSEEK_FLASH_MODEL)
            current_model = composer.model
            session_count = 0
            log("ok", f"Switched to [{current_model}]. Conversation reset.")
            continue

        if lower == "pro":
            composer = V6Composer(model=DEEPSEEK_MODEL)
            current_model = composer.model
            session_count = 0
            log("ok", f"Switched to [{current_model}]. Conversation reset.")
            continue

        # ── Send to LLM ──
        session_count += 1
        print()

        if session_count == 1:
            log("llm", f"[{current_model}] Composing piano piece...")
        else:
            log("llm", f"[{current_model}] Refining...")

        reasoning_shown = False
        content_shown = False
        reasoning_chars = 0

        def on_token(reasoning: str, content: str) -> None:
            nonlocal reasoning_shown, content_shown, reasoning_chars
            if reasoning:
                if not reasoning_shown:
                    print(f"  {C['dim']}[{C['y']}think{C['dim']}]{C['reset']}")
                    reasoning_shown = True
                reasoning_chars += len(reasoning)
                if reasoning_chars > 3000 and reasoning_chars - len(reasoning) <= 3000:
                    sys.stdout.write(f"\n  {C['y']}[!] Thinking... patience.{C['reset']}\n  ")
                sys.stdout.write(f"{C['dim']}{reasoning}{C['reset']}")
                sys.stdout.flush()
            if content:
                if not content_shown:
                    if reasoning_shown:
                        print(f"\n  {C['dim']}[{C['c']}compose{C['dim']}]{C['reset']}")
                    else:
                        print(f"  {C['dim']}[{C['c']}compose{C['dim']}]{C['reset']}")
                    content_shown = True
                sys.stdout.write(content)
                sys.stdout.flush()

        if session_count == 1:
            result = composer.compose(user_input, on_token=on_token)
        else:
            result = composer.refine(user_input, on_token=on_token)

        if content_shown:
            print()
        print()

        # ── Save thinking log ──
        log_dir = os.path.join(_BASE_DIR, "output", "logs")
        os.makedirs(log_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = "compose" if session_count == 1 else f"refine{session_count}"

        if composer.last_reasoning:
            reason_path = os.path.join(log_dir, f"{ts}_{tag}_thinking.txt")
            with open(reason_path, "w", encoding="utf-8") as f:
                f.write(f"Model: {current_model}\nPrompt: {user_input}\n\n")
                f.write(composer.last_reasoning)
            log("info", f"Thinking log → {reason_path}")

        if composer.last_raw:
            raw_path = os.path.join(log_dir, f"{ts}_{tag}_output.txt")
            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(composer.last_raw)

        if result is None:
            log("err", "LLM did not return valid JSON.")
            if not reasoning_shown and not content_shown:
                raw_preview = composer.last_raw[:400] if composer.last_raw else "(empty)"
                print(f"  {C['dim']}{raw_preview}{C['reset']}")
            log("warn", "Try rephrasing your request or type 'reset' to start over.")
            continue

        # ── Expand macro format ──
        if is_macro_format(result):
            n_patterns = len(result.get("patterns", {}))
            log("info", f"Expanding macro JSON ({n_patterns} patterns → flat notes)...")
            try:
                result = expand_macro_json(result)
            except Exception as e:
                log("err", f"Macro expansion failed: {e}")
                continue
        elif "tracks" not in result:
            # Try tracker IR (sections) format
            from src.demo.tracker_ir_expander import expand_tracker_ir, is_tracker_ir
            if is_tracker_ir(result):
                log("info", "Detected Tracker IR format, expanding...")
                try:
                    result = expand_tracker_ir(result)
                except Exception as e:
                    log("err", f"Tracker IR expansion failed: {e}")
                    continue

        # ── Summary ──
        print_composition_summary(result)

        # ── Render ──
        print()
        log("music", "Rendering with SoundFont piano...")
        t0 = time.time()
        try:
            audio = renderer.render(result, volume=0.75, sustain=0.2)
        except Exception as e:
            log("err", f"Render failed: {e}")
            import traceback
            traceback.print_exc()
            continue

        render_time = time.time() - t0
        duration = len(audio) / 44100

        # ── Save ──
        base_name = result.get("title", f"piano_session{session_count}")
        wav_path, mp3_path = save_output(base_name, output_dir)

        log("music", "Saving WAV...")
        renderer.save_wav(audio, wav_path)
        wav_size = os.path.getsize(wav_path)

        log("music", "Converting to MP3...")
        renderer.save_mp3(audio, mp3_path)
        mp3_size = os.path.getsize(mp3_path)

        print()
        log("ok", f"Done! ({render_time:.1f}s render)")
        print(f"  {C['g']}WAV:{C['reset']} {wav_path} ({wav_size/1024:.0f} KB)")
        print(f"  {C['g']}MP3:{C['reset']} {mp3_path} ({mp3_size/1024:.0f} KB)")
        print(f"  {C['dim']}Duration: {duration:.1f}s{C['reset']}")
        print()

        log("info", "Want changes? Describe what to modify, or type 'reset'/'exit'.")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
