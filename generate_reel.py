#!/usr/bin/env python3
"""
Missing Chapters Reel Generator
================================
Accepts a reel config JSON (following the schema), validates everything
rigorously, fires clips at the Grok Imagine Video API, downloads results,
and stitches into a single 50-60s vertical reel.

Usage:
    python3 generate_reel.py <reel-config.json> [--dry-run] [--skip-generation] [--output-dir DIR]

Flags:
    --dry-run           Validate only, don't fire any API calls
    --skip-generation   Skip API generation, just stitch existing clips
    --output-dir DIR    Override output directory from config
    --verbose           Print all reasoning fields during validation
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

# ============================================================================
# CONSTANTS
# ============================================================================

PROMPT_CHAR_HARD_LIMIT = 3900  # API limit is 4096, but narration injection adds ~200-400 chars
PROMPT_CHAR_TARGET_MIN = 1500
PROMPT_CHAR_TARGET_MAX = 3500   # Leave headroom for narration injection
COMBINED_PROMPT_HARD_LIMIT = 3900  # prompt_text + narration block combined, must stay under this
TOTAL_DURATION_MIN_S = 50
TOTAL_DURATION_MAX_S = 60
CLIP_DURATION_MIN_S = 5
CLIP_DURATION_MAX_S = 15
CLIP_COUNT_MIN = 4
CLIP_COUNT_MAX = 12
WORD_RATE_MIN = 1.5   # words per second (minimum — allows pauses)
WORD_RATE_MAX = 3.5    # words per second (maximum — too fast = unintelligible)
API_BASE = "https://api.x.ai/v1/videos"
API_FIRE_URL = f"{API_BASE}/generations"
API_POLL_URL = f"{API_BASE}"  # + /{request_id}
POLL_INTERVAL_S = 15
POLL_TIMEOUT_S = 600
VALID_ASPECT_RATIOS = ["9:16", "16:9", "1:1"]
VALID_RESOLUTIONS = ["480p", "720p", "1080p"]
VALID_ACTS = ["setup", "flip", "your_life", "landing"]
HEX_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')

# Minimum reasoning character counts per field
REASONING_MINIMUMS = {
    "reel_config": 800,
    "essay_analysis": 600,
    "creative_strategy": 600,
    "story_arc": 400,
    "peak_moment": 200,
    "visual_identity": 400,
    "production_config": 200,
    "brand_system": 150,
    "voice": 150,
    "audio_design": 150,
    "clip": 300,
    "visual_direction": 300,
    "detailed_prompt": 200,
    "subtitles": 50,
    "execution_metadata": 200,
    "quality_validation": 200,
}


# ============================================================================
# VALIDATION ENGINE
# ============================================================================

class ValidationError:
    def __init__(self, path: str, message: str, severity: str = "error"):
        self.path = path
        self.message = message
        self.severity = severity  # "error" = fatal, "warning" = proceed with caution

    def __str__(self):
        icon = "❌" if self.severity == "error" else "⚠️"
        return f"  {icon} [{self.path}] {self.message}"


class Validator:
    def __init__(self, config: dict, verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.errors: list[ValidationError] = []
        self.warnings: list[ValidationError] = []

    def error(self, path: str, msg: str):
        self.errors.append(ValidationError(path, msg, "error"))

    def warn(self, path: str, msg: str):
        self.warnings.append(ValidationError(path, msg, "warning"))

    def require(self, obj: dict, key: str, path: str, expected_type=None) -> Any:
        """Check a required field exists and optionally check type."""
        if key not in obj:
            self.error(path, f"Missing required field: '{key}'")
            return None
        val = obj[key]
        if expected_type and not isinstance(val, expected_type):
            self.error(path, f"'{key}' must be {expected_type.__name__}, got {type(val).__name__}")
            return None
        return val

    def check_reasoning(self, obj: dict, path: str, context_key: str):
        """Validate a _reasoning field exists and meets minimum length."""
        reasoning = obj.get("_reasoning")
        if reasoning is None:
            self.error(path, f"Missing '_reasoning' field")
            return
        if not isinstance(reasoning, str):
            self.error(path, f"'_reasoning' must be a string, got {type(reasoning).__name__}")
            return
        min_chars = REASONING_MINIMUMS.get(context_key, 100)
        actual = len(reasoning)
        if actual < min_chars:
            self.error(path, f"'_reasoning' too short: {actual} chars (minimum {min_chars})")
        if self.verbose:
            preview = reasoning[:200] + "..." if len(reasoning) > 200 else reasoning
            print(f"  💭 [{path}._reasoning] ({actual} chars): {preview}")

    def check_hex_color(self, color: str, path: str):
        if not HEX_COLOR_RE.match(color):
            self.error(path, f"Invalid hex color: '{color}' (expected #RRGGBB)")

    def validate(self) -> bool:
        """Run all validations. Returns True if no fatal errors."""
        print("\n🔍 VALIDATION PHASE")
        print("=" * 60)

        self._validate_metadata()
        self._validate_reel_config()
        self._validate_clips()
        self._validate_execution_metadata()
        self._validate_quality_validation()
        self._validate_cross_clip_coherence()

        # Summary
        print(f"\n{'=' * 60}")
        if self.errors:
            print(f"❌ VALIDATION FAILED: {len(self.errors)} error(s), {len(self.warnings)} warning(s)")
            for e in self.errors:
                print(str(e))
        if self.warnings:
            print(f"\n⚠️  Warnings ({len(self.warnings)}):")
            for w in self.warnings:
                print(str(w))
        if not self.errors:
            print(f"✅ VALIDATION PASSED ({len(self.warnings)} warning(s))")

        return len(self.errors) == 0

    def _validate_metadata(self):
        print("\n📋 Validating metadata...")
        meta = self.require(self.config, "metadata", "root", dict)
        if not meta:
            return
        self.require(meta, "essay_slug", "metadata", str)
        self.require(meta, "essay_path", "metadata", str)
        self.require(meta, "output_dir", "metadata", str)

        # Check essay file exists
        essay_path = meta.get("essay_path", "")
        if essay_path and not os.path.exists(essay_path):
            self.error("metadata.essay_path", f"Essay file not found: {essay_path}")

        print(f"  ✓ Essay: {meta.get('essay_slug', '?')}")

    def _validate_reel_config(self):
        print("\n🎬 Validating reel_config...")
        rc = self.require(self.config, "reel_config", "root", dict)
        if not rc:
            return

        self.check_reasoning(rc, "reel_config", "reel_config")
        self._validate_essay_analysis(rc)
        self._validate_creative_strategy(rc)
        self._validate_production_config(rc)

    def _validate_essay_analysis(self, rc: dict):
        print("\n  📖 Validating essay_analysis...")
        ea = self.require(rc, "essay_analysis", "reel_config", dict)
        if not ea:
            return
        self.check_reasoning(ea, "reel_config.essay_analysis", "essay_analysis")
        for field in ["core_thesis", "emotional_arc", "aha_moment", "hook", "punchline"]:
            val = self.require(ea, field, f"essay_analysis.{field}", str)
            if val and len(val) < 10:
                self.warn(f"essay_analysis.{field}", f"Suspiciously short: '{val}' ({len(val)} chars)")
        beats = self.require(ea, "key_beats", "essay_analysis", list)
        if beats and len(beats) < 3:
            self.warn("essay_analysis.key_beats", f"Only {len(beats)} beats — expected at least 5")
        print(f"    ✓ Thesis: {ea.get('core_thesis', '?')[:80]}...")

    def _validate_creative_strategy(self, rc: dict):
        print("\n  🎯 Validating creative_strategy...")
        cs = self.require(rc, "creative_strategy", "reel_config", dict)
        if not cs:
            return
        self.check_reasoning(cs, "reel_config.creative_strategy", "creative_strategy")
        self.require(cs, "approach_name", "creative_strategy", str)
        self.require(cs, "approach_description", "creative_strategy", str)

        # Must have considered alternatives
        options = self.require(cs, "approach_options_considered", "creative_strategy", list)
        if options is not None:
            if len(options) < 2:
                self.error("creative_strategy.approach_options_considered",
                           f"Must consider at least 3 approaches (found {len(options)})")
            for i, opt in enumerate(options):
                path = f"creative_strategy.options[{i}]"
                self.require(opt, "name", path, str)
                self.require(opt, "pros", path, list)
                self.require(opt, "cons", path, list)

        # Story arc
        arc = self.require(cs, "story_arc", "creative_strategy", dict)
        if arc:
            self.check_reasoning(arc, "creative_strategy.story_arc", "story_arc")
            total_arc_duration = 0
            for act_key in ["act_1_setup", "act_2_flip", "act_3_your_life", "act_4_landing"]:
                act = arc.get(act_key)
                if act:
                    dur = act.get("duration_s", 0)
                    total_arc_duration += dur
                else:
                    self.warn(f"story_arc.{act_key}", "Missing act definition")
            if total_arc_duration > 0 and not (TOTAL_DURATION_MIN_S <= total_arc_duration <= TOTAL_DURATION_MAX_S):
                self.warn("story_arc", f"Act durations sum to {total_arc_duration}s (target: {TOTAL_DURATION_MIN_S}-{TOTAL_DURATION_MAX_S}s)")

        # Peak moment
        peak = cs.get("peak_moment")
        if peak:
            self.check_reasoning(peak, "creative_strategy.peak_moment", "peak_moment")

        # Visual identity
        vi = cs.get("visual_identity")
        if vi:
            self.check_reasoning(vi, "creative_strategy.visual_identity", "visual_identity")

    def _validate_production_config(self, rc: dict):
        print("\n  🔧 Validating production_config...")
        pc = self.require(rc, "production_config", "reel_config", dict)
        if not pc:
            return
        self.check_reasoning(pc, "reel_config.production_config", "production_config")

        # Brand system
        brand = pc.get("brand_system")
        if brand:
            self.check_reasoning(brand, "production_config.brand_system", "brand_system")
            for color_key in ["cream_paper", "gold", "crimson", "dark_navy"]:
                color = brand.get(color_key)
                if color:
                    hex_val = color.get("hex", "")
                    self.check_hex_color(hex_val, f"brand_system.{color_key}.hex")
                    self.require(color, "usage", f"brand_system.{color_key}", str)

        # Technical
        tech = pc.get("technical")
        if tech:
            ar = tech.get("aspect_ratio", "")
            if ar not in VALID_ASPECT_RATIOS:
                self.error("technical.aspect_ratio", f"'{ar}' not in {VALID_ASPECT_RATIOS}")
            res = tech.get("resolution", "")
            if res not in VALID_RESOLUTIONS:
                self.error("technical.resolution", f"'{res}' not in {VALID_RESOLUTIONS}")
            total = tech.get("total_duration_s", 0)
            if not (TOTAL_DURATION_MIN_S <= total <= TOTAL_DURATION_MAX_S):
                self.error("technical.total_duration_s", f"{total}s outside allowed range [{TOTAL_DURATION_MIN_S}, {TOTAL_DURATION_MAX_S}]")
            clip_count = tech.get("clip_count", 0)
            if not (CLIP_COUNT_MIN <= clip_count <= CLIP_COUNT_MAX):
                self.error("technical.clip_count", f"{clip_count} outside allowed range [{CLIP_COUNT_MIN}, {CLIP_COUNT_MAX}]")
            print(f"    ✓ {ar} @ {res}, {total}s, {clip_count} clips")

        # Voice
        voice = pc.get("voice")
        if voice:
            self.check_reasoning(voice, "production_config.voice", "voice")

        # Audio design
        audio = pc.get("audio_design")
        if audio:
            self.check_reasoning(audio, "production_config.audio_design", "audio_design")

    def _validate_clips(self):
        print("\n🎞️  Validating clips...")
        clips = self.require(self.config, "clips", "root", list)
        if not clips:
            return

        tech = (self.config.get("reel_config", {}).get("production_config", {}).get("technical", {}))
        expected_count = tech.get("clip_count", 8)

        if len(clips) != expected_count:
            self.error("clips", f"Expected {expected_count} clips, found {len(clips)}")

        total_duration = 0
        total_words = 0
        clip_numbers_seen = set()

        for i, clip in enumerate(clips):
            path = f"clips[{i}]"
            self._validate_single_clip(clip, path, i)

            num = clip.get("clip_number", i + 1)
            if num in clip_numbers_seen:
                self.error(path, f"Duplicate clip_number: {num}")
            clip_numbers_seen.add(num)

            dur = clip.get("duration_seconds", 0)
            total_duration += dur

            narration = clip.get("narration", {})
            total_words += narration.get("word_count", 0)

        # Total duration check
        print(f"\n  ⏱️  Total clip duration: {total_duration}s")
        if not (TOTAL_DURATION_MIN_S <= total_duration <= TOTAL_DURATION_MAX_S):
            self.error("clips.total_duration",
                       f"Clips sum to {total_duration}s (must be {TOTAL_DURATION_MIN_S}-{TOTAL_DURATION_MAX_S}s)")
        else:
            print(f"    ✓ Within {TOTAL_DURATION_MIN_S}-{TOTAL_DURATION_MAX_S}s range")

        # Total word count / rate check
        if total_duration > 0:
            rate = total_words / total_duration
            print(f"  📝 Total narration: {total_words} words ({rate:.1f} w/s)")
            if rate > WORD_RATE_MAX:
                self.error("clips.narration_rate", f"Narration too fast: {rate:.1f} w/s (max {WORD_RATE_MAX})")
            elif rate < WORD_RATE_MIN:
                self.warn("clips.narration_rate", f"Narration very slow: {rate:.1f} w/s (min {WORD_RATE_MIN})")

        # Sequential clip numbers
        expected_nums = set(range(1, len(clips) + 1))
        if clip_numbers_seen != expected_nums:
            self.error("clips", f"Non-sequential clip numbers: {sorted(clip_numbers_seen)} (expected {sorted(expected_nums)})")

    def _validate_single_clip(self, clip: dict, path: str, index: int):
        title = clip.get("title", f"Clip {index + 1}")
        dur = clip.get("duration_seconds", 0)
        print(f"\n  🎬 Clip {index + 1}: \"{title}\" ({dur}s)")

        self.check_reasoning(clip, path, "clip")
        self.require(clip, "clip_number", path, int)
        self.require(clip, "title", path, str)
        self.require(clip, "duration_seconds", path, int)

        # Duration range
        if not (CLIP_DURATION_MIN_S <= dur <= CLIP_DURATION_MAX_S):
            self.error(f"{path}.duration_seconds",
                       f"{dur}s outside allowed range [{CLIP_DURATION_MIN_S}, {CLIP_DURATION_MAX_S}]")

        # Act assignment
        act = clip.get("act", "")
        if act and act not in VALID_ACTS:
            self.error(f"{path}.act", f"'{act}' not in {VALID_ACTS}")

        # Narration
        narration = clip.get("narration", {})
        if narration:
            self._validate_narration(narration, f"{path}.narration", dur)

        # Visual direction
        vd = clip.get("visual_direction")
        if vd:
            self.check_reasoning(vd, f"{path}.visual_direction", "visual_direction")
            self.require(vd, "opening_state", f"{path}.visual_direction", str)
            self.require(vd, "closing_state", f"{path}.visual_direction", str)

        # Detailed prompt — THE CRITICAL ONE
        dp = clip.get("detailed_prompt")
        if dp:
            self._validate_prompt(dp, f"{path}.detailed_prompt")
            # Validate COMBINED prompt (prompt_text + narration injection) fits API limit
            self._validate_combined_prompt(clip, path)
        else:
            self.error(path, "Missing 'detailed_prompt' — cannot generate video without it")

        # Subtitles
        subs = clip.get("subtitles")
        if subs:
            self.check_reasoning(subs, f"{path}.subtitles", "subtitles")
            lines = subs.get("lines", [])
            if lines:
                self._validate_subtitle_timing(lines, f"{path}.subtitles", dur)

        # Transitions
        trans = clip.get("transitions")
        if trans and index == 0:
            in_trans = trans.get("in_from_previous", "")
            if in_trans and in_trans not in ["none", "hard cut", ""]:
                self.warn(f"{path}.transitions.in_from_previous",
                          f"First clip has in-transition '{in_trans}' — should be 'none' or 'hard cut'")

        # Emotional function
        ef = clip.get("emotional_function")
        if ef:
            self.require(ef, "target_state", f"{path}.emotional_function", str)

    def _validate_narration(self, narration: dict, path: str, clip_duration: int):
        full_text = self.require(narration, "full_text", path, str)
        word_count = narration.get("word_count", 0)

        if full_text:
            actual_words = len(full_text.split())
            if abs(actual_words - word_count) > 3:
                self.error(f"{path}.word_count",
                           f"Stated {word_count} words but actual is {actual_words} (off by {abs(actual_words - word_count)})")

            # Per-clip word rate
            if clip_duration > 0:
                rate = actual_words / clip_duration
                if rate > WORD_RATE_MAX:
                    self.warn(f"{path}", f"Too fast: {actual_words} words in {clip_duration}s = {rate:.1f} w/s")

        # Timing validation
        timing = narration.get("timing", [])
        if timing:
            last_end = 0
            for j, t in enumerate(timing):
                start = t.get("start_s", 0)
                end = t.get("end_s", 0)
                if start < last_end - 0.1:  # small tolerance
                    self.warn(f"{path}.timing[{j}]", f"Overlapping: starts at {start}s but previous ends at {last_end}s")
                if end > clip_duration + 0.5:
                    self.error(f"{path}.timing[{j}]", f"Timing extends to {end}s but clip is only {clip_duration}s")
                if end <= start:
                    self.error(f"{path}.timing[{j}]", f"end_s ({end}) <= start_s ({start})")
                last_end = end

    def _validate_prompt(self, dp: dict, path: str):
        self.check_reasoning(dp, path, "detailed_prompt")
        prompt_text = self.require(dp, "prompt_text", path, str)
        stated_count = dp.get("character_count", 0)

        if not prompt_text:
            self.error(path, "Empty prompt_text — cannot generate video")
            return

        actual_count = len(prompt_text)

        # Hard limit
        if actual_count > PROMPT_CHAR_HARD_LIMIT:
            self.error(f"{path}.prompt_text",
                       f"EXCEEDS HARD LIMIT: {actual_count} chars (limit: {PROMPT_CHAR_HARD_LIMIT})")

        # Target range
        if actual_count < PROMPT_CHAR_TARGET_MIN:
            self.warn(f"{path}.prompt_text",
                      f"Prompt short: {actual_count} chars (target min: {PROMPT_CHAR_TARGET_MIN}). May underspecify visuals.")
        elif actual_count > PROMPT_CHAR_TARGET_MAX:
            self.warn(f"{path}.prompt_text",
                      f"Prompt near limit: {actual_count} chars (target max: {PROMPT_CHAR_TARGET_MAX}). Cutting it close.")

        # Stated vs actual char count
        if abs(actual_count - stated_count) > 10:
            self.error(f"{path}.character_count",
                       f"Stated {stated_count} chars but actual is {actual_count} (off by {abs(actual_count - stated_count)})")

        # Content checks — does the prompt contain key information?
        prompt_lower = prompt_text.lower()
        if "9:16" not in prompt_text and "9 16" not in prompt_lower and "vertical" not in prompt_lower:
            self.warn(f"{path}.prompt_text", "Prompt doesn't mention aspect ratio (9:16 or vertical)")
        if "480p" not in prompt_text and "720p" not in prompt_text:
            self.warn(f"{path}.prompt_text", "Prompt doesn't mention resolution")

        print(f"    ✓ Prompt: {actual_count} chars (stated: {stated_count})")

    def _validate_subtitle_timing(self, lines: list, path: str, clip_duration: int):
        for j, line in enumerate(lines):
            start = line.get("start_s", 0)
            end = line.get("end_s", 0)
            text = line.get("text", "")
            if end > clip_duration + 0.5:
                self.warn(f"{path}.lines[{j}]", f"Subtitle extends to {end}s but clip is {clip_duration}s")
            if not text:
                self.warn(f"{path}.lines[{j}]", "Empty subtitle text")

    def _validate_combined_prompt(self, clip: dict, path: str):
        """Simulate narration injection and validate combined length fits API limit.
        
        This catches oversize prompts at validation time (free) instead of
        at API call time (expensive). The combined prompt = prompt_text + narration block.
        """
        base_prompt = clip.get("detailed_prompt", {}).get("prompt_text", "")
        narration = clip.get("narration", {})
        
        if not narration or not narration.get("full_text"):
            # No narration to inject — just check base prompt
            if len(base_prompt) > COMBINED_PROMPT_HARD_LIMIT:
                self.error(f"{path}.combined_prompt",
                           f"prompt_text alone is {len(base_prompt)} chars, exceeds {COMBINED_PROMPT_HARD_LIMIT} limit")
            return
        
        # Simulate the narration block that _inject_narration() will build
        voice_cfg = (self.config.get("reel_config", {})
                     .get("production_config", {})
                     .get("voice", {}))
        voice_desc = voice_cfg.get("description", "deep male narrator with warm baritone voice")
        
        narr_lines = []
        timing = narration.get("timing", [])
        if timing:
            for t in timing:
                start = t.get("start_s", 0)
                end = t.get("end_s", 0)
                text = t.get("text", "")
                narr_lines.append(f'[{start:.1f}-{end:.1f}s]: "{text}"')
        else:
            narr_lines.append(f'"{narration["full_text"]}"')
        
        delivery = narration.get("delivery_notes", "")
        delivery_str = f" {delivery}" if delivery else ""
        
        narration_block = (
            f"\n\nNARRATION ({voice_desc}.{delivery_str}):\n"
            + "\n".join(narr_lines)
        )
        
        combined_len = len(base_prompt) + len(narration_block)
        
        if combined_len > COMBINED_PROMPT_HARD_LIMIT:
            self.error(f"{path}.combined_prompt",
                       f"prompt_text ({len(base_prompt)}) + narration injection ({len(narration_block)}) "
                       f"= {combined_len} chars, EXCEEDS {COMBINED_PROMPT_HARD_LIMIT} limit. "
                       f"Shorten prompt_text by at least {combined_len - COMBINED_PROMPT_HARD_LIMIT} chars.")
        elif combined_len > COMBINED_PROMPT_HARD_LIMIT - 100:
            self.warn(f"{path}.combined_prompt",
                      f"Combined prompt is {combined_len} chars — only {COMBINED_PROMPT_HARD_LIMIT - combined_len} "
                      f"chars headroom. Consider trimming prompt_text.")
        
        print(f"    ✓ Combined prompt: {combined_len} chars "
              f"(prompt: {len(base_prompt)} + narration: {len(narration_block)}, "
              f"limit: {COMBINED_PROMPT_HARD_LIMIT})")

    def _validate_execution_metadata(self):
        print("\n⚙️  Validating execution_metadata...")
        em = self.config.get("execution_metadata")
        if em:
            self.check_reasoning(em, "execution_metadata", "execution_metadata")
        else:
            self.warn("execution_metadata", "Missing — will use defaults")

    def _validate_quality_validation(self):
        print("\n✅ Validating quality_validation...")
        qv = self.config.get("quality_validation")
        if not qv:
            self.error("quality_validation", "Missing quality_validation section — agent must self-validate")
            return
        self.check_reasoning(qv, "quality_validation", "quality_validation")

    def _validate_cross_clip_coherence(self):
        """Cross-clip checks that can't be done per-clip."""
        print("\n🔗 Cross-clip coherence checks...")
        clips = self.config.get("clips", [])
        if not clips:
            return

        # Check act coverage — should have at least setup and landing
        acts_used = {c.get("act") for c in clips}
        if "setup" not in acts_used:
            self.warn("clips.acts", "No clip assigned to 'setup' act")
        if "landing" not in acts_used:
            self.warn("clips.acts", "No clip assigned to 'landing' act")

        # Check transitions reference each other
        for i in range(1, len(clips)):
            prev_out = clips[i - 1].get("transitions", {}).get("out_to_next", "")
            curr_in = clips[i].get("transitions", {}).get("in_from_previous", "")
            if prev_out and curr_in and prev_out != curr_in:
                self.warn(f"clips[{i}].transitions",
                          f"Transition mismatch: clip {i} out='{prev_out}' but clip {i + 1} in='{curr_in}'")

        # Check narration continuity — no massive gaps or overlaps in the story
        all_narration = " ".join(c.get("narration", {}).get("full_text", "") for c in clips)
        total_narration_words = len(all_narration.split())
        print(f"  ✓ Total narration: {total_narration_words} words across {len(clips)} clips")
        print(f"  ✓ Acts used: {sorted(acts_used - {None})}")


# ============================================================================
# API CLIENT
# ============================================================================

class GrokVideoClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def fire_clip(self, prompt: str, duration: int, aspect_ratio: str, resolution: str) -> dict:
        """Fire a single video generation job. Returns {request_id, ...} or raises."""
        payload = {
            "model": "grok-imagine-video",
            "prompt": prompt,
            "duration": duration,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution
        }
        resp = requests.post(API_FIRE_URL, headers=self.headers, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 429:
            raise RuntimeError(f"Rate limited (429): {resp.text[:200]}")
        else:
            raise RuntimeError(f"API error {resp.status_code}: {resp.text[:300]}")

    def poll_job(self, request_id: str) -> dict:
        """Poll a single job. Returns full response."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = requests.get(f"{API_POLL_URL}/{request_id}", headers=headers, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            raise RuntimeError(f"Poll error {resp.status_code}: {resp.text[:200]}")

    def download_video(self, url: str, output_path: str) -> int:
        """Download video from URL. Returns file size in bytes."""
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            f.write(resp.content)
        return len(resp.content)


# ============================================================================
# GENERATION ENGINE
# ============================================================================

class ReelGenerator:
    def __init__(self, config: dict, output_dir: str, client: GrokVideoClient):
        self.config = config
        self.output_dir = Path(output_dir)
        self.client = client
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_technical(self) -> dict:
        return self.config.get("reel_config", {}).get("production_config", {}).get("technical", {})

    def _inject_narration(self, clip: dict) -> str:
        """Build the final prompt by injecting narration into the visual prompt_text.
        
        The detailed_prompt.prompt_text contains visual direction only.
        The narration field contains the voiceover text + timing.
        We combine them so the API generates video WITH voice.
        """
        base_prompt = clip["detailed_prompt"]["prompt_text"]
        narration = clip.get("narration", {})
        
        if not narration or not narration.get("full_text"):
            return base_prompt
        
        # Get voice config from production_config
        voice_cfg = (self.config.get("reel_config", {})
                     .get("production_config", {})
                     .get("voice", {}))
        voice_desc = voice_cfg.get("description", "deep male narrator with warm baritone voice")
        
        # Build compact narration block with timing
        narr_lines = []
        timing = narration.get("timing", [])
        if timing:
            for t in timing:
                start = t.get("start_s", 0)
                end = t.get("end_s", 0)
                text = t.get("text", "")
                narr_lines.append(f'[{start:.1f}-{end:.1f}s]: "{text}"')
        else:
            narr_lines.append(f'"{narration["full_text"]}"')
        
        delivery = narration.get("delivery_notes", "")
        delivery_str = f" {delivery}" if delivery else ""
        
        narration_block = (
            f"\n\nNARRATION ({voice_desc}.{delivery_str}):\n"
            + "\n".join(narr_lines)
        )
        
        combined = base_prompt + narration_block
        
        # Hard fail if over limit — should have been caught in validation
        if len(combined) > COMBINED_PROMPT_HARD_LIMIT:
            raise ValueError(
                f"Clip {clip['clip_number']}: combined prompt is {len(combined)} chars "
                f"(limit {COMBINED_PROMPT_HARD_LIMIT}). This should have been caught in validation. "
                f"Run --dry-run first!"
            )
        
        return combined

    def fire_all_clips(self) -> dict:
        """Fire all clips in parallel. Returns {clip_number: {request_id, filename, duration}}."""
        clips = self.config["clips"]
        tech = self.extract_technical()
        aspect_ratio = tech.get("aspect_ratio", "9:16")
        resolution = tech.get("resolution", "480p")

        print(f"\n🚀 FIRING {len(clips)} CLIPS")
        print("=" * 60)

        jobs = {}
        errors = []

        def fire_one(clip):
            num = clip["clip_number"]
            prompt = self._inject_narration(clip)
            duration = clip["duration_seconds"]
            filename = f"clip{num}.mp4"
            try:
                result = self.client.fire_clip(prompt, duration, aspect_ratio, resolution)
                request_id = result["request_id"]
                print(f"  ✅ Clip {num} \"{clip['title']}\": {request_id}")
                return num, {
                    "request_id": request_id,
                    "filename": filename,
                    "duration": duration,
                    "title": clip["title"]
                }
            except Exception as e:
                print(f"  ❌ Clip {num} \"{clip['title']}\": {e}")
                errors.append((num, str(e)))
                return num, None

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fire_one, clip): clip for clip in clips}
            for future in as_completed(futures):
                num, result = future.result()
                if result:
                    jobs[num] = result

        if errors:
            print(f"\n❌ {len(errors)} clip(s) failed to fire:")
            for num, err in errors:
                print(f"  Clip {num}: {err}")
            if len(errors) == len(clips):
                raise RuntimeError("All clips failed to fire. Check API key and credits.")

        # Save jobs to file for recovery
        jobs_file = self.output_dir / "jobs.json"
        with open(jobs_file, "w") as f:
            json.dump({str(k): v for k, v in jobs.items()}, f, indent=2)
        print(f"\n  💾 Jobs saved to {jobs_file}")

        return jobs

    def poll_and_download(self, jobs: dict) -> dict:
        """Poll all jobs until done, then download. Returns {clip_number: filepath}."""
        print(f"\n⏳ POLLING {len(jobs)} JOBS")
        print("=" * 60)

        downloaded = {}
        failed = {}
        start = time.time()

        while time.time() - start < POLL_TIMEOUT_S:
            pending = {k: v for k, v in jobs.items() if k not in downloaded and k not in failed}
            if not pending:
                break

            for num, info in pending.items():
                try:
                    data = self.client.poll_job(info["request_id"])
                    status = data.get("status", "unknown")

                    if status == "done":
                        url = data["video"]["url"]
                        filepath = self.output_dir / info["filename"]
                        size = self.client.download_video(url, str(filepath))
                        downloaded[num] = str(filepath)
                        print(f"  ✅ Clip {num} \"{info['title']}\": {size:,} bytes → {filepath.name}")

                        # Verify file isn't suspiciously small
                        if size < 50_000:
                            print(f"  ⚠️  Clip {num} is only {size:,} bytes — may be corrupted")

                    elif status == "failed":
                        err = data.get("error", "unknown")
                        failed[num] = err
                        print(f"  ❌ Clip {num} \"{info['title']}\" FAILED: {err}")

                except Exception as e:
                    print(f"  ⚠️  Clip {num} poll error: {e}")

            remaining = len(pending) - len([k for k in pending if k in downloaded or k in failed])
            elapsed = int(time.time() - start)
            if remaining > 0:
                print(f"  ⏳ {remaining} pending... ({elapsed}s elapsed)")
                time.sleep(POLL_INTERVAL_S)

        # Timeout check
        timed_out = {k for k in jobs if k not in downloaded and k not in failed}
        if timed_out:
            print(f"\n⏰ TIMEOUT: Clips {sorted(timed_out)} did not complete in {POLL_TIMEOUT_S}s")

        if failed:
            print(f"\n❌ {len(failed)} clip(s) failed generation:")
            for num, err in sorted(failed.items()):
                print(f"  Clip {num}: {err}")

        return downloaded

    def stitch(self, clip_files: dict) -> str:
        """Stitch clips in order with ffmpeg. Returns output path."""
        print(f"\n🎬 STITCHING {len(clip_files)} CLIPS")
        print("=" * 60)

        # Sort by clip number
        sorted_clips = sorted(clip_files.items(), key=lambda x: x[0])
        total_clips = len(self.config["clips"])

        # Check we have all clips
        missing = set(range(1, total_clips + 1)) - set(clip_files.keys())
        if missing:
            print(f"  ⚠️  Missing clips: {sorted(missing)} — stitching what we have")

        # Write concat file
        concat_path = self.output_dir / "concat.txt"
        with open(concat_path, "w") as f:
            for num, filepath in sorted_clips:
                f.write(f"file '{Path(filepath).name}'\n")

        # Get output filename from essay slug
        slug = self.config.get("metadata", {}).get("essay_slug", "reel")
        output_path = self.output_dir / f"{slug}-reel.mp4"

        # ffmpeg stitch with re-encode for consistency
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_path),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(output_path)
        ]

        print(f"  Running: {' '.join(cmd[:6])}... → {output_path.name}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode != 0:
            print(f"  ❌ ffmpeg failed:\n{result.stderr[-500:]}")
            raise RuntimeError("ffmpeg stitching failed")

        # Verify output
        if not output_path.exists():
            raise RuntimeError(f"Output file not created: {output_path}")

        size = output_path.stat().st_size
        print(f"  ✅ Output: {output_path.name} ({size:,} bytes, {size / 1024 / 1024:.1f} MB)")

        # Verify duration with ffprobe
        probe_cmd = [
            "ffprobe", "-v", "quiet", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(output_path)
        ]
        probe = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
        if probe.returncode == 0:
            actual_duration = float(probe.stdout.strip())
            print(f"  ⏱️  Duration: {actual_duration:.1f}s")

            if actual_duration < TOTAL_DURATION_MIN_S:
                print(f"  ⚠️  UNDER MINIMUM: {actual_duration:.1f}s < {TOTAL_DURATION_MIN_S}s")
            elif actual_duration > TOTAL_DURATION_MAX_S + 2:  # small tolerance for encoding
                print(f"  ⚠️  OVER MAXIMUM: {actual_duration:.1f}s > {TOTAL_DURATION_MAX_S}s")
            else:
                print(f"  ✅ Duration within target range")

        return str(output_path)


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate a Missing Chapters reel from config JSON")
    parser.add_argument("config", help="Path to reel config JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, don't fire API")
    parser.add_argument("--skip-generation", action="store_true", help="Skip API, stitch existing clips")
    parser.add_argument("--output-dir", help="Override output directory")
    parser.add_argument("--verbose", action="store_true", help="Print reasoning fields")
    args = parser.parse_args()

    # Load config
    print(f"📂 Loading config: {args.config}")
    with open(args.config) as f:
        config = json.load(f)

    # Determine output dir
    output_dir = args.output_dir or config.get("metadata", {}).get("output_dir", ".")
    print(f"📁 Output dir: {output_dir}")

    # ── PHASE 1: VALIDATION ──
    validator = Validator(config, verbose=args.verbose)
    valid = validator.validate()

    if not valid:
        print("\n🛑 Cannot proceed — fix validation errors first.")
        sys.exit(1)

    if args.dry_run:
        print("\n🏁 Dry run complete. No API calls made.")
        sys.exit(0)

    # ── PHASE 2: CHECK API KEY ──
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("\n❌ XAI_API_KEY environment variable not set")
        sys.exit(1)
    print(f"\n🔑 API key: {api_key[:8]}...{api_key[-4:]}")

    client = GrokVideoClient(api_key)
    generator = ReelGenerator(config, output_dir, client)

    if args.skip_generation:
        # ── PHASE 3b: STITCH EXISTING ──
        print("\n⏩ Skipping generation — looking for existing clips...")
        clip_files = {}
        for clip in config["clips"]:
            num = clip["clip_number"]
            filepath = Path(output_dir) / f"clip{num}.mp4"
            if filepath.exists():
                clip_files[num] = str(filepath)
                print(f"  ✓ Found {filepath.name}")
            else:
                print(f"  ✗ Missing {filepath.name}")
        if not clip_files:
            print("❌ No clip files found")
            sys.exit(1)
    else:
        # ── PHASE 3a: FIRE + DOWNLOAD ──
        jobs = generator.fire_all_clips()
        if not jobs:
            print("\n❌ No jobs were created")
            sys.exit(1)
        clip_files = generator.poll_and_download(jobs)

    if not clip_files:
        print("\n❌ No clips available for stitching")
        sys.exit(1)

    # ── PHASE 4: STITCH ──
    output_path = generator.stitch(clip_files)

    # ── PHASE 5: SUMMARY ──
    print(f"\n{'=' * 60}")
    print(f"🏁 COMPLETE")
    print(f"  📼 Output: {output_path}")
    print(f"  🎞️  Clips: {len(clip_files)}/{len(config['clips'])}")
    slug = config.get("metadata", {}).get("essay_slug", "?")
    print(f"  📝 Essay: {slug}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
