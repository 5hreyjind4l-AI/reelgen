#!/usr/bin/env python3
"""
Reel Config Generator
======================
Reads a text/markdown source file, sends it to an LLM via any OpenAI-compatible
API, and outputs a validated reel-config.json ready for generate_reel.py.

Usage:
    python3 generate_config.py <source-file> [options]
    python3 generate_config.py content/survivorship-bias.md
    python3 generate_config.py essay.md --model gpt-5.4 --output-dir output/
    python3 generate_config.py essay.md --api-base https://api.openai.com/v1 --api-key sk-...

Options:
    --model MODEL        Model to use (default: gpt-4o)
    --api-base URL       OpenAI-compatible API base (default: https://api.openai.com/v1)
    --api-key KEY        API key (or set OPENAI_API_KEY env var)
    --output-dir DIR     Output directory (default: output/<slug>/)
    --slug SLUG          Override slug (default: derived from filename)
    --force              Overwrite existing reel-config.json
    --max-retries N      Max fix attempts on validation failure (default: 2)
    --temperature T      Sampling temperature (default: 0.7)
    --suffix SUFFIX      Output filename suffix (e.g., --suffix v2 → reel-config-v2.json)
    --system-prompt FILE Custom system prompt file (overrides built-in)
    --schema FILE        Custom schema reference file (overrides built-in)
    --validate-only FILE Only run validation on an existing config
    --dry-run            Show what would be generated, don't call API
    --verbose            Print full prompts and reasoning

Dependencies:
    pip install requests

    Validation requires generate_reel.py in the same directory.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# ============================================================================
# DEFAULTS
# ============================================================================

SCRIPT_DIR = Path(__file__).parent
GENERATE_REEL_SCRIPT = SCRIPT_DIR / "generate_reel.py"

DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_RETRIES = 2
MAX_OUTPUT_TOKENS = 64000

# ============================================================================
# SCHEMA REFERENCE (embedded — override with --schema)
# ============================================================================

SCHEMA_REFERENCE = """
{
  "$schema": "reel-config-v1",
  "metadata": {
    "essay_slug": "<slug>",
    "source_path": "<path to source file>",
    "output_dir": "<path to output dir>",
    "version": "1.0.0",
    "generated_at": "<ISO-8601>"
  },
  "reel_config": {
    "_reasoning": "string (1000+ chars) — Why this entire approach was chosen",
    "essay_analysis": {
      "_reasoning": "string (800+ chars) — Deep reading, thematic extraction, emotional beats",
      "core_thesis": "string (1 sentence)",
      "emotional_arc": "string",
      "key_beats": ["string", "..."],
      "aha_moment": "string",
      "hook": "string",
      "punchline": "string",
      "differentiation": "string — How this content differs from similar material"
    },
    "creative_strategy": {
      "_reasoning": "string (800+ chars) — Evaluation of 3+ structural approaches",
      "approach_name": "string",
      "approach_description": "string",
      "approach_options_considered": [
        {
          "name": "string",
          "description": "string",
          "pros": ["string"],
          "cons": ["string"],
          "why_rejected": "string (empty for chosen approach)"
        }
      ],
      "story_arc": {
        "_reasoning": "string (500+ chars)",
        "act_1_setup": {"duration_s": 15, "emotional_state": "...", "function": "..."},
        "act_2_flip": {"duration_s": 15, "emotional_state": "...", "function": "..."},
        "act_3_your_life": {"duration_s": 15, "emotional_state": "...", "function": "..."},
        "act_4_landing": {"duration_s": 15, "emotional_state": "...", "function": "..."}
      },
      "peak_moment": {
        "timestamp_s": 48,
        "_reasoning": "string (300+ chars)",
        "description": "string"
      },
      "visual_identity": {
        "_reasoning": "string (500+ chars)",
        "signature_element": "string",
        "iconic_image": "string",
        "color_dominance": "string",
        "emotional_signature": "string"
      }
    },
    "production_config": {
      "_reasoning": "string (300+ chars)",
      "brand_system": {
        "_reasoning": "string (200+ chars)",
        "primary": {"hex": "#RRGGBB", "usage": "description"},
        "secondary": {"hex": "#RRGGBB", "usage": "description"},
        "accent": {"hex": "#RRGGBB", "usage": "description"},
        "background": {"hex": "#RRGGBB", "usage": "description"}
      },
      "voice": {
        "_reasoning": "string (200+ chars)",
        "gender": "male|female",
        "register": "string",
        "pace": "string",
        "persona": "string",
        "reference": "string"
      },
      "technical": {
        "aspect_ratio": "9:16",
        "resolution": "480p",
        "total_duration_s": 60,
        "clip_count": 8,
        "style": "string — visual style description",
        "camera": "string — camera behavior"
      },
      "audio_design": {
        "_reasoning": "string (200+ chars)",
        "ambient_base": "string",
        "drawing_sounds": "string",
        "transitions": "string",
        "reveals": "string",
        "punchline": "string"
      }
    }
  },
  "clips": [
    {
      "_reasoning": "string (500+ chars) — Why this clip exists, what it contributes",
      "clip_number": 1,
      "title": "string",
      "duration_seconds": 8,
      "act": "setup|flip|your_life|landing",
      "narration": {
        "full_text": "Exact words spoken",
        "word_count": 25,
        "timing": [
          {"start_s": 0.0, "end_s": 1.5, "text": "..."}
        ],
        "delivery_notes": "string"
      },
      "visual_direction": {
        "_reasoning": "string (400+ chars)",
        "opening_state": "string",
        "closing_state": "string",
        "motion_summary": "string",
        "key_motifs": ["string"],
        "color_progression": "string"
      },
      "detailed_prompt": {
        "_reasoning": "string (300+ chars)",
        "prompt_text": "THE ACTUAL VIDEO API PROMPT — 1500-3500 chars, HARD LIMIT 3900",
        "character_count": 2882,
        "prompt_strategy": "string"
      },
      "sound_design": {
        "ambient": "string",
        "sync_sounds": [{"trigger_s": 0.0, "sound": "...", "volume": "20%"}],
        "music": "string"
      },
      "subtitles": {
        "_reasoning": "string (100+ chars)",
        "lines": [
          {"start_s": 0.0, "end_s": 1.5, "text": "...", "position": "bottom-center 12%"}
        ],
        "style": "bold white #ffffff sans-serif, 2px dark drop shadow"
      },
      "transitions": {
        "in_from_previous": "hard cut|paper tear|crack-reveal|none",
        "out_to_next": "string",
        "continuity_elements": ["string"]
      },
      "emotional_function": {
        "target_state": "string",
        "how_achieved": "string",
        "risk_if_wrong": "string"
      }
    }
  ],
  "execution_metadata": {
    "_reasoning": "string (300+ chars)",
    "generation_order": "parallel_all_clips",
    "polling_strategy": "loop_until_all_done",
    "stitching": {
      "ffmpeg_command": "string",
      "codec": "libx264",
      "audio_codec": "aac"
    }
  },
  "quality_validation": {
    "_reasoning": "string (300+ chars)",
    "word_budget_check": "X words / 60s = Y w/s ✓",
    "char_limit_check": "all prompts < 3500 ✓",
    "narration_coverage": "all content beats covered ✓",
    "visual_coherence": "description of visual thread ✓",
    "punchline_strength": "description of ending impact ✓"
  }
}
"""

# ============================================================================
# SYSTEM PROMPT (override with --system-prompt)
# ============================================================================

DEFAULT_SYSTEM_PROMPT = """You are a senior creative director and video producer.

Your job: Read source content and output ONE complete JSON config file that defines a 50-60 second vertical reel.

## CRITICAL RULES

1. **Output ONLY valid JSON.** No markdown, no explanation, no code fences. Just the JSON object.

2. **Every `_reasoning` field must meet minimum character counts:**
   - reel_config._reasoning: 1000+ chars
   - essay_analysis._reasoning: 800+ chars
   - creative_strategy._reasoning: 800+ chars
   - story_arc._reasoning: 500+ chars
   - peak_moment._reasoning: 300+ chars
   - visual_identity._reasoning: 500+ chars
   - production_config._reasoning: 300+ chars
   - brand_system._reasoning: 200+ chars
   - voice._reasoning: 200+ chars
   - audio_design._reasoning: 200+ chars
   - Each clip._reasoning: 500+ chars
   - Each visual_direction._reasoning: 400+ chars
   - Each detailed_prompt._reasoning: 300+ chars
   - Each subtitles._reasoning: 100+ chars
   - execution_metadata._reasoning: 300+ chars
   - quality_validation._reasoning: 300+ chars

3. **Prompt text constraints (THE MOST IMPORTANT RULE):**
   - Each clip's `detailed_prompt.prompt_text` must be 1500-3500 characters
   - HARD LIMIT: 3900 chars for prompt_text (narration injection adds ~200-400 chars)
   - `character_count` must match actual `len(prompt_text)` within 10 chars
   - Count characters CAREFULLY. This is the #1 source of validation failures.

4. **Narration constraints:**
   - `word_count` must match actual word count of `full_text` within 3 words
   - Word rate: 1.5-3.5 words/second per clip
   - Total narration: 50-60 seconds of spoken content across all clips
   - Narration timing must not exceed clip duration

5. **Duration constraints:**
   - Total: 50-60 seconds exactly
   - Per clip: 5-15 seconds each
   - Clip count: 4-12 clips (8 is ideal)
   - Clip numbers must be sequential starting from 1

6. **Creative approach:**
   - Consider 3+ structural approaches before choosing
   - Document ALL in approach_options_considered (including chosen one)
   - The chosen approach should have why_rejected as empty string
   - 4-act structure: setup → flip → your_life → landing
   - Each clip must specify which act it belongs to
   - Transitions between clips must be coherent

7. **Visual prompt writing tips:**
   - Include hex color codes in prompts
   - Specify position using percentages
   - Describe motion second-by-second
   - Always mention "9:16 vertical format, 480p"
   - NEVER describe photorealistic scenes unless specifically intended

## SCHEMA

{schema}

## PROCESS

1. Read the source content deeply — understand its emotional arc, not just its thesis
2. Fill _reasoning fields FIRST — these drive your creative decisions
3. Consider 3+ creative approaches, document trade-offs
4. Design the full arc before any clip prompts
5. Write all clip prompts, COUNT CHARACTERS CAREFULLY
6. Self-validate with quality_validation section
7. Output the complete JSON
"""

# ============================================================================
# CORE LOGIC
# ============================================================================

def build_prompt(
    slug: str,
    source_text: str,
    source_path: str,
    output_dir: str,
    system_prompt: str,
    schema: str,
) -> tuple[str, str]:
    """Build system and user prompts for the LLM call."""
    now = datetime.now(timezone.utc).isoformat()
    system = system_prompt.format(schema=schema)

    user = f"""Generate the reel config JSON for this content.

**Slug:** {slug}
**Source path:** {source_path}
**Output dir:** {output_dir}
**Timestamp:** {now}

---

## SOURCE CONTENT

{source_text}

---

Now output the complete JSON. Remember:
- prompt_text: 1500-3500 chars each (HARD LIMIT 3900)
- character_count must match actual length within 10
- word_count must match actual words within 3
- Total duration: 50-60s
- Output ONLY the JSON, no markdown fences, no commentary."""

    return system, user


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float,
    verbose: bool = False,
) -> str:
    """Call the OpenAI-compatible chat completions API with streaming."""
    url = f"{api_base}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "stream": True,
    }

    if verbose:
        print(f"  📤 Sending {len(system_prompt) + len(user_prompt)} chars to {model}")
        print(f"  📤 URL: {url}")

    start = time.time()
    content_parts = []

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=900, stream=True)
        resp.raise_for_status()

        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                text = delta.get("content", "")
                if text:
                    content_parts.append(text)
                    total_so_far = sum(len(p) for p in content_parts)
                    if total_so_far % 10000 < len(text):
                        print(f"  📥 Streaming... {total_so_far:,} chars", flush=True)
            except json.JSONDecodeError:
                continue

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"API call failed: {e}")

    elapsed = time.time() - start
    content = "".join(content_parts)
    print(f"  ✅ Response in {elapsed:.1f}s — {len(content):,} chars streamed")

    return content


def extract_json(raw: str) -> dict:
    """Extract JSON from LLM response, handling markdown fences."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


def validate_config(config_path: str, verbose: bool = False) -> tuple[bool, str]:
    """Run generate_reel.py --dry-run on the config and capture output."""
    if not GENERATE_REEL_SCRIPT.exists():
        return True, "(Skipped — generate_reel.py not found in same directory)"

    cmd = [sys.executable, str(GENERATE_REEL_SCRIPT), config_path, "--dry-run"]
    if verbose:
        cmd.append("--verbose")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    output = result.stdout + result.stderr
    passed = result.returncode == 0 and "VALIDATION PASSED" in output

    return passed, output


def build_fix_prompt(config_json: str, validation_errors: str) -> str:
    """Build a prompt to fix validation failures."""
    return f"""The reel config JSON you generated failed validation. Fix ALL errors and return the corrected complete JSON.

## VALIDATION OUTPUT
{validation_errors}

## ORIGINAL JSON (with errors)
{config_json}

## INSTRUCTIONS
1. Fix every ❌ error listed above
2. Pay special attention to:
   - character_count must match actual len(prompt_text) within 10
   - word_count must match actual word count of full_text within 3
   - All _reasoning fields must meet minimum char counts
   - prompt_text must be under 3900 chars (leave room for narration injection)
   - Total duration must be 50-60s
3. Return the COMPLETE corrected JSON — not just the changed parts
4. Output ONLY the JSON, no markdown fences, no commentary."""


def generate_single(
    source_path: str,
    slug: str,
    output_dir: str,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float,
    max_retries: int,
    system_prompt: str,
    schema: str,
    force: bool = False,
    verbose: bool = False,
    suffix: str = "",
) -> tuple[bool, str]:
    """Generate reel config for a single source file. Returns (success, message)."""

    source = Path(source_path)
    out = Path(output_dir)
    config_filename = f"reel-config-{suffix}.json" if suffix else "reel-config.json"
    config_path = out / config_filename
    debug_suffix = f"-{suffix}" if suffix else ""

    if not source.exists():
        return False, f"Source not found: {source}"

    if config_path.exists() and not force:
        return True, f"Config already exists (use --force to overwrite)"

    print(f"\n{'='*60}")
    print(f"🎬 Generating reel config: {slug}")
    print(f"{'='*60}")

    source_text = source.read_text()
    print(f"  📖 Source: {len(source_text)} chars ({len(source_text.split())} words)")

    sys_prompt, user_prompt = build_prompt(
        slug, source_text, str(source), str(out), system_prompt, schema
    )
    print(f"  📝 Prompt: {len(sys_prompt)} system + {len(user_prompt)} user chars")

    # Call LLM
    print(f"\n  🤖 Calling {model}...")
    try:
        raw_response = call_llm(sys_prompt, user_prompt, model, api_base, api_key, temperature, verbose)
    except Exception as e:
        return False, f"LLM call failed: {e}"

    # Parse JSON
    try:
        config = extract_json(raw_response)
    except json.JSONDecodeError as e:
        debug_path = out / f"reel-config{debug_suffix}-raw-debug.txt"
        out.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(raw_response)
        return False, f"JSON parse error: {e}\nRaw response saved to {debug_path}"

    # Write initial config
    out.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    print(f"  💾 Wrote {config_path} ({len(json.dumps(config))} chars)")

    # Validate + fix loop
    attempt = 0
    while attempt <= max_retries:
        print(f"\n  🔍 Validation (attempt {attempt + 1}/{max_retries + 1})...")
        passed, validation_output = validate_config(str(config_path), verbose)

        if passed:
            print(f"\n  ✅ {slug}: Validation PASSED!")
            return True, "Generated and validated successfully"

        if attempt == max_retries:
            print(f"\n  ❌ {slug}: Validation FAILED after {max_retries + 1} attempts")
            (out / f"validation-errors{debug_suffix}.txt").write_text(validation_output)
            return False, f"Validation failed after {max_retries + 1} attempts. Errors saved."

        print(f"\n  🔧 Fixing errors (retry {attempt + 1}/{max_retries})...")
        fix_prompt = build_fix_prompt(json.dumps(config, indent=2), validation_output)

        try:
            fix_response = call_llm(
                system_prompt.format(schema=schema),
                fix_prompt, model, api_base, api_key,
                temperature * 0.8, verbose,
            )
            config = extract_json(fix_response)
            config_path.write_text(json.dumps(config, indent=2))
            print(f"  💾 Wrote fixed config ({len(json.dumps(config))} chars)")
        except Exception as e:
            print(f"  ❌ Fix attempt failed: {e}")

        attempt += 1

    return False, "Unexpected exit from retry loop"


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate reel config JSON from source content via LLM"
    )
    parser.add_argument("source", nargs="?", help="Source file (markdown, text, etc.)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model (default: {DEFAULT_MODEL})")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help=f"API base URL")
    parser.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--slug", default=None, help="Override slug (default: filename stem)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing configs")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Max fix retries")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature")
    parser.add_argument("--suffix", default="", help="Output filename suffix")
    parser.add_argument("--system-prompt", default=None, help="Custom system prompt file")
    parser.add_argument("--schema", default=None, help="Custom schema reference file")
    parser.add_argument("--validate-only", default=None, metavar="CONFIG", help="Only validate an existing config")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    # Resolve API key
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")

    # Load custom system prompt / schema
    system_prompt = DEFAULT_SYSTEM_PROMPT
    if args.system_prompt:
        system_prompt = Path(args.system_prompt).read_text()

    schema = SCHEMA_REFERENCE
    if args.schema:
        schema = Path(args.schema).read_text()

    # Validate-only mode
    if args.validate_only:
        passed, output = validate_config(args.validate_only, args.verbose)
        print(output)
        sys.exit(0 if passed else 1)

    # Require source
    if not args.source:
        parser.print_help()
        sys.exit(1)

    source = Path(args.source)
    if not source.exists():
        print(f"❌ Source file not found: {source}")
        sys.exit(1)

    slug = args.slug or source.stem
    output_dir = args.output_dir or f"output/{slug}"

    if args.dry_run:
        print(f"🏜️  DRY RUN")
        print(f"  Source: {source}")
        print(f"  Slug: {slug}")
        print(f"  Output: {output_dir}")
        print(f"  Model: {args.model}")
        print(f"  API: {args.api_base}")
        sys.exit(0)

    success, msg = generate_single(
        str(source), slug, output_dir,
        args.model, args.api_base, api_key,
        args.temperature, args.max_retries,
        system_prompt, schema,
        args.force, args.verbose, args.suffix,
    )

    print(f"\n{'='*60}")
    icon = "✅" if success else "❌"
    print(f"{icon} {slug}: {msg}")
    print(f"{'='*60}")

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
