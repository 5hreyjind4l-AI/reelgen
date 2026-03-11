# reelgen

Turn any text into a 50-60 second vertical reel using AI.

Two scripts, zero magic:

1. **`generate_config.py`** — Feed it text (essay, article, script), get a detailed JSON production config via any OpenAI-compatible LLM API
2. **`generate_reel.py`** — Feed it the config, get video clips from the [Grok Imagine Video API](https://docs.x.ai/docs/guides/video-generation), stitched into a final reel with ffmpeg

## How It Works

```
text file → LLM → reel-config.json → video API → clip1.mp4...clip8.mp4 → ffmpeg → reel.mp4
```

The config JSON is the key artifact. It contains:
- Deep analysis of the source content (thesis, emotional arc, key beats)
- Creative strategy with 3+ approaches evaluated and one chosen
- 4-act story arc (setup → flip → your_life → landing)
- Per-clip specs: narration text with word-level timing, visual direction, detailed video API prompts (1500-3500 chars each), sound design, subtitles, transitions
- Self-validation checks

Every field has a `_reasoning` entry with minimum character counts, forcing the LLM to think before generating.

## Quick Start

### Prerequisites

```bash
pip install requests
# For video stitching:
sudo apt install ffmpeg
```

### Step 1: Generate Config

```bash
# Using OpenAI
export OPENAI_API_KEY=sk-...
python3 generate_config.py essay.md --model gpt-4o

# Using any OpenAI-compatible API (local proxy, Anthropic, etc.)
python3 generate_config.py essay.md \
  --api-base http://localhost:8787/v1 \
  --model claude-opus-4.6

# Custom output location
python3 generate_config.py essay.md --output-dir my-reel/

# Compare models on the same input
python3 generate_config.py essay.md --model gpt-4o --suffix gpt4o
python3 generate_config.py essay.md --model claude-opus-4.6 --suffix opus
```

Output: `output/<slug>/reel-config.json` (~60-120KB of structured JSON)

### Step 2: Generate Video

```bash
export XAI_API_KEY=xai-...
python3 generate_reel.py output/<slug>/reel-config.json
```

Output: `output/<slug>/<slug>-reel.mp4`

### Validate Without Generating

```bash
# Validate a config without calling any video API
python3 generate_reel.py output/<slug>/reel-config.json --dry-run

# Or via the config generator
python3 generate_config.py --validate-only output/<slug>/reel-config.json
```

## Config Generator Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `gpt-4o` | Any model your API serves |
| `--api-base` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `--api-key` | `$OPENAI_API_KEY` | API key |
| `--output-dir` | `output/<slug>/` | Where to write the config |
| `--slug` | filename stem | Override the content slug |
| `--force` | off | Overwrite existing config |
| `--suffix` | none | Filename suffix (e.g., `--suffix v2` → `reel-config-v2.json`) |
| `--max-retries` | `2` | Auto-fix attempts on validation failure |
| `--temperature` | `0.7` | Sampling temperature |
| `--system-prompt` | built-in | Custom system prompt file |
| `--schema` | built-in | Custom JSON schema file |
| `--validate-only` | — | Just validate an existing config |
| `--dry-run` | off | Show what would happen |
| `--verbose` | off | Full prompt/reasoning output |

## Reel Generator Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dry-run` | off | Validate only, no API calls |
| `--skip-generation` | off | Skip video API, just stitch existing clips |
| `--output-dir` | from config | Override output directory |
| `--verbose` | off | Print all reasoning fields |

## Self-Healing Validation

The config generator runs `generate_reel.py --dry-run` after each generation attempt. If validation fails, it feeds the errors back to the LLM for automatic correction (up to `--max-retries` times, with decreasing temperature).

Validation checks:
- All `_reasoning` fields meet minimum character counts
- Prompt text within 1500-3500 char range (hard limit 3900 with narration injection)
- `character_count` matches actual `len(prompt_text)` within 10
- `word_count` matches actual narration words within 3
- Total duration 50-60s, per-clip 5-15s
- Sequential clip numbers, coherent transitions
- Cross-clip narration rate (1.5-3.5 words/sec)
- Brand color hex validation
- Act coverage (setup + landing minimum)

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  Source Text │────▶│ generate_    │────▶│ reel-config  │
│  (.md/.txt)  │     │ config.py    │     │ .json        │
└─────────────┘     └──────────────┘     └──────┬───────┘
                          │                      │
                    ┌─────▼──────┐         ┌─────▼───────┐
                    │ LLM API    │         │ generate_   │
                    │ (streaming)│         │ reel.py     │
                    └────────────┘         └──────┬──────┘
                                                  │
                                           ┌──────▼──────┐
                                           │ Video API   │
                                           │ (parallel)  │
                                           └──────┬──────┘
                                                  │
                                           ┌──────▼──────┐
                                           │ ffmpeg      │
                                           │ stitch      │
                                           └──────┬──────┘
                                                  │
                                           ┌──────▼──────┐
                                           │ final.mp4   │
                                           └─────────────┘
```

## Model Recommendations

Tested on the same input (survivorship bias essay, ~20K chars):

| Model | Config Size | Duration | Words/sec | Validation |
|-------|-------------|----------|-----------|------------|
| Claude Opus 4.6 | 81KB | 58s ✅ | 3.1 ✅ | Pass (attempt 3) |
| GPT-5.1 | 124KB | 63s ⚠️ | 5.8 ❌ | Pass* |
| Gemini 2.5 Pro | 79KB | 60s ✅ | 3.4 ✅ | Pass (attempt 2) |
| Claude Sonnet 4.6 | 91KB | 58s ✅ | 4.1 ⚠️ | Pass (attempt 1) |

*GPT-5.1 tends to be verbose — it generates more narration than fits the time budget.

Best overall: **Claude Opus 4.6** or **Gemini 2.5 Pro** for constraint adherence.

## Customization

### Custom System Prompt

Write your own creative direction:

```bash
python3 generate_config.py essay.md --system-prompt my-style.txt
```

Your prompt must include `{schema}` where the JSON schema should be injected.

### Custom Schema

Modify the JSON structure for your use case:

```bash
python3 generate_config.py essay.md --schema my-schema.json
```

## License

MIT
