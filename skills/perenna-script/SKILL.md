---
name: perenna-script
description: Convert novels, EPUBs, PDFs, interview notes, or scripts into voice-directed `.voice.md` files for Perenna local TTS narration, then verify and render them cleanly.
---

# Perenna Script Director

Turn raw documents (novels, EPUBs, PDFs, essays, interview prep, voiceover scripts) into clean, voice-directed `.voice.md` scripts for [Perenna](https://github.com/prince-sernine/Perenna).

## Core Rules

1. **Preserve the source text faithfully.** Do not summarize, paraphrase, censor, or drop paragraphs unless the user asks you to trim non-spoken notes with `<!-- skip -->` / `<!-- /skip -->`.
2. **Extract first for PDFs and EPUBs.** Run `perenna extract <input> -o <stem>.voice.md` before editing so Perenna strips repeated PDF headers/footers, page numbers, and EPUB boilerplate automatically.
3. **Keep cues sparse and intentional.** Define character/role personas once in YAML frontmatter `cast:`, then tag speaker changes or emotional shifts with invisible HTML comments (`<!-- voice: ... | mood: ... -->`). Do not clutter every sentence with redundant tags.
4. **Stay on Kokoro by default.** Kokoro-82M (with `flow: true`) handles entire books, moods, inline `[mood:]` pivots, and phoneme-space `==stress==` fast on CPU or GPU. Reserve `<!-- engine: qwen -->` strictly for select passages needing freeform English prompt direction or non-English lines on machines with Qwen3-TTS installed (Perenna falls back cleanly to Kokoro if Qwen is absent).

## Workflow

### 1. Inspect or Extract Source

For `.pdf` or `.epub` inputs:

```bash
perenna extract input.epub -o input.voice.md --mode narrator
```

For `.md` or `.txt` inputs, copy or edit into `<stem>.voice.md`.

### 2. Design the Frontmatter Cast & Pronunciation Table

Add a YAML frontmatter block at the top of `<stem>.voice.md`:

```yaml
---
title: "Chapter 1 - The Quiet Relay"
mode: narrator
flow: true
speed: 1.0
cast:
  narrator: af_heart
  detective: am_onyx@0.28*af_heart
  archivist: bf_emma
  fixer: am_michael@0.4*af_heart
  rival: bm_george@0.35*bf_emma+0.12*af_heart
pronounce:
  Sernine: Sairneen
  Margiela: /mɑːɹdʒˈɛlə/
---
```

*(Tip for `pronounce:`: avoid hyphens inside phonetic respellings - `espeak-ng` puts a primary stress on every hyphenated chunk, so `Sairneen` flows better than `Sair-neen`. For tricky words, wrap exact Kokoro IPA in `/.../` like `Margiela: /mɑːɹdʒˈɛlə/` or write `[word](/IPA/)` inline. Written dates like `November 6, 1961`, decades (`1990s`), year ranges (`1984-2026`), and tech terms expand automatically.)*

Recommended Kokoro cast palette (`@` locks OG pitch register and vector norm via SLERP; use `@~` when intentionally pitch-shifting into a brand-new character voice):

| Archetype | Kokoro Spec | Why it works |
| --- | --- | --- |
| Warm lead narrator (US female) | `af_heart` | Grade A benchmark voice, natural long-form cadence |
| Warm storyteller (US female) | `af_bella` | Grade A-, grounded natural warmth without affectation |
| Deeper warm alto (US female) | `af_bella@~0.3*af_nicole` | Pitch-shifted lower Bella without breathiness |
| Crisp studio / British lead (UK female) | `bf_emma` | Grade B-, clean articulation for technical docs or sharp dialogue |
| Balanced US male lead | `am_michael@0.4*af_heart` | OG Michael pitch locked + clean Heart cadence |
| Deep noir / gritty baritone | `am_onyx@0.28*af_heart` | OG ~87 Hz Onyx grit preserved + smoother phrasing |
| Brand-new mid-gravel male | `am_onyx@~0.3*af_heart` | Pitch-shifted voice discovery (~112 Hz warm baritone) |
| Crisp British male / interviewer | `bm_george@0.35*bf_emma+0.12*af_heart` | Sharp British cadence with locked male pitch floor |
| Projected studio female | `af_heart@0.4*bf_emma` | Warm Heart timbre shaped with crisp British pacing |

### 3. Tag Speakers, Moods, Pauses, and Emphasis

Available Perenna directives:

- **Voice + mood shift:** `<!-- voice: detective | mood: deadpan -->`
- **Speed nudge (0.5 - 2.0):** `<!-- voice: narrator | mood: story | speed: 0.96 -->`
- **Inline mood, pitch & speed pivot:** `[mood: hushed | pitch: -0.45 | speed: 0.96] ... [/mood]` or standalone `[pitch: -1.0]` / `[speed: 1.05]` (`[-2.0, +2.0]` shifts Kokoro along its latent `log(F0)` axis without altering speaker timbre; scoped to current paragraph)
- **Reset back to default narrator:** `<!-- reset -->` (or `<!-- /mood -->` to clear only mood)
- **Skip non-spoken meta/notes:** wrap in `<!-- skip -->` ... `<!-- /skip -->`
- **Inline beat pause:** `[pause: 0.8s]` or `[pause: 400ms]` (for subtle sub-250ms intra-sentence beats, `--` maps directly to Kokoro's native em-dash token without splitting the sentence!)
- **Phrase stress & inline IPA:** `==key phrase==` (phoneme-space IPA emphasis inside one unbroken Kokoro pass; use sparingly, 0-2 per paragraph) and `[word](/IPA/)`

Built-in moods:

- `neutral` - unmodified base voice
- `story` - relaxed, warm narrative flow
- `grounded` - calm, assured explanation
- `curious` - engaged questioning lift
- `punchy` - tight, direct takeaways
- `deadpan` - dry, understated, deliberate
- `skeptical` - probing pushback
- `excited` - bright, lively forward energy
- `urgent` - tighter high-stakes pace
- `hushed` - softer, slower reflective aside

Example fiction dialogue formatting:

```markdown
## Chapter 1: Night Shift

<!-- voice: narrator | mood: story -->
Rain ticked against the server room skylight while the queue depth climbed past ten thousand.

<!-- voice: detective | mood: deadpan -->
"Tell me the replay worker is actually idempotent."

<!-- voice: archivist | mood: grounded -->
"It is. [pause: 0.5s] Every write keys on the ==exact event digest==."

<!-- voice: narrator | mood: story -->
He stared at the green graph for two full seconds before exhaling.
```

Example Q&A interview prep formatting:

```yaml
---
title: "Systems Interview Prep"
mode: qa
spoken_only: true
dynamic: true
chime: true
flow: true
---
```

Use `### 1. Question text?` for interviewer questions and `> Spoken answer` blockquotes for answers; coaching notes outside blockquotes are skipped automatically under `spoken_only: true`.

### 4. Verify Before Rendering

Always dry-run with `inspect` first to check chapters, cast resolution, moods, and runtime estimate:

```bash
perenna inspect input.voice.md --limit 30
```

### 5. Render & Monitor Cleanly (Agent-Friendly)

For short files, render directly:

```bash
perenna input.voice.md --json
```

For long books or background renders, launch in the background and inspect live progress without scraping terminal output:

```bash
perenna status --json
```

Or mirror live telemetry to a known path with `--status-file progress.json`.
