<div align="center">

<img src="docs/img/banner.svg" alt="Perenna v1.0.1 First Mask - Local Document-to-MP3 Compiler by Sernine" width="860" />

<p>
  <a href="#hardware-benchmarks--guardrails"><img src="https://img.shields.io/badge/Windows-CPU%20%2B%20CUDA-0F2028?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iIzhEQkNGNiI+PHBhdGggZD0iTTAgMGgxMS4zNzd2MTEuMzcySDB6bTEyLjYyMyAwSDI0djExLjM3MkgxMi42MjN6TTAgMTIuNjIzaDExLjM3N1YyNEgwem0xMi42MjMgMEgyNFYyNEgxMi42MjN6Ii8+PC9zdmc+" alt="Windows" height="24" /></a>
  <a href="#hardware-benchmarks--guardrails"><img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%2F%20Intel-0F2028?style=flat-square&logo=apple&logoColor=8DBCF6" alt="macOS" height="24" /></a>
  <a href="#hardware-benchmarks--guardrails"><img src="https://img.shields.io/badge/Linux-CPU%20%2B%20CUDA-0F2028?style=flat-square&logo=linux&logoColor=8DBCF6" alt="Linux" height="24" /></a>
</p>
<p>
  <img src="https://img.shields.io/badge/v1.0.1-First%20Mask-0B1119?style=flat-square&labelColor=131C26&color=D9B675" alt="v1.0.1 First Mask" height="22" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-0B1119?style=flat-square&labelColor=131C26&color=86F65C&logo=python&logoColor=86F65C" alt="Python 3.11+" height="22" />
  <img src="https://img.shields.io/badge/Kokoro--82M-ONNX%20CPU%20%2F%20CUDA-0B1119?style=flat-square&labelColor=131C26&color=8DBCF6&logo=onnx&logoColor=8DBCF6" alt="Kokoro-82M ONNX" height="22" />
  <a href="#hardware-benchmarks--guardrails"><img src="https://img.shields.io/badge/CUDA-12.4x%20RT%20%7C%20~1%20GB%20RAM-0B1119?style=flat-square&labelColor=131C26&color=4CE08A" alt="CUDA 12.4x RT | ~1 GB RAM" height="22" /></a>
  <img src="https://img.shields.io/badge/Qwen3--TTS-0.6B%20Optional-0B1119?style=flat-square&labelColor=131C26&color=E8BA6F&logo=nvidia&logoColor=E8BA6F" alt="Qwen3-TTS Optional" height="22" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Source--Available-0B1119?style=flat-square&labelColor=131C26&color=5897E8" alt="Source-Available License" height="22" /></a>
</p>

</div>

Most local TTS tools hand you a single stiff voice droning through raw text, tripping over technical terms, and re-rendering a whole chapter when you fix one typo. **Perenna compiles documents into multi-voice, studio-mastered MP3s** - multiple casts inside one file, split-half SLERP voice grafting and voice invention (`+`, `@`, `@~`), continuous inline `[pitch:]` register shifts along Kokoro's latent F0 axis (zero vocoder pitch-shifter artifacts), custom personas mixed and auditioned live in a built-in playground, 10 moods with mid-sentence pivots, phoneme-space `==stress==`, custom pronunciation and `/IPA/` overrides, timed beats, clean `f32le` studio mastering, and **multi-threaded local synthesis** backed by a SHA-256 cache. 100% local. Zero cloud bills.

<a id="audio-demo"></a>

### Hear the Difference (Interactive A/B Studio + 3-Track Demo Deck)

- **Direct studio audio + instant mid-sentence A/B flip:** Launch the [**Interactive A/B Studio Player**](https://prince-sernine.github.io/perenna/) ([`docs/index.html`](docs/index.html)) to click-to-seek real waveforms and flip live (`A` / `B`) between raw stock Kokoro and Perenna Directed at the exact same phrase.
- **Or audition each track inline below:** three separate decks so you can compare them directly without scrubbing one long file.

**1. Raw Stock Kokoro (`am_onyx` on *Dermaphoria* by Craig Clevenger)** -- literally `kokoro.create(raw_text)`: zero Perenna moods, pauses, pitch drops, or mastering.

https://github.com/user-attachments/assets/5d9ad657-2e46-4720-a43b-b8c1989c7a18

**2. Same Raw Voice, Directed by Perenna (Zero Grafting)** -- exact same raw `am_onyx` voice (`--flow` preserves Onyx's ~86 Hz gravel untouched), transformed purely with moods (`urgent -> story -> grounded -> hushed`), continuous inline `[pitch: -0.3 -> -0.6 -> -1.1]` chest-voice drops, `[pause:]` beats, phoneme-space `==stress==`, and clean `f32le` mastering. Script: [`demo_dermaphoria.voice.md`](docs/examples/demo_dermaphoria.voice.md).

https://github.com/user-attachments/assets/d0fb1fe6-3002-4d22-93da-84d457a790a2

**3. Perenna Voice Lab: Invented Cast (`+`, `@`, `@~`) + Multi-Voice + Moods + `/IPA/`** -- two voices that do not exist in stock Kokoro (`0.7*am_onyx+0.3*am_michael@~0.25*af_heart` and smoky low-alto `0.5*af_kore+0.5*af_nicole@0.55*af_heart`), same-voice register drops on `"lulling"`, `"are you?"`, and `"Not anymore."`, inline `[lulling](/lˈʌlɪŋ/)`, and timed beats. Script: [`demo_multicast.voice.md`](docs/examples/demo_multicast.voice.md).

https://github.com/user-attachments/assets/70b0fb74-fa2a-4ce7-8454-6d9b8d358cd9

```text
$ perenna book.epub --preset novel
Perenna ━━━━━━━━━━━━━━━━░░░░░░ 180/250 [ 72%] | 12.4x CUDA | 60 cached | ETA 56s | Chapter 10: The Relay
Done -> book.mp3 (41m 18s, 14 chapters, 60/250 cached, 2m 38s)
```

---

## Quick Start

`ffmpeg` ships bundled via `imageio-ffmpeg` (nothing extra to wire on `PATH`), and Kokoro runs 100% on CPU out of the box across Windows, macOS, and Linux.

```bash
git clone https://github.com/prince-sernine/perenna.git
cd perenna
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e .

perenna doctor          # verify physical cores, GPU/CUDA, ffmpeg, disk
perenna setup kokoro    # download Kokoro-82M (~337 MB, runs on any CPU; --refresh to update)
perenna notes.md        # renders mastered, chaptered notes.mp3 right beside it
```

Running an NVIDIA GPU? Unlock ~7x faster Kokoro renders over CPU (12.4x RT steady-state in ~1 GB RAM on a 6 GB GTX 1060) or add optional Qwen3-TTS prompt direction:

```bash
perenna setup gpu       # guarded onnxruntime-gpu install (auto-restores CPU ORT on failure)
perenna setup qwen      # isolated .venv-qwen with Qwen3-TTS 0.6B CustomVoice
```

---

## Studio Narration, Not a Flat Read

### 1. Clean Studio Mastering & Pronunciation (ON by Default)

Raw neural TTS often runs uneven in loudness, leaves harsh clipping spikes, and stumbles over code jargon, dates, or proper nouns. Perenna fixes all of it cleanly without muddying the voice:

- **Presence-preserving `f32le` mastering chain:** Every render pipes native 32-bit float PCM through a clean `ffmpeg` chain before LAME encoding: `65 Hz` highpass (removes rumble while keeping deep ~87 Hz baritone fundamentals intact) -> light `1.6:1` glue above `-16 dBFS` (`makeup=1.08`, preserving quiet/loud mood contrast) -> `-0.72 dBFS` true-peak limiter (`level=disabled`), with 5ms click-free overlap crossfades on abutting clips and zero presence-scooping EQ. Pass `--raw-audio` (or `master: false` in frontmatter) for untouched PCM with normalization and limiting bypassed.
- **Single-pass tech normalizer + `pronounce:` + exact `/IPA/` overrides:** Stock phonemizers mangle `kubectl`, `PostgreSQL`, `gRPC`, `ONNX`, `PyPI`, `CUDA`, `$10M`, `v1.2.3`, `100ms`, `1990s`, `1984-2026`, and written dates like `November 6, 1961`. Perenna normalizes them automatically (`--no-normalize-tech` to bypass) and layers your own overrides from YAML frontmatter `pronounce:` on top of `~/.config/perenna/pronounce.yml`. Wrap any value in `/.../` (or write `[word](/IPA/)` inline) to inject exact Kokoro IPA straight past `espeak-ng`:
  ```yaml
  ---
  pronounce:
    Sernine: Sairneen
    Perenna: Pehrenuh
    Margiela: /mɑːɹdʒˈɛlə/
  ---
  ```
- **Phoneme-space `==stress==`, quoted-dialogue contrast & clean parsing:** On Kokoro, `==phrase==` reinforces primary IPA stress (`ˈ` + subtle vowel weight `ː`) inside a single unbroken ONNX call instead of chopping sentences into cold fragments. In narrator mode with `--dialogue-contrast` (`--preset novel`), multi-word `"quoted speech"` shifts subtly out of story cadence (`curious` or `punchy` on `!`) while single scare-quoted terms like `"cache"` stay inline and explicit `<!-- mood: ... -->` tags always win. Markdown tables narrate cleanly row by row, Q&A notes contrast interviewer vs candidate automatically even on one shared voice (`--dynamic` rotates answer moods, `--recall` inserts a 4s think pause after questions, `--chime` cues section switches), and PDFs/EPUBs drop repeated running headers, page numbers, nav boilerplate, and footnotes automatically.

### 2. Voice Lab & Persona Studio: Kokoro Vector Algebra + Optional Qwen Direction

Perenna does not force two different model families into one watered-down workflow. Each engine gets what its architecture was built for:

- **Kokoro-82M -> Split-Half SLERP Vector Algebra (`+`, `@`, `@~`, `[pitch:]`, Kokoro-only):** Every Kokoro voice is a `(510, 1, 256)` float32 tensor split down the middle: `[:128]` is **timbre** (vocal tract, gender, texture) and `[128:]` is **prosody** (cadence, rhythm, breath, pauses, and pitch contour). Naive linear blending (`LERP`) collapses `[128:]` vector norms by 24-35% whenever two voices sit far apart in style space, flattening delivery. Perenna uses **row-wise spherical interpolation (SLERP)** plus a scale-normalized per-row `log(F0)` pitch-register axis across all 510 rows, giving you four controls stock wrappers do not have:
  - **Upgrade OG voices with zero pitch drift (`@` and `--flow`, ON by default):** Stock Kokoro v1.0 has zero Grade-A or Grade-B English male voices (every male caps at `C+`), which is why stock wrappers leave male reads sounding stiff. Perenna locks `100%` of the speaker's `[:128]` vocal tract, decomposes `[128:]` into its 1-D pitch-register coordinate plus 127-D orthogonal cadence slice, and SLERPs only the 127-D orthogonal slice while preserving exact base norm on every row. `am_onyx` keeps 100% of its signature ~86 Hz raw gravel untouched by auto `--flow` (explicit `am_onyx@...` still works anytime), while `am_michael`, `bm_george`, `am_fenrir`, and `am_adam` auto-upgrade cleanly (`0.35-0.50`). Pass `--no-flow` for raw stock.
  - **Bend pitch to invent brand-new voices (`@~` or `--shift-pitch`):** Want to step outside Kokoro's 28 stock voices? Use `@~` per voice (`0.7*am_onyx+0.3*am_michael@~0.25*af_heart`, `af_bella@~0.3*af_nicole`) or pass `--shift-pitch` (`shift_pitch: true` in frontmatter). Unlocking the pitch axis runs full 128-D SLERP so vocal tract `[:128]` and donor register `[128:]` cross-pollinate into genuinely new synthetic voices -- and subsequent calm/deep moods stay locked to that invented voice's pitch so it never drifts into a different speaker mid-scene.
  - **Continuous inline `[pitch:]` register steering (`[-2.0, +2.0]`):** Drop a narrator's chest voice down mid-paragraph (`[mood: hushed | pitch: -1.1]`) or pull a subtle lower cadence on a punchline (`[pitch: -0.35]`) without touching DSP pitch-shifters or breaking speaker identity. Perenna nudges `[128:]` along the fitted `log(F0)` axis while preserving exact vector norm and `[:128]` timbre (and maps to natural-language register cues on Qwen3-TTS).
  - **Reshape top-tier voices without altering timbre:** Grade `A` / `A-` / `B-` voices (`af_heart`, `af_bella`, `bf_emma`) do not need rescue. Project `bf_emma`'s dry studio poise, `am_fenrir`'s grounded weight, or `af_nicole`'s late-night hush onto `af_heart` without altering Heart's `[:128]` vocal tract.
- **Qwen3-TTS 0.6B -> Optional Freeform Prompt & Multilingual Direction:** Kokoro handles moods, inline `[mood:]` pivots, phoneme stress, and prosody grafts at ~12x realtime on GPU. Reach for optional Qwen3-TTS when you want freeform English prompt direction (`<!-- tone: "dry, slightly amused, slower on the punchline" -->`) or non-English lines (Chinese, Japanese, Korean) on select passages.

#### Interactive Persona Studio (`perenna persona`)

Nobody wants to copy raw weight formulas into every chapter. Launch the built-in **Persona Studio** to blend timbres (`+`), upgrade OG cadence (`@`), bend pitch into new voices (`@~`), reload existing personas, tune default mood and speed, **audition live on your speakers in ~2 seconds**, and save the result as a clean named persona in `~/.config/perenna/personas.yml`:

```bash
# Launch the interactive mixer, live speaker previewer, and persona saver
perenna persona

# Save an OG-register upgrade or a pitch-shifted brand-new persona directly
perenna persona save noir_og "am_onyx@0.28*af_heart" --mood deadpan --speed 1.0 --qwen Uncle_Fu
perenna persona save alley_voice "0.75*am_onyx+0.25*am_fenrir@~0.28*af_heart" --mood grounded --speed 1.0
perenna persona test noir_og --text "My name is Daniel Fletcher. I was born November 6, 1961." --play
perenna persona list

# Use that persona cleanly anywhere
perenna script.voice.md --voice noir_og
```

You can also invent and audition any custom combo on the fly without saving:

```bash
perenna preview "am_onyx@0.28*af_heart" --text "OG 87 Hz grit locked, cleaner cadence." --play
perenna preview "am_onyx@~0.3*af_heart" --text "Pitch-bent voice discovery." --play
perenna voices --preview --all --play
```

- **Male + female mixing rules:** Crossing genders across `@` keeps `[:128]` 100% pure male or female AND locks OG pitch register; crossing across `@~` intentionally shifts pitch register into new vocal territory. Mixing male + female on the `+` timbre side blends vocal tracts into an androgynous voice - Perenna prints a heads-up instead of blocking you.
- **Upfront protection against voice typos:** Perenna validates every voice and saved persona **before chunk 1**. Explicit CLI flags (`--voice`, `preview`) fail immediately with fuzzy `"did you mean?"` suggestions; inline script tags (`<!-- voice: am_michale -->`) warn once with line number + suggestion and fall back cleanly to the default voice so a typo in Chapter 12 never kills a 30-minute render (pass `--strict-voices` if you want inline typos to fail hard too).

#### Voice Mixing & Discovery Handbook

Three rules of thumb cover 95% of what you will ever build:
- **Keep the OG voice, just clean up its cadence (`@`):** pick the speaker you want on the left, drop `0.25-0.45*af_heart` (US) or `0.35*bf_emma` (UK) on the right. Pitch and vector norm stay locked; phrasing upgrades cleanly.
- **Keep the grit, invent a brand-new voice (`+` + `@~`):** blend two same-gender timbres on the left (`0.75*am_onyx+0.25*am_fenrir`) and pitch-bend on the right (`@~0.25-0.35*af_heart` lifts dark baritone into warm mid-gravel; `af_bella@~0.3*af_nicole` drops bright female warmth into a deeper, warmer alto without breathiness).
- **Reshape a flagship voice (`A`/`A-` `@` donor):** put `af_heart` or `af_bella` on the left and project `bf_emma` (studio crisp), `am_fenrir` (steady low-drama), or `af_nicole` (intimate late-night) onto it.

| What You Want | Kokoro Expression (or Alias) | Operator Mode | Outcome |
| --- | --- | --- | --- |
| Gritty OG sub-bass baritone | `am_onyx@0.28*af_heart` | `@` OG lock | ~87 Hz Onyx gravel intact + smoother phrasing |
| Balanced US male lead | `am_michael@0.4*af_heart` (`male-flow`) | `@` OG lock | OG Michael pitch + clean long-form rhythm |
| Deep resonant narrator | `am_fenrir@0.4*af_heart` (`deep-flow`) | `@` OG lock | Low resonant male without monotone drag |
| Crisp British interviewer | `bm_george@0.35*bf_emma+0.12*af_heart` | `@` OG lock | Authentic UK cadence + locked male pitch floor |
| Brand-new smokey gritty male | `am_onyx@~0.3*af_heart` | `@~` Pitch shift | Warmer ~112 Hz mid-gravel baritone (not in stock) |
| Custom dark hybrid male | `0.75*am_onyx+0.25*am_fenrir@~0.28*af_heart` | `+` & `@~` | Blended dark timbre + custom shifted register |
| Warm lower alto female | `af_bella@~0.3*af_nicole` | `@~` Pitch shift | Bella warmth pitched lower without breathy affectation |
| Studio poise Heart | `af_heart@0.4*bf_emma` (`female-studio`) | `@` OG lock | Grade-A Heart texture tightened with Emma studio poise |
| Low-drama grounded Heart | `af_heart@0.35*am_fenrir` | `@` OG lock | Heart voice shaped with steady, flat-emotion pacing |
| Pure 100% Heart prosody | `am_michael@af_heart` + `--no-blend` | `@` OG lock | Full Heart cadence on Michael's exact voice, zero mood blend |

**10 Moods, Inline `[pitch:]` Drops & Clean Short-Tail `[pause:]` Handling** (`--mood`, `<!-- mood: ... -->`, or inline `[mood: hushed | pitch: -0.45 | speed: 0.96]` across both engines): `neutral`, `curious`, `grounded`, `punchy`, `story`, `deadpan`, `skeptical`, `excited`, `urgent`, `hushed`. On Kokoro, mood donors are strictly Grade `C+` or higher and **accent-matched** (US voices stay on US donors `af_heart`, `af_bella`, `af_nicole`, `af_aoede`, `af_kore`, `am_michael`, `am_puck`, `am_fenrir`; UK voices draw calm/dry poise from `bf_emma`), with automatic secondary fallbacks and duplicate-donor attenuation so no voice self-collides or double-stacks. Calm/deep moods stay register-locked even on invented `@~` voices, while expressive moods (`curious`, `excited`, `urgent`) unlock natural F0 contour lift so questions and urgent turns carry real inflection. Straight and curly double quotes strip cleanly before Kokoro phonemization (after `--dialogue-contrast`), explicit `[pause:]` beats compensate edge pads, and short quiet-mood tails cap gain so whispered closers (`"gone."`, `"Not anymore."`) land cleanly without artifacts.

**Zero-Pickle Custom Voices:** Drop any `(510, 1, 256)` `.npy`, `.npz`, or modern PyTorch zip `.pt` voicepack into `<PERENNA_CACHE_DIR>/kokoro/custom/` and reference it by stem anywhere (including grafts like `my_voice@0.4*af_heart`). Perenna loads `.npy`/`.npz` with `allow_pickle=False` and extracts raw tensor bytes directly from `.pt` zip entries without ever calling `pickle.load`. Full 28-voice grade breakdown and post-graft ceilings live in **[`docs/VOICES.md`](docs/VOICES.md)**.

### 3. Multi-Threaded Speed, SHA-256 Cache & Live Watch

- **Multi-threaded Kokoro synthesis (`--workers auto|N`) & low-RAM streaming:** Tiny renders and 1-paragraph `--watch` edits stay on `1` worker (zero extra startup or RAM). Batch renders (`>= 4` uncached CPU chunks; `>= 8` on CUDA GPUs with `>= 3.8 GB` live free VRAM) fan out across a cross-OS `ThreadPoolExecutor` (`2..4` physical-core CPU workers; `2` CUDA workers with slim cuDNN workspaces, disabled dynamic mem-pattern bloat, zero CUDA CPU busy-spinning, cached style/SLERP vectors, zero-copy pre-allocated `concat_smooth`, and chunk-streamed `ffmpeg` MP3 writes). Serialized `<1ms` phonemization and strict document-order assembly keep output deterministic and identical to single-worker renders.
- **SHA-256 Chunk Cache (`v9`):** Every chunk (`<= 320` chars, split cleanly around `Dr.`, `e.g.`, `v1.0`, and mid-sentence `...`) hashes `(schema, engine, model, voice, speed, pitch, tone, mood, blend_moods, shift_pitch, raw, language, stress_terms, text)`. Fix one paragraph and `--watch` rebuilds the MP3 in ~1-2s; untouched re-packs finish in ~0.4s.
- **Folders, Playlists & Lock Safety:** Watch entire directories (`perenna ./prep --recursive --watch`), export per-chapter MP3s plus an `.m3u` playlist (`--split`), and keep `--watch` running cleanly even if a Windows media player locks `notes.mp3` (atomic retry + clean fallback to `notes.latest.mp3`).

---

## Presets & Dramatized Books

Pass `--preset <name>` and override any flag on the CLI (`perenna presets` prints the built-in cheat sheet):

| Preset | Built For | Effective Defaults | One-Liner |
| --- | --- | --- | --- |
| `interview` | Running Q&A prep notes out loud | `qa`, `--spoken-only`, `--dynamic`, `--chime`, `--flow`, `1.0x` | `perenna prep.md --preset interview --watch` |
| `drill` | Active recall testing on speakers | Same as `interview` + `--recall` (4s pause after Q) | `perenna prep.md --preset drill` |
| `novel` | Long-form EPUBs, novels, fiction | `narrator`, `af_heart`, `story`, `--dialogue-contrast`, `0.98x` | `perenna book.epub --preset novel` |
| `voiceover` | Product demos, walkthroughs, scripts | `narrator`, `am_michael@0.4*af_heart`, `punchy`, `1.03x` | `perenna demo.md --preset voiceover` |
| `paper` | Technical PDFs, RFCs, whitepapers | `narrator`, `bf_emma`, `grounded`, tech normalizer ON, `0.99x` | `perenna paper.pdf --preset paper` |

### Turning Any Book, PDF, TXT, or Markdown into a Multi-Cast Audio Drama

Single-voice `--preset novel` already cleans EPUBs and contrasts quoted dialogue automatically. When you want full multi-character casting, custom fantasy/sci-fi pronunciations, and dramatic pacing:

1. **Extract a clean `.voice.md` skeleton** (works on `.epub`, `.pdf`, `.txt`, and plain `.md`; refuses to overwrite existing files without `--force`):
   ```bash
   perenna extract book.epub -o book.voice.md
   ```
2. **Run your AI coding agent directly against `book.voice.md`** using the portable skill bundled in **[`skills/perenna-script/SKILL.md`](skills/perenna-script/SKILL.md)**. The agent reads `book.voice.md` and adds `cast:`, `pronounce:`, speaker tags, pauses, and moods in place without summarizing or dropping prose.
3. **Inspect and render the formatted `book.voice.md`** into your final chaptered MP3:
   ```bash
   perenna inspect book.voice.md
   perenna book.voice.md
   ```

---

## How Perenna Stacks Up

| Feature | Perenna | Desktop GUI Converters | Self-Hosted Web Readers | Cloud TTS APIs |
| --- | --- | --- | --- | --- |
| Split-half SLERP `timbre@prosody` grafting | **Yes** (`@` OG lock, `@~` pitch shift, `--flow`) | Full-vector mix or stock Kokoro | Stock voices only | No |
| Multi-voice casts inside one file | **Yes** (invisible HTML comments) | No | Partial | Proprietary SSML |
| Custom persona mixer + playground | **Yes** (`perenna persona`, saved YAML) | Manual weight sliders | No | Paid voice cloning |
| Moods + `[pitch:]` drops + `[pause:]` + `/IPA/` | **Yes** (10 moods, latent F0 pitch, dict + IPA) | Rare | No | Limited |
| Multi-threaded local parallel synthesis | **Yes** (CPU 2-4w & CUDA 2w, deterministic) | Sequential | Sequential | Server-side |
| Studio mastering (`f32le`, true-peak limit) | **Yes** (ON by default, `--raw-audio` opt-out) | Rare | No | Varies |
| Edit 1 paragraph -> ~1s rebuild | **Yes** (SHA-256 cache + `--watch`) | Re-renders chapter | No | Per-char billing |
| Zero-pickle custom voicepacks | **Yes** (`.npy`/`.npz`/zip `.pt`) | No | No | N/A |

---

## Hardware, Benchmarks & Guardrails

<div align="center">
  <img src="docs/img/benchmarks.svg" alt="Kokoro Throughput and Memory Benchmark: Perenna v1.0.1 GPU 12.36x RT at ~1 GB RAM, Perenna CPU auto 2w 1.75x RT, Perenna CPU 1w tuned 1.58x RT, Stock Kokoro wrappers 1.48x RT, Qwen3-TTS GPU 0.15x RT" width="900" />
</div>

Stock Kokoro wrappers typically leave ONNX Runtime unpinned on CPU (`1.48x` RT on long passages, `1.27x` RT on shorter clips). Even locked to one worker, physical-core pinning, `ORT_ENABLE_ALL`, and disabling dynamic `mem_pattern` bloat push Perenna to **`1.58x` RT** on CPU; with auto multi-threading, a 4-core laptop hits **`1.75x` RT** (scaling up to 4 workers on 8+ core desktops and Apple Silicon). Add an optional CUDA GPU and an aging 6 GB GTX 1060 clears **`12.36x` RT steady-state** on 2-minute batches (**`13.09x` RT** on 5-minute batches; **`~9-11x` RT cold-to-MP3** including startup and `f32le` mastering; `8.4x` faster than stock CPU) while `v1.0.1` slim ORT CUDA tuning (`kSameAsRequested`, `HEURISTIC` cuDNN, zero busy-spinning, `3.8 GB` live free-VRAM 2-worker gate) cuts Peak Working Set **`-88.5%` (`8.9 GB -> ~1.0 GB` RAM)** and **`-71%` CPU overhead** with zero WDDM shared-RAM spill, all at full `fp32` fidelity with `--flow` SLERP grafting and studio mastering on.

Measured apples-to-apples on **Intel Core i5-8300H (4C/8T)** + **NVIDIA GTX 1060 6 GB (Pascal `sm_61`)** across a 2-minute (`126s`, 10-chunk) steady-state benchmark (`v1.0.1`):

| Backend / Mode | Steady-State Speed | 40-Min Doc (Steady) | 1-Para Edit (`--watch`) | Install |
| --- | --- | --- | --- | --- |
| **Perenna GPU (auto 2w)** | **12.36x RT** (`8.15x` 1w; `13.09x` on 5m) | **~3.2 min** (~3.7m cold) | ~1-2s | Optional (`perenna setup gpu`) |
| **Perenna CPU (auto 2w x 2t)** | **1.75x RT** (`+18%` to `+39%` vs stock) | **~22.9 min** | ~2-4s | **Default (100% CPU)** |
| **Perenna CPU (1w tuned)** | **1.58x RT** (pinned + `mem_pattern` off) | ~25.3 min | ~2-4s | `--workers 1` |
| **Stock Kokoro wrappers (CPU)** | 1.48x RT (`1.27x` on short clips) | ~27.0 min | ~2-4s | Unpinned ORT baseline |
| **Qwen3-TTS 0.6B GPU** (Pascal fp32) | 0.15x RT | ~4.4 hrs | ~12-18s (warm worker) | Optional (`perenna setup qwen`) |
| **Full SHA-256 cache hit** | Instant | **~0.4s** | **~0.4s** | Always on |

### When to Reach for Qwen3-TTS

- **Multi-threading belongs to Kokoro.** Kokoro-82M is ~310 MB, so 2-4 parallel workers on CPU or 2 on CUDA stay fast and light. Qwen3-TTS 0.6B is an autoregressive Speech-LLM that holds ~4.3-5.1 GB VRAM in `float32` on Pascal (or ~2.5 GB in `bfloat16` on Ampere+). Rather than spawning duplicate Qwen copies, Perenna keeps one persistent VRAM-resident worker with `torch.inference_mode()`, enables TF32 + **OOM-safe native GPU micro-batching** (`batch_size=2..3`, 1x VRAM) on `>= 8 GB` Ampere+ GPUs, and stays single-chunk on 6 GB Pascal.
- **Who should install Qwen?** NVIDIA GPU owners (RTX 30xx/40xx/50xx in `bfloat16`, or 6 GB+ Pascal/Turing in `float32`) who want freeform English prompt direction or non-English lines (Chinese, Japanese, Korean) on select passages. Drop `<!-- engine: qwen | voice: Ryan | tone: "quietly intense, slower on the last line" -->` on those passages while Kokoro handles the rest of the document at ~12x realtime on GPU.
- **CPU-only / macOS / AMD / Intel users:** Skip `setup qwen`. Kokoro CPU with `--flow` and multi-threaded workers is your daily driver, and any script with inline `<!-- engine: qwen -->` blocks falls back automatically to Kokoro (mapping Qwen speaker names cleanly, even on runtime errors) with a 1-line notice. Explicit CLI `--engine qwen` still fails loudly so scripts never silently switch engines.

### Cross-OS & GPU Guardrails

- **True physical-core detection everywhere:** Reads `sysctl -n hw.physicalcpu` on macOS (never halving Apple Silicon M1-M4 core counts), `/proc/cpuinfo` on Linux, and physical cores on Windows.
- **Zero false-positive NVIDIA probing:** `perenna doctor` and `perenna setup gpu|qwen` query `nvidia-smi` directly for compute capability, driver (`>= 525`), and VRAM so non-NVIDIA hosts stay cleanly on CPU.
- **Architecture-pinned CUDA + preload + safe rollback:** `setup gpu` picks `onnxruntime-gpu==1.26.0` + `cu12` wheels on Pascal..Ada (`sm_60..sm_90`) and latest + `cu13` wheels on Blackwell (`sm_120+`), verifies both CUDA runtime and cuDNN before skipping wheel installs, registers CUDA DLLs cleanly before ONNX Runtime initializes, and **automatically restores CPU `onnxruntime`** if pip fails mid-install so your CLI is never left broken.

---

## Agent & Background Telemetry

Interactive shells get an ANSI progress bar; background runners and AI agents get structured JSON without scraping terminals or dropping junk files beside MP3s:

```bash
perenna book.epub --preset novel --json              # NDJSON events on stdout
perenna status --json                                # inspect active/recent jobs from cache
perenna book.epub --status-file job.json --quiet     # optional explicit status file
```

---

## Markup & CLI Quick Reference

Cues live inside invisible HTML comments so `.md` files render cleanly in GitHub, Obsidian, and VS Code:

```markdown
---
title: "Systems Design Prep"
mode: qa
spoken_only: true
dynamic: true
chime: true
cast:
  interviewer: uk-male-flow
  candidate: noir_detective
  coach: female-studio
pronounce:
  BigQuery: big query
  Margiela: /mɑːɹdʒˈɛlə/
---

### 1. Why enforce idempotency on queue consumers?

<!-- voice: candidate | mood: grounded -->
Network retries happen. [pause: 0.8s] What holds up is ==at-least-once delivery== with idempotent state.

<!-- skip -->
Coaching note: keep under 45 seconds.
<!-- /skip -->

<!-- engine: qwen | voice: Ryan | mood: deadpan -->
> That single invariant saved us from three days of duplicate billing.
```

- **Pauses:** `[pause: 1.5s]` or `[pause: 400ms]` (edge-pad compensated; double quotes strip cleanly and short quiet-mood tails stay soft)
- **Inline mood, pitch & speed pivots:** `[mood: hushed | pitch: -0.45 | speed: 0.96] ... [/mood]` or standalone `[pitch: -1.0]` / `[speed: 1.05]` (scoped to the current paragraph; `[mood: reset]` returns to block defaults)
- **Stress & inline IPA:** `==phrase==` (phoneme-space IPA emphasis inside one unbroken Kokoro pass; explicit emphasis on Qwen) and `[word](/IPA/)` for exact inline phonetics
- **Skip / Reset:** `<!-- skip -->` ... `<!-- /skip -->` (fenced code blocks skip automatically), `<!-- reset -->`, `<!-- /mood -->`

| Group | Command | Purpose |
| --- | --- | --- |
| **Narrate** | `perenna <file\|dir> [flags]` | Render `.md`, `.txt`, `.pdf`, or `.epub` (shorthand for `render`) |
| | `perenna extract <file> [-o out.voice.md]` | Convert `.pdf`, `.epub`, `.txt`, or `.md` into an editable `.voice.md` (`--force` to overwrite) |
| | `perenna inspect <file>` | Dry-run chapters, voices, moods, voice validation warnings, and runtime estimate |
| | `perenna presets` | Print all 5 workflow presets and signature Kokoro grafts |
| **Voice Studio** | `perenna persona [lab\|list\|save\|test\|delete]` | Interactive Voice Persona Studio (mix timbres, graft prosody, audition live, save) |
| | `perenna voices [--all] [--preview]` | List voices, saved personas, and moods - or render chaptered audition reels |
| | `perenna preview <voice> [--mood] [--play]` | Audition any voice, saved persona, custom blend/graft, or mood live |
| **System & Agents** | `perenna doctor [--json]` | Inspect physical CPU cores, NVIDIA GPU/driver, ORT providers, CUDA, Qwen, ffmpeg, disk |
| | `perenna status [--json]` | Check live or recent background render jobs |
| | `perenna setup kokoro\|gpu\|qwen\|all` | Download/refresh Kokoro weights (`--refresh`), enable guarded CUDA GPU, or setup Qwen3-TTS |
| | `perenna cache [--clear]` | Inspect or wipe cached WAV chunks (keeps model weights) |

Key render flags: `--preset`, `--watch`, `--recursive`, `--workers`, `--spoken-only`, `--recall`, `--chime`, `--dynamic`, `--dialogue-contrast`, `--voice`, `--q-voice`, `--a-voice`, `--mood`, `--tone`, `--speed`, `--flow/--no-flow`, `--shift-pitch`, `--no-blend`, `--no-contrast`, `--raw-audio`, `--no-normalize-tech`, `--strict-voices`, `--split`, `--gpu`, `--cpu`, `--json`, `--status-file`, `--quiet`, `--no-cache`.

---

## Roadmap

- [ ] **PyPI & `uv tool` package** (`pip install perenna` / `uvx perenna`) for one-line installs without cloning.
- [ ] **Perenna MCP server** so AI agents (Antigravity, Claude Code, Codex) can extract books, cast personas, tag scripts, audition voices, and render MP3s in a single native tool loop.
- [ ] **Apple Silicon native MLX backend (`mlx-audio`)** for Metal-accelerated Kokoro synthesis on M-series Macs without ONNX CoreML dynamic-shape stalls.

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `PERENNA_CACHE_DIR` | Root cache for weights, SHA-256 WAV chunks, previews, and job status (default: `~/.cache/perenna`) |
| `PERENNA_KOKORO_MODEL` | Optional path to a custom or future Kokoro `.onnx` model (defaults to `<cache>/kokoro/kokoro-v1.0.onnx`) |
| `PERENNA_KOKORO_VOICES` | Optional path to a custom or future Kokoro `voices-*.bin` bundle |
| `PERENNA_QWEN_PYTHON` | Path to isolated Qwen3-TTS Python executable (auto-detects `.venv-qwen`) |
| `PERENNA_CUDA_LIB_DIR` | Optional override for CUDA 12 / cuDNN 9 shared-library search directories |
| `NO_COLOR` | Disable ANSI colors in the CLI skin and progress bar |

---

Licensed under the [Perenna Source-Available License](LICENSE) (free for personal, creator, and internal audio production; you own your generated MP3s; no cloning, republishing, or hosted SaaS wrappers). Built by **Sernine** (`@prince-sernine`).
