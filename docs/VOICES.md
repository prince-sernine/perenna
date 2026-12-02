# Perenna Voice Guide & Split-Half Grafting Reference

This guide documents every English Kokoro-82M voice with its upstream training grade (from `hexgrad/Kokoro-82M` `VOICES.md`), how Perenna's split-half `timbre@prosody` grafting lifts lower-tier voices, how to project styles onto `af_heart`, how zero-drag prosody-first moods work, and how Qwen3-TTS speakers compare.

## How Split-Half Grafting Works

Every Kokoro-82M v1.0 voice is a `(510, 1, 256)` `float32` StyleTTS2 style tensor split cleanly down the middle:

- **`[:128]` (Acoustic / Timbre half -> Decoder)**: controls *who* is speaking - vocal tract, gender, pitch register, and voice texture.
- **`[128:]` (Prosody half -> Predictor)**: controls *how* they speak - phrasing, rhythm, duration, clause flow, micro-pauses, and pitch contour (F0).

Because Kokoro-82M v1.0 has **zero Grade-A or Grade-B English male voices** (every male speaker tops out at `C+`), stock male voices often sound solid in tone color but flatter or stiffer in sentence rhythm than `af_heart` (Grade `A`) or `af_bella` (Grade `A-`).

Perenna's `@` operator locks **`100%` of the left-side timbre `[:128]`** and grafts only the **`[128:]` prosody half** from the right side. Both sides also support weighted `+` blends:

```text
am_michael@0.5*af_heart                    -> 100% Michael timbre | 50% Michael + 50% Heart prosody
am_michael@0.85*af_heart                   -> 100% Michael timbre | 15% Michael + 85% Heart prosody
am_michael@af_heart                        -> 100% Michael timbre | 100% Heart prosody
bm_george@0.35*bf_emma+0.2*af_heart        -> 100% George timbre  | 45% George + 35% Emma + 20% Heart prosody
0.6*am_fenrir+0.4*am_michael@0.5*af_heart  -> 60/40 Fenrir/Michael timbre | 50% base + 50% Heart prosody
```

> **Note on `--speed` vs graft weight**: the number after `@` (`0.28*`, `0.4*`) controls how much donor prosody is grafted along the spherical arc. `--speed` (`1.0` default) is completely separate and only adjusts speaking pace.

### What Grafting Fixes vs Its Honest Acoustic Ceiling

- **What grafting improves dramatically**: sentence rhythm, clause phrasing, natural breath timing, liaison smoothness, and reduced monotony on long background playback.
- **What grafting cannot fabricate**: raw decoder vocal-tract fidelity (`[:128]`) still comes strictly from the base speaker's own training data.
  - **C+ / C base voices** (`am_michael`, `am_fenrir`, `am_puck`, `bm_george`, `bm_fable`, `af_aoede`, `af_kore`, `af_sarah`) already have hours of clean timbre data, so grafting `af_heart` or `bf_emma` prosody lifts them to **B+ / A- perceived flow** - close to `af_heart` smoothness while staying unmistakably male or British.
  - **D / F+ base voices** (`am_adam`, `am_onyx`, `am_echo`, `am_liam`, `am_santa`, `bf_alice`, `bm_daniel`) were trained on minutes or noisier audio. Grafting significantly smooths their delivery (roughly **+1 to +1.5 grades in perceived flow**, e.g. `D -> C+/B-`), but will not turn an `F+` timbre into an `A`-tier speaker.
  - **Default Register-Lock (`@`) vs Pitch-Shift Voice Discovery (`@~` / `--shift-pitch`)**: because `[128:]` controls both phrasing cadence and absolute pitch (`log(F0)`), naive linear blending collapses vector norms by 24-35% and pulls deep baritones half an octave upward (`am_onyx` `87 Hz` -> `151 Hz`). By default, Perenna fits a scale-normalized per-row pitch-register axis across all 510 rows, decomposes `[128:]` into its 1-D register coordinate plus 127-D orthogonal cadence slice, and runs **orthogonal-slice SLERP** preserving BOTH exact OG pitch register AND exact base vector norm on every row (`am_onyx@0.28*af_heart` keeps ~87 Hz raw Onyx grit intact while smoothing phrasing). Whenever you *want* pitch registers to cross-pollinate and invent brand-new synthetic voices, use **`@~`** per voice (`am_onyx@~0.3*af_heart`, `af_bella@~0.3*af_nicole`) or pass **`--shift-pitch`** (`shift_pitch: true` in frontmatter) for full 128-D SLERP.
  - **Male + female timbre blending (`+`) vs prosody grafting (`@` / `@~`)**: crossing genders across `@` keeps `[:128]` 100% pure male or pure female AND preserves OG pitch register; crossing across `@~` intentionally shifts pitch register into new character voices. Mixing male + female on the `+` timbre side (`0.5*am_michael+0.5*af_heart`) blends vocal tracts into an androgynous voice; `perenna persona` and `perenna preview` warn gently if opposite genders exceed 25% on the `+` timbre side.
  - **Saving custom personas**: run `perenna persona` to mix, preview live on speakers, and save any custom combo as a short reusable name (stored in `~/.config/perenna/personas.yml`) so your scripts stay clean (`<!-- voice: noir_og -->`) instead of repeating raw weight expressions.

### Automatic `--flow` Grafting (ON by default, Character-Safe Register-Locked SLERP)

`--flow` and crisp `1.0x` pacing are **enabled by default** out of the box (pass `--no-flow` or set `flow: false` in YAML frontmatter whenever you want raw un-grafted stock Kokoro). Because `@` uses orthogonal-slice SLERP with zero norm collapse, conservative weights lift natural cadence cleanly without erasing distinctive character grit:

- Top-tier voices (`A`, `A-`, `B-`: `af_heart`, `af_bella`, `af_nicole`, `bf_emma`) stay untouched.
- `am_onyx` stays 100% raw by default (preserving its signature ~86 Hz sub-bass gravel; explicit `am_onyx@0.28*af_heart` or `am_onyx@~0.3*af_heart` still works anytime).
- Explicit `@`/`@~` grafts and `+` blends stay untouched.
- Distinctive character voices keep `>= 70%` of their own acoustic predictor: `am_santa` -> `@0.25*af_heart`, `bm_lewis` -> `@0.3*bf_emma`.
- Standard US male `C+` / `C` / `C-` voices get `@0.4*af_heart`; US male `D` / `F+` voices get `@0.45*af_heart`.
- Standard UK male `C` / `D` voices get `@0.35*bf_emma+0.12*af_heart`.
- US female `C+` / `C` / `C-` voices get `@0.42*af_heart`; US female `D` / `F+` voices get `@0.5*af_heart`.
- UK female `C` / `D` voices get `@0.35*bf_emma+0.15*af_heart`.
- Pass `--shift-pitch` to switch `--flow` onto `@~` and let donor pitch blend freely.

---

## Projecting Styles ONTO `af_heart` (and Top-Tier Voices)

`af_heart` (Grade `A`) and `af_bella` (Grade `A-`) do not need prosody grafting for raw fidelity, **but** `@` is a clean way to reshape their delivery style while locking `100%` of their flagship voice texture:

| Recipe | Shortcut | What It Does | Audition Command |
|---|---|---|---|
| `af_heart@0.4*bf_emma` | `female-studio` | Tightens Heart's warm expressiveness into clean, dry studio poise for technical notes | `perenna preview female-studio --play` |
| `af_heart@0.4*af_bella` | - | Smooths dramatic peaks for relaxed long-form audiobook listening | `perenna preview "af_heart@0.4*af_bella" --play` |
| `af_heart@0.35*af_nicole` | - | Softer, slower, intimate late-night speaker tone | `perenna preview "af_heart@0.35*af_nicole" --play` |
| `af_heart@0.4*am_fenrir` | - | Steadier, grounded, low-drama cadence on Heart's exact female voice | `perenna preview "af_heart@0.4*am_fenrir" --play` |
| `bf_emma@0.35*af_heart` | - | Adds subtle American warmth/flow to Emma's crisp British voice | `perenna preview "bf_emma@0.35*af_heart" --play` |
| `0.6*af_heart+0.4*af_bella@0.35*bf_emma` | - | Blended A/A- female timbre tightened with Emma's studio cadence | `perenna preview "0.6*af_heart+0.4*af_bella@0.35*bf_emma" --play` |

### High-Flow Male & Pitch-Shift Discovery Combos

| Recipe | Shortcut | What It Does | Audition Command |
|---|---|---|---|
| `am_onyx@0.28*af_heart` | - | OG ~87 Hz noir baritone locked + clean Heart cadence | `perenna preview "am_onyx@0.28*af_heart" --play` |
| `am_michael@0.4*af_heart` | `male-flow` | OG Michael pitch locked + natural Heart flow; best daily US male | `perenna preview male-flow --play` |
| `am_fenrir@0.4*af_heart` | `deep-flow` | Deeper resonant male with lifted cadence and locked low floor | `perenna preview deep-flow --play` |
| `bm_george@0.38*bf_emma` | `uk-male-flow` | Crisp British male with OG pitch locked + Grade B- Emma cadence | `perenna preview uk-male-flow --play` |
| `am_onyx@~0.3*af_heart` | - | Pitch-shift discovery: warmer ~112 Hz mid-gravel baritone | `perenna preview "am_onyx@~0.3*af_heart" --play` |
| `0.75*am_onyx+0.25*am_fenrir@~0.28*af_heart` | - | Custom dark male timbre blend + pitch-shifted brand-new voice | `perenna preview "0.75*am_onyx+0.25*am_fenrir@~0.28*af_heart" --play` |
| `af_bella@~0.3*af_nicole` | - | Pitch-shift discovery: deeper, warmer alto without breathiness | `perenna preview "af_bella@~0.3*af_nicole" --play` |

---

## Complete Kokoro-82M English Voice Grades & Post-Graft Guide (28 Voices)

Upstream baseline grades and training duration tiers come directly from `hexgrad/Kokoro-82M` `VOICES.md`. The right two columns show Perenna's character-safe register-locked `--flow` auto-graft recipe and realistic perceived flow ceiling after SLERP grafting.

### American Male (`am_*`, 9 voices)

| Voice | Upstream Grade | Training Data | `--flow` Auto-Graft (OG Pitch Locked) | Post-Graft Perceived Tier | Notes |
|---|---|---|---|---|---|
| `am_michael` | **C+** | Hours | `am_michael@0.4*af_heart` | **A- / B+** | Best all-around male narrator; OG ~116 Hz locked + natural Heart flow |
| `am_fenrir` | **C+** | Hours | `am_fenrir@0.4*af_heart` | **B+ / A-** | Deeper resonant male; stays grounded in low baritone range |
| `am_puck` | **C+** | Hours | `am_puck@0.4*af_heart` | **B+** | Brighter, energetic male voice |
| `am_echo` | **D** | Minutes | `am_echo@0.45*af_heart` | **C+ / B-** | Softer understated male; cadence smooths cleanly without pitch drift |
| `am_eric` | **D** | Minutes | `am_eric@0.45*af_heart` | **C+ / B-** | Forward-leaning male; cleaner phrasing after graft |
| `am_liam` | **D** | Minutes | `am_liam@0.45*af_heart` | **C+ / B-** | Relaxed casual male; noticeable rhythm upgrade |
| `am_onyx` | **D** | Minutes | *(untouched by default)* | **Raw ~86 Hz grit** | Signature sub-bass baritone; kept raw by `--flow`, responds sharply to moods & `[pitch:]` drops (or explicit `@` / `@~`) |
| `am_santa` | **D-** | Minutes | `am_santa@0.25*af_heart` | **C** | Theatrical character voice; niche use |
| `am_adam` | **F+** | Hours (noisy) | `am_adam@0.45*af_heart` | **C** | Better pacing after graft, but low-grade timbre caps ceiling |

### British Male (`bm_*`, 4 voices)

| Voice | Upstream Grade | Training Data | `--flow` Auto-Graft (OG Pitch Locked) | Post-Graft Perceived Tier | Notes |
|---|---|---|---|---|---|
| `bm_george` | **C** | Minutes | `bm_george@0.35*bf_emma+0.12*af_heart` | **B+** | Default interviewer; crisp UK cadence and locked male F0 |
| `bm_fable` | **C** | Minutes | `bm_fable@0.35*bf_emma+0.12*af_heart` | **B+** | Expressive British storyteller |
| `bm_lewis` | **D+** | Hours | `bm_lewis@0.3*bf_emma` | **B- / C+** | Deep formal British male (~91 Hz base, character-capped) |
| `bm_daniel` | **D** | Minutes | `bm_daniel@0.35*bf_emma+0.12*af_heart` | **C+ / B-** | Even, smooth British male |

### American Female (`af_*`, 11 voices)

| Voice | Upstream Grade | Training Data | `--flow` Auto-Graft | Post-Graft Perceived Tier | Notes |
|---|---|---|---|---|---|
| `af_heart` | **A** | Hours (flagship) | *(untouched)* | **A** | Gold-standard flow; see style-projection recipes above |
| `af_bella` | **A-** | Hours | *(untouched)* | **A-** | Warm storytelling flow; pairs well with `af_heart` (`0.6*af_heart+0.4*af_bella`) |
| `af_nicole` | **B-** | Hours (heavy) | *(untouched)* | **B-** | Soft, intimate delivery; also used as prosody donor for `hushed` mood |
| `af_aoede` | **C+** | Hours | `af_aoede@0.42*af_heart` | **A- / B+** | Melodic calm female; strong beneficiary of Heart prosody |
| `af_kore` | **C+** | Hours | `af_kore@0.42*af_heart` | **B+ / A-** | Assertive crisp female |
| `af_sarah` | **C+** | Hours | `af_sarah@0.42*af_heart` | **B+ / A-** | Friendly clear narrator |
| `af_alloy` | **C** | Minutes | `af_alloy@0.42*af_heart` | **B / B+** | Neutral clear voice |
| `af_nova` | **C** | Minutes | `af_nova@0.42*af_heart` | **B / B+** | Modern punchy delivery |
| `af_sky` | **C-** | Minutes | `af_sky@0.42*af_heart` | **B- / B** | Crisp agile voice |
| `af_jessica` | **D** | Minutes | `af_jessica@0.5*af_heart` | **C+ / B-** | Upbeat bright tone |
| `af_river` | **D** | Minutes | `af_river@0.5*af_heart` | **C+ / B-** | Smooth reflective tone |

### British Female (`bf_*`, 4 voices)

| Voice | Upstream Grade | Training Data | `--flow` Auto-Graft | Post-Graft Perceived Tier | Notes |
|---|---|---|---|---|---|
| `bf_emma` | **B-** | Hours | *(untouched)* | **B-** | Best UK voice; try `bf_emma@0.35*af_heart` for warmer phrasing |
| `bf_isabella` | **C** | Minutes | `bf_isabella@0.35*bf_emma+0.15*af_heart` | **B / B+** | Warm British female |
| `bf_alice` | **D** | Minutes | `bf_alice@0.35*bf_emma+0.15*af_heart` | **C+ / B-** | Sharp articulate UK female |
| `bf_lily` | **D** | Minutes | `bf_lily@0.35*bf_emma+0.15*af_heart` | **C+ / B-** | Light crisp UK female |

*(Kokoro v1.0 also includes 26 non-English voices in `voices-v1.0.bin` across Japanese `jf_`/`jm_`, Mandarin `zf_`/`zm_`, Spanish `ef_`/`em_`, French `ff_`, Hindi `hf_`/`hm_`, Italian `if_`/`im_`, and Portuguese `pf_`/`pm_`. Perenna infers Kokoro's language code automatically from the voice prefix.)*

---

## Semantic Voice Triggers & Role Shortcuts

Use these directly in `<!-- voice: ... -->`, `--voice`, `--q-voice`, `--a-voice`, or frontmatter `cast:`:

| Trigger | Kokoro Target (before `--flow`) | Qwen3-TTS Target | Vibe |
|---|---|---|---|
| `narrator` | `am_michael` *(auto-grafted with `--flow`)* | `Ryan` | Default steady narrator |
| `interviewer` / `q` | `bm_george` *(auto-grafted with `--flow`)* | `Aiden` | Default question voice |
| `candidate` / `a` | `am_michael` *(auto-grafted with `--flow`)* | `Ryan` | Default answer voice |
| `male` / `us-male` | `am_michael` | `Ryan` | US male |
| `female` / `us-female` | `af_heart` | `Serena` | US female (Grade A on Kokoro) |
| `uk-male` | `bm_george` | `Aiden` | British male |
| `uk-female` | `bf_emma` | `Vivian` | British female (Grade B- on Kokoro) |
| `deep-male` | `am_fenrir` | `Uncle_Fu` | Deeper resonant male |
| `warm-female` | `af_bella` | `Serena` | Warm storytelling female (Grade A- on Kokoro) |
| `crisp-female` | `af_sky` | `Vivian` | Crisp agile female |
| `male-flow` | `am_michael@0.4*af_heart` | `Ryan` | Register-locked OG Michael + Heart cadence |
| `deep-flow` | `am_fenrir@0.4*af_heart` | `Uncle_Fu` | Register-locked deep male + Heart cadence |
| `uk-male-flow` | `bm_george@0.38*bf_emma` | `Aiden` | Register-locked UK male + Emma cadence |
| `female-studio` | `af_heart@0.4*bf_emma` | `Vivian` | Register-locked Heart timbre + Emma studio poise |

---

## Prosody-First Moods (10 Moods Across Both Engines)

All 10 moods work identically in `<!-- mood: ... -->`, inline `[mood: ...]`, or `--mood` across both Kokoro and Qwen3-TTS:

- **On Qwen3-TTS**: expands into a natural-language `instruct` prompt.
- **On Kokoro-82M**: locks `[:128]` speaker timbre at `100%` and steers `[128:]` prosody via norm-preserving SLERP using **strictly Grade `A` / `A-` / `B-` / `C+` accent-matched donors** plus automatic secondary fallbacks (zero self-partner no-ops, zero `D`/`F+` drag, and zero British `en-gb` leaks onto US voices; UK voices automatically draw calm/dry poise from `bf_emma`). Calm/deep moods stay register-locked; expressive moods (`curious`, `excited`, `urgent`) unlock natural F0 contour lift so questions and urgent turns carry genuine inflection.
- **Pure untouched vector mode (`--no-blend`)**: if you want `100%` undiluted `af_heart` prosody (for example on `am_michael@af_heart`) with zero mood vector blending, pass `--no-blend` (or `blend_moods: false` in frontmatter) - moods will still apply speed, pause spacing, loudness shading, and Qwen `instruct`.

| Mood | Aliases | Male / Female US Donor (Fallback) | Weight | Register Lock | Speed | Pause Delta | Loudness |
|---|---|---|---|---|---|---|---|
| `neutral` | `plain`, `flat`, `off` | *(none)* | `0%` | Locked | `1.00x` | `0ms` | `0.0 dB` |
| `curious` | `probing`, `inquisitive`, `question` | `af_heart` (A) / `af_bella` (A-) (`af_heart`) | `32%` | Free F0 | `1.02x` | `0ms` | `+0.4 dB` |
| `grounded` | `calm`, `confident`, `steady` | `am_michael` (C+) / `af_heart` (A) (`af_aoede`) | `22%` | Locked | `0.99x` | `+20ms` | `0.0 dB` |
| `punchy` | `sharp`, `direct`, `crisp` | `am_puck` (C+) / `af_kore` (C+) (`af_bella`) | `28%` | Locked | `1.05x` | `-45ms` | `+0.7 dB` |
| `story` | `warm`, `conversational`, `narrative` | `af_bella` (A-) / `af_bella` (A-) (`af_heart`) | `30%` | Locked | `0.97x` | `+40ms` | `0.0 dB` |
| `deadpan` | `dry`, `understated` | `am_fenrir` (C+) / `af_aoede` (C+) (`af_kore`) | `26%` | Locked | `0.96x` | `+60ms` | `-0.3 dB` |
| `skeptical` | `pushback`, `tough`, `grilling` | `am_fenrir` (C+) / `af_kore` (C+) (`af_aoede`) | `28%` | Locked | `0.98x` | `+50ms` | `+0.2 dB` |
| `excited` | `enthusiastic`, `energetic`, `bright` | `am_puck` (C+) / `af_bella` (A-) (`af_heart`) | `34%` | Free F0 | `1.06x` | `-40ms` | `+0.9 dB` |
| `urgent` | `intense`, `high-stakes` | `am_puck` (C+) / `af_kore` (C+) (`af_heart`) | `30%` | Free F0 | `1.07x` | `-60ms` | `+0.8 dB` |
| `hushed` | `quiet`, `reflective`, `aside` | `af_nicole` (B-) / `af_nicole` (B-) (`af_aoede`) | `32%` | Locked | `0.95x` | `+80ms` | `-2.0 dB` |

---

## Qwen3-TTS 0.6B CustomVoice Speakers (9 Voices)

| Speaker | Native Language | Gender | English Delivery Notes |
|---|---|---|---|
| `Ryan` | Native English | Male | Default `candidate` / `male`; natural, grounded, rhythmic English |
| `Aiden` | Native American English | Male | Default `interviewer`; crisp, clear mid-range English |
| `Serena` | Chinese (`ZH -> EN`) | Female | Default `female`; warm, gentle cross-lingual English |
| `Vivian` | Chinese (`ZH -> EN`) | Female | Default `uk-female` / `crisp-female`; brighter, forthright cross-lingual English |
| `Dylan` | Chinese (`ZH -> EN`) | Male | Casual cross-lingual English |
| `Eric` | Chinese (`ZH -> EN`) | Male | Firm, energetic cross-lingual English |
| `Uncle_Fu` | Chinese (`ZH -> EN`) | Male | Deep baritone cross-lingual English |
| `Ono_Anna` | Japanese (`JA -> EN`) | Female | Light, expressive cross-lingual English |
| `Sohee` | Korean (`KO -> EN`) | Female | Warm, gentle cross-lingual English |

> **Automatic fallback on CPU-only hosts**: if a script uses inline `<!-- engine: qwen | voice: Ryan -->` on a machine without Qwen3-TTS installed, Perenna falls back cleanly to Kokoro and maps Qwen speaker names automatically (`Ryan -> am_michael`, `Aiden -> bm_george`, `Serena -> af_heart`, `Vivian -> bf_emma`, `Uncle_Fu -> am_fenrir`, `Dylan -> am_puck`, `Eric -> am_eric`, `Ono_Anna -> af_aoede`, `Sohee -> af_bella`, all auto-grafted when `--flow` is active).

---

## Custom Community Voicepacks (Zero-Pickle Safe Loader)

Drop any `(510, 1, 256)` or `(510, 256)` custom Kokoro voice tensor (for example, evolved with `kvoicewalk` or downloaded from HuggingFace) into `<PERENNA_CACHE_DIR>/kokoro/custom/`:

- Supported formats: `.npy`, `.npz`, and modern PyTorch zip `.pt` archives.
- Security model: Perenna loads `.npy`/`.npz` with `allow_pickle=False` and extracts raw float32/float16 byte storage directly from `.pt` zip entries without ever calling `pickle.load` (legacy non-zip pickle `.pt` files are rejected).
- Once dropped in `custom/`, reference the file by stem name anywhere - including in grafts like `my_voice@0.45*af_heart`.
