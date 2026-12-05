# AGENTS.md

Jazz chord-progression generator: an LSTM next-token model over chord sequences from
two sources:

- `chords.csv` — existing Weimar Jazz Database (`wjazzd.db`) sequences.
- `data/JazzStandards.json` — 1,382 iReal Pro-derived standards from
  [mikeoliphant/JazzStandards](https://github.com/mikeoliphant/JazzStandards)
  (source URL/hash in `data/README.md`).

Generation is **not** unconstrained sampling: a state machine enforces bar/form
grammar and a music-theory scorer reranks several candidates.

## Pipeline (run from repo root; defaults use relative paths)

```powershell
# Optional: regenerate the wjazzd portion (requires the gitignored wjazzd.db)
.\venv\Scripts\python.exe prepare_chord_data.py

# Parse JazzStandards (including alternate endings) and merge with chords.csv
.\venv\Scripts\python.exe prepare_jazz_standards.py

# Train on combined data (falls back to chords.csv if combined is absent)
.\venv\Scripts\python.exe train_model.py
.\venv\Scripts\python.exe train_model.py --data chords.csv --epochs 5 --checkpoint tmp.pt

# Generate a 32-bar progression; --analyze prints form, cadence and scores
.\venv\Scripts\python.exe generate_chords.py --bars 32 --candidates 8 --analyze
.\venv\Scripts\python.exe generate_chords.py --cadence backdoor --analyze
.\venv\Scripts\python.exe evaluate_generation.py --count 40
```

- `prepare_jazz_standards.py --download` re-fetches the JSON if `data/JazzStandards.json` is missing.
- Combination dedupes identical token sequences by `standard_chords`, keeping wjazzd rows first.
- `chords.csv`, `combined_chords.csv`, and `chord_lstm_checkpoint.pt` are committed artifacts; rerunning overwrites them.

## Dataset parser quirks

- iReal syntax: bars split on `|`, chords in a bar on `,`. Bass notes (`C/E`) are dropped, but quality slashes (`Cm/maj7`) are preserved.
- Parenthesized alternatives (`Dmaj7(Em7b5)`, `(C7)`) are removed. The base chart uses the first ending; each alternate ending becomes a separate training variant sharing a `group` id.
- 232 standards lack `Key`. `infer_tonic` uses opening tonic chords, ii–V / V–I cadences, then a Krumhansl profile; the original `Key` is trusted when present.
- Roots are semitones 0–11 relative to the **major** tonic; minor keys use their relative major, so the relative-minor tonic is degree `9`.
- Quality labels preserve colour: `maj`, `maj6`, `maj7`, `maj9`, `maj7#11`, `min`, `min6`, `min7`, `min9`, `min11`, `minMaj7`, `dom7`, `dom9`, `dom13`, `dom7b9`, `dom7#9`, `dom7#11`, `dom7#5`, `dom7alt`, `dom7sus`, `min7b5`, `dim7`, `sus`, `aug`. `generate_chords.QUALITY_DISPLAY` maps them to readable symbols.
- Intro/verse section labels are folded to `A`/`B`; sequences shorter than two bars are dropped.

## Architecture / invariants

- `ChordLSTM` is defined twice: in `train_model.py` and `generate_chords.py`. Any model change must be applied to both, or checkpoint loading fails.
- The checkpoint stores `tok2id`/`id2tok` and all hyperparameters. The vocabulary is rebuilt from the training CSV, so changing the data or parser invalidates the checkpoint and requires retraining.
- Train/validation is split by `group` (song), not by row, so alternate-ending variants cannot leak across the split.
- Default training: 100 epochs, patience 10, batch 32, Adam with weight decay, `ReduceLROnPlateau`, CPU-only.
- Default generation: 32 bars, 8- or 16-bar sections, 1–4 chords/bar, one tonic chord in the final bar, and 8 candidates reranked by harmony/transitions/cadence/structure. The penultimate bar is **not** masked; cadence families are soft preferences in the decoder and scorer. `--final-cadence free` disables the final-tonic mask; `--tonic minor` targets the relative minor (degree `9`) instead of the major tonic; `--bars` supports 12/16/32/64.
- Cadence families are standardized as `auto`, `ii-V-I`, `V-I`, `tritone-sub`, `backdoor`, `plagal`, `diminished`, `sus`, and `direct`. `--cadence <family>` biases the penultimate bar and selects matching candidates when the model produces any. `auto` keeps every idiomatic approach in play.
- Reranking min-max normalizes each component across the candidate pool before applying weights (default harmony 0.40, transitions 0.30, cadence 0.15, structure 0.15; override with `--weights`). This removes the per-chord-sum bias in the displayed 0–100 score.
- The section state machine replays already-seen labels or introduces the next unused letter, so forms come out as AABA/ABAC/ABAB-style rather than arbitrary label orders.
- `generate_chords.py` is random by default; pass `--seed N` for a reproducible progression. `evaluate_generation.py` fixes its own seeds so batch metrics are repeatable.
- Tokens: `<START>`, `<END>`, `<BAR>`, `<PAD>`, `<UNK>`, section markers (`<A>`, `<B>`, `<C>`, `<D>`), and `<root>:<quality>`. `format_bars` renders section labels as `[A]`.

## Environment

- Use the existing `venv` (Python 3.11.9, `torch 2.15.0+cpu`, CPU-only).
- `requirements.txt` is UTF-16LE and omits torch. Do not assume it fully reproduces the env.

## Verification

No test suite or CI. Smoke-test with a 1–2 epoch run to a temporary checkpoint, then
`generate_chords.py --checkpoint <tmp> --bars 32 --candidates 2 --analyze`.
`evaluate_generation.py` reports final-tonic rate, section validity, tension usage,
quality variety, recognized cadence rate, and the final cadence-family histogram;
`--cadence <family>` also reports how often the requested family was produced.
