"""Build chord-sequence datasets from the JazzStandards JSON collection.

The JSON is the iReal Pro-derived dataset from
https://github.com/mikeoliphant/JazzStandards. Each standard is flattened into the
same token format used by the existing wjazzd pipeline:

    <START> <A> 0:maj7 9:dom7 <BAR> ... <END>

Roots are pitch classes relative to the major tonic (0 = C) and qualities are
collapsed by ``simplify_quality`` so both datasets share one vocabulary.

Outputs:
    jazz_standards.csv   parsed JazzStandards rows
    combined_chords.csv  JazzStandards + existing chords.csv (if present)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

DEFAULT_JSON = Path("data/JazzStandards.json")
SOURCE_URL = (
    "https://raw.githubusercontent.com/mikeoliphant/JazzStandards/main/JazzStandards.json"
)

NOTE_TO_NUM = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10,
    "Bb": 10, "B": 11, "Cb": 11,
}

# Krumhansl-Schmuckler key profiles, used only when a standard has no "Key".
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def simplify_quality(q: str) -> str:
    """Collapse an iReal/wjazzd quality into a shared vocabulary that keeps colour.

    The label is a family plus the tension that matters functionally, e.g.
    ``7b9`` and ``7b9#5`` both become ``dom7b9``. This is deliberately richer
    than the old 12-label map but still small enough to learn from ~1.7k songs.
    """
    q = q.strip()
    q = q.replace("\u0394", "maj").replace("^", "maj")

    if not q or q in {"maj", "M", "ma"}:
        return "maj"
    if q.startswith(("aug", "+", "maug")):
        return "aug"
    if q.startswith(("maj", "M", "ma")):
        if q.startswith(("maj6", "M6", "ma6")):
            return "maj6"
        if "#11" in q:
            return "maj7#11"
        if re.search(r"9|13", q):
            return "maj9"
        if "7" in q:
            return "maj7"
        return "maj"
    if q.startswith("add"):
        return "maj"
    if q.startswith("6"):
        return "maj6"
    if q.startswith(("m7b5", "min7b5", "m7-5", "-7b5", "\u00f8")):
        return "min7b5"
    if q.startswith(("m/maj", "mMaj", "min/maj", "minmaj")):
        return "minMaj7"
    if q.startswith(("m6", "min6", "m69", "m6/9", "mb6")):
        return "min6"
    if q.startswith(("m", "min", "-")):
        if re.match(r"^(m|min|-)11", q):
            return "min11"
        if re.match(r"^(m|min|-)9", q):
            return "min9"
        if re.match(r"^(m|min|-)13", q):
            return "min9"
        if re.match(r"^(m|min|-)7", q):
            return "min7"
        return "min"
    if q.startswith(("dim", "o", "0")):
        return "dim7"
    if q.startswith("sus"):
        return "sus"
    if "alt" in q:
        return "dom7alt"
    if q[0].isdigit():
        if "sus" in q:
            return "dom7sus"
        if "alt" in q or "b13" in q:
            return "dom7alt"
        if "b9" in q:
            return "dom7b9"
        if "#9" in q:
            return "dom7#9"
        if "#11" in q or "b5" in q:
            return "dom7#11"
        if "#5" in q:
            return "dom7#5"
        if q.startswith("13"):
            return "dom13"
        if q.startswith("9"):
            return "dom9"
        return "dom7"
    return "other"


def note_to_num(note: str) -> int:
    return NOTE_TO_NUM[note]


def key_to_tonic(key: str | None) -> int | None:
    """Return the major-scale tonic for an iReal key such as 'F' or 'Cmin'."""
    if not key:
        return None
    match = re.match(r"^([A-G][b#]?)(.*)$", key.strip())
    if match is None:
        return None
    root, mode = match.groups()
    if root not in NOTE_TO_NUM:
        return None
    root_num = NOTE_TO_NUM[root]
    if mode.lower().startswith("min") or mode == "m":
        return (root_num + 3) % 12
    return root_num


def _correlation(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def quality_family(quality: str) -> str:
    if quality in {"maj", "maj6", "maj7", "maj9", "maj7#11"}:
        return "maj"
    if quality in {"min7b5", "dim7"}:
        return "dim"
    if quality in {
        "dom7", "dom9", "dom13", "dom7b9", "dom7#9", "dom7#11",
        "dom7#5", "dom7alt", "dom7sus", "sus",
    }:
        return "dom"
    if quality.startswith("min"):
        return "min"
    if quality == "aug":
        return "aug"
    return "other"


def _profile_tonic(absolute_roots: list[int]) -> int:
    hist = [0.0] * 12
    for root in absolute_roots:
        hist[root] += 1.0

    best_tonic, best_score = 0, float("-inf")
    for tonic in range(12):
        for profile, is_minor in ((MAJOR_PROFILE, False), (MINOR_PROFILE, True)):
            rotated = [profile[(pc - tonic) % 12] for pc in range(12)]
            score = _correlation(hist, rotated)
            if score > best_score:
                best_score = score
                best_tonic = (tonic + 3) % 12 if is_minor else tonic
    return best_tonic


def infer_tonic(chords: list[tuple[int | None, str]]) -> int:
    """Infer a major tonic, using cadence cues before falling back to a profile.

    Many iReal charts omit ``Key``. Opening tonic chords and ii-V / V-I
    resolutions are strong signals; the Krumhansl profile breaks ties for
    through-composed or ambiguous openings.
    """
    known = [(root, quality) for root, quality in chords if root is not None]
    if not known:
        return 0

    first_root, first_quality = known[0]
    last_root, last_quality = known[-1]
    first_family = quality_family(first_quality)
    last_family = quality_family(last_quality)

    if first_family == "maj":
        return first_root

    if len(known) >= 2:
        second_root, second_quality = known[1]
        second_family = quality_family(second_quality)
        # ii-V in major: tonic is a fourth above the V chord.
        if first_family == "min" and second_family == "dom" and second_root == (first_root + 5) % 12:
            return (second_root + 5) % 12
        # ii-V in minor: return the relative major of the minor tonic.
        if first_family == "dim" and second_family == "dom" and second_root == (first_root + 5) % 12:
            return (second_root + 8) % 12
        # Opening V-I.
        if first_family == "dom" and second_family in {"maj", "min"} and second_root == (first_root + 5) % 12:
            return second_root

    if first_family == "min" and last_family == "maj":
        return last_root

    return _profile_tonic([root for root, _ in known])


def _strip_parentheses(symbol: str) -> str:
    # Keep minor-major notation such as Cm(maj7) instead of reducing it to Cm.
    symbol = re.sub(r"(m)\((maj|M)(\d*)\)", r"\1/\2\3", symbol)
    previous = None
    while previous != symbol:
        previous = symbol
        symbol = re.sub(r"\([^()]*\)", "", symbol)
    return symbol.strip()


def parse_chord_symbol(symbol: str) -> tuple[int | None, str] | None:
    """Parse one iReal chord symbol into (absolute root, simplified quality)."""
    symbol = _strip_parentheses(symbol.strip())
    if not symbol:
        return None
    if symbol.upper().startswith(("N.C", "NC")):
        return (None, "NC")

    match = re.match(r"^([A-G][b#]?)(.*)$", symbol)
    if match is None:
        return None
    root, quality = match.groups()
    if root not in NOTE_TO_NUM:
        return None

    # Remove a bass note, but not quality slashes such as m/maj7.
    quality = re.sub(r"/[A-G][b#]?$", "", quality)
    return (NOTE_TO_NUM[root], simplify_quality(quality))


def parse_bar(bar: str) -> list[tuple[int | None, str]]:
    specs = []
    for symbol in bar.split(","):
        parsed = parse_chord_symbol(symbol)
        if parsed is not None:
            specs.append(parsed)
    return specs


def normalize_label(label: str | None) -> str:
    label = (label or "A").strip().upper()
    label = re.sub(r"[^A-Z0-9]", "", label)
    # Intro/verse labels are rare; fold them into the normal section alphabet.
    if label in {"I", "V"}:
        return "A" if label == "I" else "B"
    return label or "A"


def parse_segment(segment: dict) -> list[list[tuple[int | None, str]]]:
    bars = []
    for bar in str(segment.get("Chords", "")).split("|"):
        specs = parse_bar(bar)
        if specs:
            bars.append(specs)
    return bars


def _build_tokens(
    sections: list[tuple[str, list[list[tuple[int | None, str]]], list[list[list[tuple[int | None, str]]]]]],
    choices: list[int],
    tonic: int,
) -> list[str]:
    tokens = ["<START>"]
    for (label, main_bars, ending_bars), choice in zip(sections, choices):
        tokens.append(f"<{label}>")
        bars = main_bars + (ending_bars[choice] if ending_bars else [])
        for specs in bars:
            for root, quality in specs:
                if root is None:
                    tokens.append("<NC>")
                else:
                    tokens.append(f"{(root - tonic) % 12}:{quality}")
            tokens.append("<BAR>")
    tokens.append("<END>")
    return tokens


def parse_song_variants(song: dict) -> tuple[list[list[str]], int] | None:
    """Flatten one standard, yielding the base chart plus alternate-ending variants."""
    sections: list[
        tuple[str, list[list[tuple[int | None, str]]], list[list[list[tuple[int | None, str]]]]]
    ] = []
    absolute_chords: list[tuple[int | None, str]] = []

    for section in song.get("Sections", []):
        main_bars = parse_segment(section.get("MainSegment") or {})
        ending_bars = [parse_segment(ending) for ending in (section.get("Endings") or [])]
        base_bars = main_bars + (ending_bars[0] if ending_bars else [])
        if not base_bars:
            continue
        sections.append((normalize_label(section.get("Label")), main_bars, ending_bars))
        absolute_chords.extend(spec for specs in base_bars for spec in specs)

    if not sections:
        return None

    tonic = key_to_tonic(song.get("Key"))
    if tonic is None:
        tonic = infer_tonic(absolute_chords)

    base_choices = [0] * len(sections)
    variants = [_build_tokens(sections, base_choices, tonic)]

    # Alternate endings are separate cadence examples; keep one variant per
    # alternate section ending rather than exploding all combinations.
    for index, (_, _, ending_bars) in enumerate(sections):
        for alternate in range(1, len(ending_bars)):
            choices = list(base_choices)
            choices[index] = alternate
            variants.append(_build_tokens(sections, choices, tonic))

    return variants, tonic


def load_json(path: Path, download: bool) -> list[dict]:
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{path} not found. Re-run with --download to fetch it from {SOURCE_URL}."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {SOURCE_URL} -> {path}")
        urllib.request.urlretrieve(SOURCE_URL, path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _sequence_length(raw: object) -> int:
    try:
        return len(ast.literal_eval(raw))
    except (ValueError, SyntaxError, TypeError):
        return 0


def _normalize_sequence(raw: object) -> object:
    try:
        tokens = ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError):
        return raw
    tokens = ["<A>" if token == "<I>" else token for token in tokens]
    return str(tokens)


def build_jazz_frame(standards: list[dict]) -> pd.DataFrame:
    rows = []
    for index, song in enumerate(standards):
        parsed = parse_song_variants(song)
        if parsed is None:
            continue
        variants, tonic = parsed
        for variant_index, tokens in enumerate(variants):
            if len(tokens) < 8:  # at least two bars plus structure
                continue
            rows.append(
                {
                    "source": "jazzstandards",
                    "id": index,
                    "group": f"jazzstandards:{index}",
                    "variant": variant_index,
                    "title": song.get("Title", ""),
                    "composer": song.get("Composer", ""),
                    "style": song.get("Rhythm", ""),
                    "tempo": "",
                    "time_signature": song.get("TimeSignature", ""),
                    "key": song.get("Key", ""),
                    "tonic": tonic,
                    "standard_chords": str(tokens),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("No usable JazzStandards sequences were parsed.")
    return frame.drop_duplicates(subset="standard_chords").reset_index(drop=True)


def load_existing_frame(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "standard_chords" not in frame.columns:
        return None

    ids = frame["melid"] if "melid" in frame.columns else pd.Series(range(len(frame)))
    chords = frame["standard_chords"].map(_normalize_sequence)
    out = pd.DataFrame(
        {
            "source": "wjazzd",
            "id": ids,
            "group": "wjazzd:" + ids.astype(str),
            "variant": 0,
            "title": "",
            "composer": "",
            "style": frame["style"] if "style" in frame.columns else "",
            "tempo": frame["tempoclass"] if "tempoclass" in frame.columns else "",
            "time_signature": "4/4",
            "key": "",
            "tonic": pd.NA,
            "standard_chords": chords,
        }
    )
    mask = out["standard_chords"].map(lambda raw: _sequence_length(raw) >= 8)
    return out[mask].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--download", action="store_true", help="fetch the JSON if missing")
    parser.add_argument("--existing", type=Path, default=Path("chords.csv"))
    parser.add_argument("--jazz-csv", type=Path, default=Path("jazz_standards.csv"))
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_chords.csv"))
    parser.add_argument("--no-combine", action="store_true", help="skip combining with chords.csv")
    args = parser.parse_args()

    standards = load_json(args.json, args.download)
    jazz = build_jazz_frame(standards)
    jazz.to_csv(args.jazz_csv, index=False)
    print(f"Parsed {len(jazz)} unique JazzStandards sequences -> {args.jazz_csv}")

    if args.no_combine:
        return

    existing = load_existing_frame(args.existing)
    frames = [jazz] if existing is None else [existing, jazz]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset="standard_chords", keep="first")
    combined.to_csv(args.combined_csv, index=False)

    counts = combined["source"].value_counts().to_dict()
    print(
        f"Combined dataset: {len(combined)} unique sequences "
        f"({', '.join(f'{k}={v}' for k, v in counts.items())}) -> {args.combined_csv}"
    )


if __name__ == "__main__":
    main()
