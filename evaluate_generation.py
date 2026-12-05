"""Batch-evaluate generated progressions on musical and structural metrics.

Usage:
    .\\venv\\Scripts\\python.exe evaluate_generation.py --count 40
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from generate_chords import (
    CADENCE_FAMILIES,
    CADENCE_FAMILY_PATTERNS,
    TENSION_QUALITIES,
    _is_tonic_in_mode,
    _parse_progression,
    generate_progression,
)


def evaluate(
    count: int,
    checkpoint: Path,
    bars: int,
    candidates: int,
    temperature: float,
    seed: int,
    show: int,
    tonic: str,
    cadence: str = "auto",
) -> None:
    final_tonic = 0
    valid_sections = 0
    has_tension = 0
    recognized_cadence = 0
    v_i_cadence = 0
    requested_hits = 0
    quality_counts: list[int] = []
    chord_counts: list[int] = []
    densities: list[float] = []
    scores: list[float] = []
    forms: Counter[str] = Counter()
    cadence_patterns: Counter[str] = Counter()
    shown = 0

    recognized = {
        "ii-V-I", "V-I", "tritone-sub-I", "backdoor-I",
        "plagal-I", "diminished-I", "sus-I", "ii-I",
    }

    for index in range(count):
        text, analysis = generate_progression(
            checkpoint,
            bars=bars,
            candidates=candidates,
            temperature=temperature,
            seed=seed + index * 100,
            tonic_mode=tonic,
            cadence_target=cadence,
            return_analysis=True,
        )
        tokens = analysis["tokens"]
        parsed_bars, sections = _parse_progression(tokens)
        chords = [chord for bar in parsed_bars for chord in bar]
        if not chords:
            continue

        final_root, final_quality = chords[-1]
        resolved = _is_tonic_in_mode(final_root, final_quality, tonic)
        if resolved:
            final_tonic += 1

        if (
            len(sections) >= 2
            and all(
                end - start >= 4 and (end - start) % 4 == 0
                for _, start, end in sections
            )
        ):
            valid_sections += 1

        if any(quality in TENSION_QUALITIES for _, quality in chords):
            has_tension += 1

        pattern = analysis.get("cadence_pattern", "?")
        cadence_patterns[pattern] += 1
        if pattern in recognized:
            recognized_cadence += 1
        if pattern in {"V-I", "ii-V-I"}:
            v_i_cadence += 1
        if cadence != "auto" and pattern in CADENCE_FAMILY_PATTERNS.get(
            cadence, set()
        ):
            requested_hits += 1

        quality_counts.append(len({quality for _, quality in chords}))
        chord_counts.append(len(set(chords)))
        densities.append(len(chords) / max(len(parsed_bars), 1))
        scores.append(analysis["total"])
        forms["".join(label.strip("<>") for label, _, _ in sections)] += 1

        if shown < show:
            print(f"\n--- sample {index + 1} ---")
            print(text)
            print(
                f"Form {'/'.join(label.strip('<>') for label, _, _ in sections)} | "
                f"cadence {analysis.get('cadence_pattern', '?')} | "
                f"score {analysis['total']:.1f}/100 | bars {analysis['bars']}"
            )
            shown += 1

    n = max(len(scores), 1)
    print(f"\nEvaluated {len(scores)} progressions")
    print(f"Final tonic:          {100 * final_tonic / n:5.1f}%")
    print(f"Valid 4-bar sections: {100 * valid_sections / n:5.1f}%")
    print(f"Uses tension chords:  {100 * has_tension / n:5.1f}%")
    print(f"Recognised cadence:   {100 * recognized_cadence / n:5.1f}%")
    print(f"Ends with V-I/ii-V-I: {100 * v_i_cadence / n:5.1f}%")
    if cadence != "auto":
        print(
            f"Matches --cadence {cadence}: "
            f"{100 * requested_hits / n:5.1f}%"
        )
    print(f"Avg distinct qualities: {sum(quality_counts) / n:4.1f}")
    print(f"Avg distinct chords:    {sum(chord_counts) / n:4.1f}")
    print(f"Avg chords per bar:     {sum(densities) / n:4.2f}")
    print(f"Avg rerank score:       {sum(scores) / n:6.1f}/100")
    print("Forms:", ", ".join(f"{form or '-'}={count}" for form, count in forms.most_common(8)))
    print(
        "Final cadences:",
        ", ".join(f"{name}={count}" for name, count in cadence_patterns.most_common(8)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("chord_lstm_checkpoint.pt"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--bars", type=int, default=32)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", type=int, default=2, help="print N sample progressions")
    parser.add_argument("--tonic", choices=["major", "minor"], default="major")
    parser.add_argument("--cadence", choices=CADENCE_FAMILIES, default="auto")
    args = parser.parse_args()

    evaluate(
        args.count,
        args.checkpoint,
        args.bars,
        args.candidates,
        args.temperature,
        args.seed,
        args.show,
        args.tonic,
        args.cadence,
    )


if __name__ == "__main__":
    main()
