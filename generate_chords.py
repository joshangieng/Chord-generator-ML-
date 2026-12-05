"""Generate harmonically and structurally constrained chord progressions.

The neural model proposes tokens; a deterministic state machine enforces bar
grammar, 8/16-bar sections and a final tonic arrival, while a music-theory
scorer prefers idiomatic cadence families and reranks several candidates.
``generate_progression`` is importable; running this file prints a progression.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

NUM_TO_NOTE = {
    0: "C", 1: "Db", 2: "D", 3: "Eb", 4: "E", 5: "F",
    6: "F#", 7: "G", 8: "Ab", 9: "A", 10: "Bb", 11: "B",
}

# Canonical quality -> readable chord symbol suffix.
QUALITY_DISPLAY = {
    "maj": "",
    "maj6": "6",
    "maj7": "maj7",
    "maj9": "maj9",
    "maj7#11": "maj7#11",
    "min": "m",
    "min6": "m6",
    "min7": "m7",
    "min9": "m9",
    "min11": "m11",
    "minMaj7": "mMaj7",
    "dom7": "7",
    "dom9": "9",
    "dom13": "13",
    "dom7b9": "7b9",
    "dom7#9": "7#9",
    "dom7#11": "7#11",
    "dom7#5": "7#5",
    "dom7alt": "7alt",
    "dom7sus": "7sus",
    "min7b5": "m7b5",
    "dim7": "dim7",
    "sus": "sus",
    "aug": "aug",
    "other": "",
}

STRUCTURAL_TOKENS = {"<START>", "<END>", "<BAR>", "<PAD>", "<UNK>", "<NC>"}

TENSION_QUALITIES = {
    "dom9", "dom13", "dom7b9", "dom7#9", "dom7#11", "dom7#5",
    "dom7alt", "dom7sus", "maj7#11", "min9", "min11", "sus", "aug",
}

# Qualities that can convincingly stand as the final tonic. Altered dominants
# and suspended chords are deliberately excluded: they are colours en route.
MAJOR_TONIC_QUALITIES = {
    "maj", "maj6", "maj7", "maj9", "maj7#11",
    "dom7", "dom9", "dom13", "dom7#9",
}
MINOR_TONIC_QUALITIES = {
    "min", "min6", "min7", "min9", "min11", "minMaj7",
}

# Expected chord families by scale degree. Roots are relative to C major;
# minor keys are relative to their major tonic, so the minor tonic is degree 9.
MAJOR_FUNCTIONS = {
    0: {"maj": 3.0},
    2: {"min": 2.0},
    4: {"min": 1.5},
    5: {"maj": 2.0},
    7: {"dom": 3.0},
    9: {"min": 2.0},
    11: {"dim": 1.0},
}
MINOR_FUNCTIONS = {
    0: {"maj": 2.0},
    2: {"min": 2.0},
    4: {"min": 2.0, "dom": 2.0},
    5: {"maj": 1.5},
    7: {"dom": 2.0, "maj": 1.0},
    9: {"min": 3.0},
    11: {"dim": 2.0},
}


class ChordLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        pad_id: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embed(x)
        out, hidden = self.lstm(emb, hidden)
        logits = self.fc(out)
        return logits, hidden


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location=device)


def load_model(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[ChordLSTM, dict[str, int], dict[int, str]]:
    checkpoint = load_checkpoint(Path(checkpoint_path), device)
    model = ChordLSTM(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_layers=checkpoint["num_layers"],
        pad_id=checkpoint["pad_id"],
        dropout=checkpoint.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["tok2id"], checkpoint["id2tok"]


def parse_chord_token(token: str) -> tuple[int, str] | None:
    match = re.match(r"^(\d+):(.*)$", token)
    if match is None:
        return None
    return int(match.group(1)), match.group(2)


def token_to_symbol(token: str) -> str:
    if token == "<NC>":
        return "N.C."
    match = parse_chord_token(token)
    if match is None:
        return token
    root, quality = match
    return f"{NUM_TO_NOTE.get(root, '?')}{QUALITY_DISPLAY.get(quality, quality)}"


def quality_family(quality: str) -> str:
    if quality in {"maj", "maj6", "maj7", "maj9", "maj7#11"}:
        return "maj"
    if quality in {"min", "min6", "min7", "min9", "min11", "minMaj7"}:
        return "min"
    if quality in {"min7b5", "dim7"}:
        return "dim"
    if quality.startswith("dom") or quality == "sus":
        return "dom"
    if quality == "aug":
        return "aug"
    return "other"


def is_tonic_chord(root: int, quality: str) -> bool:
    if root == 0 and quality in MAJOR_TONIC_QUALITIES:
        return True
    if root == 9 and quality in MINOR_TONIC_QUALITIES:
        return True
    return False


def _tonic_root(tonic_mode: str) -> int:
    return 9 if tonic_mode == "minor" else 0


def _dominant_root(tonic_mode: str) -> int:
    return 4 if tonic_mode == "minor" else 7


def _predominant_root(tonic_mode: str) -> int:
    return 11 if tonic_mode == "minor" else 2


def _tritone_sub_root(tonic_mode: str) -> int:
    return 10 if tonic_mode == "minor" else 1


def _backdoor_root(tonic_mode: str) -> int:
    return 7 if tonic_mode == "minor" else 10


def _is_tonic_in_mode(root: int, quality: str, tonic_mode: str) -> bool:
    if tonic_mode == "minor":
        return root == 9 and quality in MINOR_TONIC_QUALITIES
    return root == 0 and quality in MAJOR_TONIC_QUALITIES


def _is_dominant_in_mode(root: int, quality: str, tonic_mode: str) -> bool:
    # A 7sus has dominant function in the broad sense but no leading tone, so
    # it belongs to the sus cadence family rather than V-I.
    if quality in {"sus", "dom7sus"}:
        return False
    return root == _dominant_root(tonic_mode) and quality_family(quality) == "dom"


def _is_predominant_in_mode(root: int, quality: str, tonic_mode: str) -> bool:
    return (
        root == _predominant_root(tonic_mode)
        and quality_family(quality) in {"min", "dim"}
    )


def _is_tritone_sub(root: int, quality: str, tonic_mode: str) -> bool:
    return root == _tritone_sub_root(tonic_mode) and quality_family(quality) == "dom"


def _is_backdoor(root: int, quality: str, tonic_mode: str) -> bool:
    return root == _backdoor_root(tonic_mode) and quality_family(quality) == "dom"


def _is_plagal(root: int, quality: str, tonic_mode: str) -> bool:
    return root == 5 and quality_family(quality) in {"maj", "min"}


def _is_diminished_approach(root: int, quality: str, tonic_mode: str) -> bool:
    if quality_family(quality) != "dim":
        return False
    roots = {8, 11} if tonic_mode == "minor" else {6, 11}
    return root in roots


def _is_sus_approach(root: int, quality: str, tonic_mode: str) -> bool:
    return (
        quality in {"sus", "dom7sus"}
        and root in {_tonic_root(tonic_mode), _dominant_root(tonic_mode)}
    )


def _cadence_approach_ids(
    chord_info: dict[int, tuple[int, str]], tonic_mode: str
) -> set[int]:
    """All chords that commonly set up the selected tonic.

    The decoder uses these only as a soft bias before the final bar; it does not
    force any single cadence type.
    """
    return {
        token_id
        for token_id, (root, quality) in chord_info.items()
        if _is_predominant_in_mode(root, quality, tonic_mode)
        or _is_dominant_in_mode(root, quality, tonic_mode)
        or _is_tritone_sub(root, quality, tonic_mode)
        or _is_backdoor(root, quality, tonic_mode)
        or _is_plagal(root, quality, tonic_mode)
        or _is_diminished_approach(root, quality, tonic_mode)
        or _is_sus_approach(root, quality, tonic_mode)
    }


# Standardized cadence families. ``auto`` lets the model and scorer choose;
# every other name is a soft preference, never a hard mask.
CADENCE_FAMILIES = (
    "auto",
    "ii-V-I",
    "V-I",
    "tritone-sub",
    "backdoor",
    "plagal",
    "diminished",
    "sus",
    "direct",
)

# Requested family -> cadence labels produced by _classify_final_cadence.
CADENCE_FAMILY_PATTERNS = {
    "ii-V-I": {"ii-V-I"},
    "V-I": {"V-I"},
    "tritone-sub": {"tritone-sub-I"},
    "backdoor": {"backdoor-I"},
    "plagal": {"plagal-I"},
    "diminished": {"diminished-I"},
    "sus": {"sus-I"},
    "direct": {"direct-I", "blues-I"},
}


def _cadence_family_ids(
    chord_info: dict[int, tuple[int, str]],
    tonic_mode: str,
    cadence_family: str,
) -> set[int]:
    """Chord tokens that prepare a specific cadence family."""
    if cadence_family == "auto":
        return _cadence_approach_ids(chord_info, tonic_mode)
    if cadence_family == "direct":
        return set()

    ids: set[int] = set()
    for token_id, (root, quality) in chord_info.items():
        if cadence_family == "ii-V-I":
            matches = _is_predominant_in_mode(
                root, quality, tonic_mode
            ) or _is_dominant_in_mode(root, quality, tonic_mode)
        elif cadence_family == "V-I":
            matches = _is_dominant_in_mode(root, quality, tonic_mode)
        elif cadence_family == "tritone-sub":
            matches = _is_tritone_sub(root, quality, tonic_mode)
        elif cadence_family == "backdoor":
            matches = _is_backdoor(root, quality, tonic_mode)
        elif cadence_family == "plagal":
            matches = _is_plagal(root, quality, tonic_mode)
        elif cadence_family == "diminished":
            matches = _is_diminished_approach(root, quality, tonic_mode)
        elif cadence_family == "sus":
            matches = _is_sus_approach(root, quality, tonic_mode)
        else:
            matches = False
        if matches:
            ids.add(token_id)
    return ids



def build_token_info(
    tok2id: dict[str, int], id2tok: dict[int, str]
) -> tuple[list[int], dict[int, tuple[int, str]], list[int], dict[int, str]]:
    chord_ids: list[int] = []
    chord_info: dict[int, tuple[int, str]] = {}
    section_ids: list[int] = []
    section_labels: dict[int, str] = {}

    for token_id, token in id2tok.items():
        if token.startswith("<") and token.endswith(">"):
            if token not in STRUCTURAL_TOKENS:
                section_ids.append(token_id)
                section_labels[token_id] = token
        else:
            parsed = parse_chord_token(token)
            if parsed is not None:
                chord_ids.append(token_id)
                chord_info[token_id] = parsed
    return chord_ids, chord_info, section_ids, section_labels


def decode_progression(progression: list[str], strip_special: bool = True) -> list[str]:
    decoded = []
    for token in progression:
        if token.startswith("<") and token.endswith(">"):
            if not strip_special:
                decoded.append(token)
            continue
        decoded.append(token_to_symbol(token))
    return decoded


def format_bars(progression: list[str]) -> str:
    bars: list[str] = []
    current_bar: list[str] = []

    for token in progression:
        if token in {"<START>", "<END>", "<PAD>", "<UNK>"}:
            continue
        if token == "<NC>":
            current_bar.append("N.C.")
        elif token == "<BAR>":
            if current_bar:
                bars.append(" ".join(current_bar))
                current_bar = []
        elif token.startswith("<") and token.endswith(">"):
            if current_bar:
                bars.append(" ".join(current_bar))
                current_bar = []
            bars.append(f"[{token.strip('<>')}]")
        else:
            current_bar.append(token_to_symbol(token))

    if current_bar:
        bars.append(" ".join(current_bar))
    return " | ".join(bars)


def _sample_next(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k, dim=-1).values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < cutoff, -float("inf"))

    probs = torch.softmax(logits, dim=-1)
    if 0 < top_p < 1:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_indices.gather(-1, choice).item())

    return int(torch.multinomial(probs, num_samples=1).item())


def _tonic_ids_for_mode(
    chord_info: dict[int, tuple[int, str]], tonic_mode: str
) -> set[int]:
    return {
        token_id
        for token_id, (root, quality) in chord_info.items()
        if _is_tonic_in_mode(root, quality, tonic_mode)
    }


def _allowed_ids(
    chord_ids: list[int],
    chord_info: dict[int, tuple[int, str]],
    section_ids: list[int],
    bar_id: int | None,
    end_id: int | None,
    *,
    bars_emitted: int,
    target_bars: int,
    current_bar_chords: int,
    bars_since_section: int,
    sections_emitted: int,
    min_section_bars: int,
    section_change_points: set[int],
    max_sections: int,
    max_chords_per_bar: int,
    final_cadence: str,
    tonic_mode: str,
) -> set[int]:
    if current_bar_chords >= max_chords_per_bar and bar_id is not None:
        return {bar_id}

    if bars_emitted >= target_bars:
        if current_bar_chords > 0 and bar_id is not None:
            return {bar_id}
        return {end_id} if end_id is not None else set()

    # Final bar: one tonic chord, then close the bar. The penultimate bar is
    # left free; cadence families are a preference in the scorer, not a mask.
    if final_cadence == "tonic" and bars_emitted == target_bars - 1:
        tonic_ids = _tonic_ids_for_mode(chord_info, tonic_mode)
        if tonic_ids:
            if current_bar_chords == 0:
                return tonic_ids
            return {bar_id} if bar_id is not None else set()

    if current_bar_chords == 0:
        allowed = set(chord_ids)
        can_add_section = (
            bars_since_section in section_change_points
            and sections_emitted < max_sections
            and bars_emitted <= target_bars - min_section_bars
        )
        # Never let a section run past 16 bars (or the form target).
        forced_section = (
            bars_since_section >= max(section_change_points)
            and sections_emitted < max_sections
            and bars_emitted <= target_bars - min_section_bars
        )
        if forced_section:
            return set(section_ids)
        if can_add_section:
            allowed.update(section_ids)
        return allowed

    allowed = set(chord_ids)
    if bar_id is not None:
        allowed.add(bar_id)
    return allowed


def generate_candidate(
    model: ChordLSTM,
    tok2id: dict[str, int],
    id2tok: dict[int, str],
    device: torch.device,
    token_info: tuple[list[int], dict[int, tuple[int, str]], list[int], dict[int, str]],
    *,
    bars: int = 32,
    min_section_bars: int = 4,
    section_change_points: tuple[int, ...] = (8, 16),
    max_sections: int = 4,
    max_chords_per_bar: int = 4,
    temperature: float = 0.9,
    top_k: int = 0,
    top_p: float = 0.95,
    repetition_penalty: float = 0.15,
    final_cadence: str = "tonic",
    tonic_mode: str = "major",
    cadence_target: str = "auto",
    start_tokens: list[str] | None = None,
    max_tokens: int = 2048,
) -> list[str]:
    chord_ids, chord_info, section_ids, section_labels = token_info
    bar_id = tok2id.get("<BAR>")
    end_id = tok2id.get("<END>")
    unk_id = tok2id.get("<UNK>", 0)
    pad_id = tok2id.get("<PAD>", 0)
    section_change_points = set(section_change_points)

    if start_tokens is None:
        first_section = "<A>" if "<A>" in tok2id else (
            id2tok[section_ids[0]] if section_ids else None
        )
        generated = ["<START>"] + ([first_section] if first_section else [])
    else:
        generated = list(start_tokens)

    input_ids = [tok2id.get(token, unk_id) for token in generated if token in tok2id]
    if not input_ids:
        input_ids = [tok2id.get("<START>", pad_id)]
    x = torch.tensor([input_ids], dtype=torch.long, device=device)

    bars_emitted = 0
    current_bar_chords = 0
    bars_since_section = 0
    sections_emitted = 0
    last_chord_id: int | None = None
    current_section_label: str | None = None
    used_section_labels: set[str] = set()
    for token in generated:
        if token == "<BAR>":
            bars_emitted += 1
            bars_since_section += 1
            current_bar_chords = 0
        elif token in section_labels.values():
            sections_emitted += 1
            bars_since_section = 0
            current_section_label = token
            used_section_labels.add(token)
        elif parse_chord_token(token) is not None:
            current_bar_chords += 1
            last_chord_id = tok2id.get(token)

    with torch.no_grad():
        logits, hidden = model(x)
        next_logits = logits[:, -1, :]

        for _ in range(max_tokens):
            if bars_emitted >= bars and current_bar_chords == 0:
                generated.append("<END>")
                break

            allowed = _allowed_ids(
                chord_ids,
                chord_info,
                section_ids,
                bar_id,
                end_id,
                bars_emitted=bars_emitted,
                target_bars=bars,
                current_bar_chords=current_bar_chords,
                bars_since_section=bars_since_section,
                sections_emitted=sections_emitted,
                min_section_bars=min_section_bars,
                section_change_points=section_change_points,
                max_sections=max_sections,
                max_chords_per_bar=max_chords_per_bar,
                final_cadence=final_cadence,
                tonic_mode=tonic_mode,
            )
            if not allowed:
                allowed = set(chord_ids)

            # Section labels follow normal form grammar: replay a label that
            # has already appeared, or introduce the next unused letter. This
            # keeps forms like AABA/ABAC/ABAB and prevents stray ACB orderings.
            if section_ids and not allowed.isdisjoint(section_ids):
                ordered_labels = sorted(
                    section_labels[token_id] for token_id in section_ids
                )
                next_unused = next(
                    (label for label in ordered_labels if label not in used_section_labels),
                    None,
                )
                permitted_labels = set(used_section_labels)
                if next_unused is not None:
                    permitted_labels.add(next_unused)
                permitted_sections = {
                    token_id
                    for token_id in section_ids
                    if section_labels[token_id] in permitted_labels
                }
                allowed = {
                    token_id
                    for token_id in allowed
                    if token_id not in section_ids or token_id in permitted_sections
                }

            # Never repeat the same chord back-to-back (the final tonic is
            # exempt because the cadence may resolve onto the same symbol).
            final_tonic_bar = final_cadence == "tonic" and bars_emitted == bars - 1
            if last_chord_id is not None and last_chord_id in allowed and not final_tonic_bar:
                if len(allowed) > 1:
                    allowed = allowed - {last_chord_id}

            filtered = next_logits.clone()

            # Global repetition penalty on recently used chords.
            if repetition_penalty > 0:
                recent = Counter(generated[-16:])
                for token_id, count in recent.items():
                    if token_id in chord_info:
                        filtered[:, token_id] -= repetition_penalty * count

            # Soft cadence guidance. Approach chords get a boost and an early
            # tonic in the penultimate bar gets a penalty, so the ending does
            # not resolve before the final bar. Nothing here is a hard mask.
            if bars_emitted == bars - 2 and cadence_target != "direct":
                approach_ids = _cadence_family_ids(
                    chord_info, tonic_mode, cadence_target
                )
                bonus = 6.0 if cadence_target != "auto" else 2.0
                for token_id in approach_ids:
                    filtered[:, token_id] += bonus
                for token_id in _tonic_ids_for_mode(chord_info, tonic_mode):
                    filtered[:, token_id] -= 4.0

            # Encourage section changes at 8/16-bar boundaries, preferring a
            # label that differs from the section just played.
            if (
                current_bar_chords == 0
                and bars_since_section in section_change_points
                and bars_emitted <= bars - min_section_bars
            ):
                first_label = (
                    id2tok[section_ids[0]] if section_ids else None
                )
                for token_id in section_ids:
                    label = id2tok[token_id]
                    bonus = 1.2
                    if label != current_section_label:
                        bonus += 0.8
                    if label not in used_section_labels:
                        bonus += 0.6
                    elif label == first_label:
                        bonus += 0.3
                    filtered[:, token_id] += bonus

            mask = torch.zeros_like(filtered, dtype=torch.bool)
            for token_id in allowed:
                mask[:, token_id] = True
            filtered = filtered.masked_fill(~mask, -float("inf"))

            next_id = _sample_next(filtered, temperature, top_k, top_p)
            next_token = id2tok[next_id]
            generated.append(next_token)

            if next_token == "<BAR>":
                bars_emitted += 1
                bars_since_section += 1
                current_bar_chords = 0
            elif next_token in section_labels.values():
                sections_emitted += 1
                bars_since_section = 0
                current_section_label = next_token
                used_section_labels.add(next_token)
            elif next_token == "<END>":
                break
            else:
                current_bar_chords += 1
                last_chord_id = next_id

            if bars_emitted >= bars and current_bar_chords == 0:
                generated.append("<END>")
                break

            next_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, hidden = model(next_x, hidden)
            next_logits = logits[:, -1, :]

    if not generated or generated[-1] != "<END>":
        if current_bar_chords > 0:
            generated.append("<BAR>")
        generated.append("<END>")
    return generated


def _parse_progression(
    tokens: list[str],
) -> tuple[list[list[tuple[int, str]]], list[tuple[str, int, int]]]:
    bars: list[list[tuple[int, str]]] = []
    sections: list[tuple[str, int, int]] = []
    current_bar: list[tuple[int, str]] = []
    current_section: str | None = None
    section_start = 0

    for token in tokens:
        if token == "<BAR>":
            bars.append(current_bar)
            current_bar = []
        elif token in {"<START>", "<END>", "<PAD>", "<UNK>"}:
            continue
        elif token.startswith("<") and token.endswith(">"):
            if current_section is not None:
                sections.append((current_section, section_start, len(bars)))
            current_section = token
            section_start = len(bars)
        else:
            parsed = parse_chord_token(token)
            if parsed is not None:
                current_bar.append(parsed)

    if current_bar:
        bars.append(current_bar)
    if current_section is not None:
        sections.append((current_section, section_start, len(bars)))
    return bars, sections


def _harmony_score(root: int, quality: str, mode: str) -> float:
    table = MINOR_FUNCTIONS if mode == "minor" else MAJOR_FUNCTIONS
    expected = table.get(root)
    family = quality_family(quality)

    if expected is None:
        if family == "dom":
            score = 0.2
        elif family in {"dim", "aug"}:
            score = 0.0
        else:
            score = -0.3
    elif family in expected:
        score = expected[family]
    elif family == "dom" and "dom" not in expected:
        score = 0.4  # secondary dominant
    elif family == "maj" and "dom" in expected:
        score = 1.0
    elif family == "min" and "dom" in expected:
        score = 0.3
    else:
        score = -0.2

    if quality in TENSION_QUALITIES:
        score += 0.1
    return score


def _transition_score(
    first: tuple[int, str], second: tuple[int, str]
) -> float:
    root1, quality1 = first
    root2, quality2 = second
    delta = (root2 - root1) % 12
    family1 = quality_family(quality1)
    family2 = quality_family(quality2)

    score = 0.0
    if delta in {5, 7}:
        score += 0.8
    elif delta in {1, 2, 10, 11}:
        score += 0.3
    elif delta == 6:
        score -= 0.4
    if root1 == root2:
        score -= 0.15

    if family1 == "dom" and delta == 5:
        score += 2.0
    if family1 == "min" and family2 == "dom" and delta == 5:
        score += 1.5
    if family1 == "dom" and delta == 1:
        score += 1.0  # tritone-sub resolution
    if quality1 == "sus" and root1 == root2 and family2 in {"maj", "min"}:
        score += 1.0
    if quality1 in TENSION_QUALITIES and family2 in {"maj", "min"} and delta == 5:
        score += 1.0
    return score


CADENCE_SCORES = {
    "ii-V-I": 10.0,
    "V-I": 8.0,
    "tritone-sub-I": 7.0,
    "backdoor-I": 7.0,
    "plagal-I": 5.0,
    "diminished-I": 4.0,
    "sus-I": 4.0,
    "ii-I": 3.5,
    "blues-I": 3.0,
    "direct-I": 2.0,
    "unresolved": -8.0,
}


def _classify_final_cadence(
    chords: list[tuple[int, str]], tonic_mode: str
) -> tuple[str, float]:
    """Name and score the approach to the final tonic.

    The taxonomy covers the cadence families jazz actually uses: ii-V-I, V-I,
    tritone substitution, backdoor bVII7, plagal/borrowed iv, diminished
    passing chords, sus resolutions, blues tonic and direct/modal arrivals.
    """
    if not chords:
        return "none", -20.0

    final_root, final_quality = chords[-1]
    if not _is_tonic_in_mode(final_root, final_quality, tonic_mode):
        return "unresolved", CADENCE_SCORES["unresolved"]

    if len(chords) >= 3:
        first, second = chords[-3], chords[-2]
        if _is_predominant_in_mode(*first, tonic_mode) and _is_dominant_in_mode(
            *second, tonic_mode
        ):
            return "ii-V-I", CADENCE_SCORES["ii-V-I"]

    if len(chords) >= 2:
        previous = chords[-2]
        if _is_dominant_in_mode(*previous, tonic_mode):
            return "V-I", CADENCE_SCORES["V-I"]
        if _is_tritone_sub(*previous, tonic_mode):
            return "tritone-sub-I", CADENCE_SCORES["tritone-sub-I"]
        if _is_backdoor(*previous, tonic_mode):
            return "backdoor-I", CADENCE_SCORES["backdoor-I"]
        if _is_plagal(*previous, tonic_mode):
            return "plagal-I", CADENCE_SCORES["plagal-I"]
        if _is_diminished_approach(*previous, tonic_mode):
            return "diminished-I", CADENCE_SCORES["diminished-I"]
        if _is_sus_approach(*previous, tonic_mode):
            return "sus-I", CADENCE_SCORES["sus-I"]
        if _is_predominant_in_mode(*previous, tonic_mode):
            return "ii-I", CADENCE_SCORES["ii-I"]

    if (
        tonic_mode == "major"
        and final_root == 0
        and final_quality in {"dom7", "dom9", "dom13", "dom7#9"}
    ):
        return "blues-I", CADENCE_SCORES["blues-I"]
    return "direct-I", CADENCE_SCORES["direct-I"]


def _section_cadence_bonus(
    bars: list[list[tuple[int, str]]],
    sections: list[tuple[str, int, int]],
    tonic_mode: str,
) -> float:
    """Reward cadence-like endings at internal section boundaries."""
    bonus = 0.0
    for _, start, end in sections[:-1]:
        section_chords = [chord for bar in bars[start:end] for chord in bar]
        if len(section_chords) < 2:
            continue
        previous, last = section_chords[-2], section_chords[-1]
        if _is_predominant_in_mode(*previous, tonic_mode) and _is_dominant_in_mode(
            *last, tonic_mode
        ):
            bonus += 1.0  # ii-V half cadence
        elif _is_dominant_in_mode(*previous, tonic_mode) and _is_tonic_in_mode(
            *last, tonic_mode
        ):
            bonus += 1.5
        elif _is_tritone_sub(*previous, tonic_mode) and _is_tonic_in_mode(
            *last, tonic_mode
        ):
            bonus += 1.0
        elif _is_backdoor(*previous, tonic_mode) and _is_tonic_in_mode(
            *last, tonic_mode
        ):
            bonus += 1.0
        elif _is_plagal(*previous, tonic_mode) and _is_tonic_in_mode(
            *last, tonic_mode
        ):
            bonus += 0.75
        elif _is_diminished_approach(*previous, tonic_mode) and _is_tonic_in_mode(
            *last, tonic_mode
        ):
            bonus += 0.75
    return min(bonus, 4.0)


def _cadence_score(
    bars: list[list[tuple[int, str]]],
    sections: list[tuple[str, int, int]],
    tonic_mode: str,
    cadence_target: str = "auto",
) -> tuple[float, str]:
    chords = [chord for bar in bars for chord in bar]
    pattern, score = _classify_final_cadence(chords, tonic_mode)
    if cadence_target != "auto":
        if pattern in CADENCE_FAMILY_PATTERNS.get(cadence_target, set()):
            score += 3.0
        else:
            score -= 1.5
    return score + _section_cadence_bonus(bars, sections, tonic_mode), pattern


def _structure_score(
    bars: list[list[tuple[int, str]]],
    sections: list[tuple[str, int, int]],
    target_bars: int,
) -> float:
    score = 0.0
    if len(bars) == target_bars:
        score += 2.0
    else:
        score -= 2.0

    for _, start, end in sections:
        length = end - start
        if length % 8 == 0:
            score += 2.0
        elif length % 4 == 0:
            score += 1.0
        if length < 4:
            score -= 3.0

    if 2 <= len(sections) <= 4:
        score += 2.0
    elif len(sections) > 4:
        score -= 2.0

    pattern = "".join(label.strip("<>") for label, _, _ in sections)
    if pattern in {"AABA", "ABAB", "ABAC", "ABCA", "AABC"}:
        score += 4.0
    elif pattern in {"ABA", "ABC", "AA", "AB"}:
        score += 2.0
    if len(sections) >= 2:
        if len({label for label, _, _ in sections}) == 1:
            score -= 2.0  # labelled sections that never change letter
        else:
            score += 1.0

    chords = [chord for bar in bars for chord in bar]
    total_chords = len(chords)
    density = total_chords / max(len(bars), 1)
    if 1.2 <= density <= 2.5:
        score += 2.0
    elif density > 3.5 or density < 1.0:
        score -= 1.0

    unique_ratio = len(set(chords)) / max(total_chords, 1)
    if 0.25 <= unique_ratio <= 0.8:
        score += 2.0
    elif unique_ratio < 0.15 or unique_ratio > 0.9:
        score -= 1.0

    qualities = {quality for _, quality in chords}
    if len(qualities) >= 5:
        score += 2.0
    elif len(qualities) <= 2:
        score -= 2.0

    bar_tuples = [tuple(bar) for bar in bars]
    max_run = 1
    run = 1
    for previous, current in zip(bar_tuples, bar_tuples[1:]):
        if current and current == previous:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    if max_run >= 3:
        score -= 3.0
    if bar_tuples:
        counts = Counter(bar_tuples)
        if max(counts.values()) > 4:
            score -= 1.0

    # A two-bar loop repeated many times is the classic degenerate output.
    if len(bar_tuples) >= 4:
        pair_counts = Counter(
            (bar_tuples[i], bar_tuples[i + 1]) for i in range(len(bar_tuples) - 1)
        )
        max_pair = max(pair_counts.values())
        if max_pair >= 4:
            score -= 5.0
        elif max_pair >= 3:
            score -= 3.0

    # Same for a repeated four-bar phrase.
    if len(bar_tuples) >= 8:
        phrase_counts = Counter(
            tuple(bar_tuples[i : i + 4]) for i in range(len(bar_tuples) - 3)
        )
        if max(phrase_counts.values()) >= 3:
            score -= 2.0

    max_chord_run = 1
    run = 1
    for previous, current in zip(chords, chords[1:]):
        if previous == current:
            run += 1
            max_chord_run = max(max_chord_run, run)
        else:
            run = 1
    if max_chord_run >= 4:
        score -= 2.0

    tension_count = sum(1 for _, quality in chords if quality in TENSION_QUALITIES)
    if tension_count >= 1:
        score += 1.0
    if tension_count >= 3:
        score += 1.0
    if chords and chords[-1][1] in TENSION_QUALITIES and not is_tonic_chord(*chords[-1]):
        score -= 5.0
    return score


def score_progression(
    tokens: list[str],
    target_bars: int = 32,
    tonic_mode: str | None = None,
    cadence_target: str = "auto",
) -> dict:
    bars, sections = _parse_progression(tokens)
    chords = [chord for bar in bars for chord in bar]
    if not chords:
        return {
            "total": -1e9,
            "harmony": 0.0,
            "harmony_avg": 0.0,
            "transitions": 0.0,
            "transitions_avg": 0.0,
            "cadence": -20.0,
            "cadence_pattern": "none",
            "cadence_target": cadence_target,
            "structure": -20.0,
            "bars": 0,
            "sections": [],
            "final": None,
            "tokens": tokens,
        }

    mode = tonic_mode or ("minor" if chords[-1][0] == 9 else "major")
    harmony = sum(_harmony_score(root, quality, mode) for root, quality in chords)
    transitions = sum(
        _transition_score(first, second)
        for first, second in zip(chords, chords[1:])
    )
    cadence, cadence_pattern = _cadence_score(
        bars, sections, mode, cadence_target
    )
    structure = _structure_score(bars, sections, target_bars)
    return {
        "total": harmony + transitions + cadence + structure,
        "harmony": harmony,
        "harmony_avg": harmony / max(len(chords), 1),
        "transitions": transitions,
        "transitions_avg": transitions / max(len(chords) - 1, 1),
        "cadence": cadence,
        "cadence_pattern": cadence_pattern,
        "cadence_target": cadence_target,
        "structure": structure,
        "bars": len(bars),
        "sections": sections,
        "final": chords[-1],
        "tokens": tokens,
    }


DEFAULT_SCORE_WEIGHTS = {
    "harmony": 0.40,
    "transitions": 0.30,
    "cadence": 0.15,
    "structure": 0.15,
}


def _min_max(values: list[float]) -> list[float]:
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.5 for _ in values]
    return [(value - low) / (high - low) for value in values]


def rerank_analyses(
    analyses: list[dict], weights: dict[str, float] | None = None
) -> list[dict]:
    """Normalize each score component across candidates, then weight it.

    Raw harmony/transitions are per-chord sums, while cadence/structure are
    fixed-size totals. Min-max normalization puts all four on the same 0-1
    scale before weighting, so the reranker is not dominated by a component's
    unit. Components that are identical across the pool contribute 0.5 to every
    candidate (no ranking effect).
    """
    if not analyses:
        return analyses

    weights = dict(DEFAULT_SCORE_WEIGHTS if weights is None else weights)
    weight_sum = sum(weights.values()) or 1.0
    weights = {key: value / weight_sum for key, value in weights.items()}

    features = {
        "harmony": [analysis.get("harmony_avg", 0.0) for analysis in analyses],
        "transitions": [
            analysis.get("transitions_avg", 0.0) for analysis in analyses
        ],
        "cadence": [analysis.get("cadence", 0.0) for analysis in analyses],
        "structure": [analysis.get("structure", 0.0) for analysis in analyses],
    }
    normalized = {
        key: _min_max(values) for key, values in features.items()
    }

    for index, analysis in enumerate(analyses):
        analysis["normalized"] = {
            key: normalized[key][index] for key in normalized
        }
        analysis["weights"] = weights
        analysis["total"] = 100.0 * sum(
            weights[key] * normalized[key][index] for key in weights
        )
    return analyses


def generate_progression(
    checkpoint_path: str | Path = "chord_lstm_checkpoint.pt",
    *,
    bars: int = 32,
    min_section_bars: int = 4,
    section_change_points: tuple[int, ...] = (8, 16),
    max_sections: int = 4,
    max_chords_per_bar: int = 4,
    temperature: float = 0.9,
    top_k: int = 0,
    top_p: float = 0.95,
    repetition_penalty: float = 0.15,
    final_cadence: str = "tonic",
    tonic_mode: str = "major",
    cadence_target: str = "auto",
    candidates: int = 8,
    seed: int | None = None,
    device: str = "auto",
    start_tokens: list[str] | None = None,
    max_tokens: int = 2048,
    score_weights: dict[str, float] | None = None,
    return_analysis: bool = False,
):
    """Return the best formatted progression from ``candidates`` samples."""
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)

    bars = max(1, bars)
    min_section_bars = max(1, min_section_bars)
    max_chords_per_bar = max(1, max_chords_per_bar)

    model, tok2id, id2tok = load_model(checkpoint_path, device_obj)
    token_info = build_token_info(tok2id, id2tok)

    analyses: list[dict] = []
    for index in range(max(1, candidates)):
        if seed is not None:
            # Large stride keeps candidate pools from adjacent --seed values
            # disjoint; seed + index made them overlap almost completely.
            torch.manual_seed((abs(seed) * 1_000_003 + index) % (2**32))
        tokens = generate_candidate(
            model,
            tok2id,
            id2tok,
            device_obj,
            token_info,
            bars=bars,
            min_section_bars=min_section_bars,
            section_change_points=section_change_points,
            max_sections=max_sections,
            max_chords_per_bar=max_chords_per_bar,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            final_cadence=final_cadence,
            tonic_mode=tonic_mode,
            cadence_target=cadence_target,
            start_tokens=start_tokens,
            max_tokens=max_tokens,
        )
        analyses.append(
            score_progression(
                tokens,
                target_bars=bars,
                tonic_mode=tonic_mode,
                cadence_target=cadence_target,
            )
        )

    if cadence_target != "auto":
        # An explicit cadence request selects among matching candidates when
        # the model produced any. If it produced none, fall back to the best
        # candidate rather than failing the whole generation.
        target_patterns = CADENCE_FAMILY_PATTERNS.get(cadence_target, set())
        matching = [
            analysis
            for analysis in analyses
            if analysis.get("cadence_pattern") in target_patterns
        ]
        if matching:
            analyses = matching

    analyses = rerank_analyses(analyses, score_weights)
    best_analysis = max(analyses, key=lambda analysis: analysis["total"])
    best_tokens = best_analysis["tokens"]
    text = format_bars(best_tokens)
    if return_analysis:
        return text, best_analysis
    return text


def _print_analysis(analysis: dict) -> None:
    pattern = "".join(label.strip("<>") for label, _, _ in analysis["sections"])
    final = analysis["final"]
    final_symbol = (
        f"{NUM_TO_NOTE.get(final[0], '?')}{QUALITY_DISPLAY.get(final[1], final[1])}"
        if final
        else "?"
    )
    target = analysis.get("cadence_target", "auto")
    target_suffix = f" (target {target})" if target != "auto" else ""
    print(
        f"\nForm: {pattern or '-'} | Bars: {analysis['bars']} | "
        f"Final: {final_symbol} | "
        f"Cadence: {analysis.get('cadence_pattern', '-')}{target_suffix}"
    )
    print(f"Score: {analysis['total']:.1f}/100")
    normalized = analysis.get("normalized")
    weights = analysis.get("weights")
    if normalized and weights:
        print(
            f"  harmony     {analysis['harmony_avg']:.2f}/chord  "
            f"norm {normalized['harmony']:.2f}  weight {weights['harmony']:.2f}"
        )
        print(
            f"  transitions {analysis['transitions_avg']:.2f}/pair   "
            f"norm {normalized['transitions']:.2f}  weight {weights['transitions']:.2f}"
        )
        print(
            f"  cadence     {analysis['cadence']:.2f}          "
            f"norm {normalized['cadence']:.2f}  weight {weights['cadence']:.2f}"
        )
        print(
            f"  structure   {analysis['structure']:.2f}          "
            f"norm {normalized['structure']:.2f}  weight {weights['structure']:.2f}"
        )
    else:
        print(
            f"  harmony {analysis['harmony']:.2f} | "
            f"transitions {analysis['transitions']:.2f} | "
            f"cadence {analysis['cadence']:.2f} | "
            f"structure {analysis['structure']:.2f}"
        )
    for label, start, end in analysis["sections"]:
        print(f"  {label}: bars {start + 1}-{end} ({end - start} bars)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("chord_lstm_checkpoint.pt"))
    parser.add_argument("--bars", type=int, default=32, help="target bars (e.g. 12, 16, 32)")
    parser.add_argument("--min-section-bars", type=int, default=4)
    parser.add_argument(
        "--section-lengths",
        default="8,16",
        help="comma-separated allowed section lengths in bars",
    )
    parser.add_argument("--max-sections", type=int, default=4)
    parser.add_argument("--max-chords-per-bar", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=0.15)
    parser.add_argument("--final-cadence", choices=["tonic", "free"], default="tonic")
    parser.add_argument("--tonic", choices=["major", "minor"], default="major")
    parser.add_argument(
        "--cadence",
        choices=CADENCE_FAMILIES,
        default="auto",
        help=(
            "preferred final cadence family (soft preference): "
            + ", ".join(CADENCE_FAMILIES)
        ),
    )
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument(
        "--weights",
        default="0.40,0.30,0.15,0.15",
        help="rerank weights: harmony,transitions,cadence,structure",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional seed for a reproducible progression; omit for a new one each run",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--raw", action="store_true", help="also print the raw token list")
    parser.add_argument("--analyze", action="store_true", help="print form and score details")
    args = parser.parse_args()

    section_lengths = tuple(
        int(value) for value in args.section_lengths.split(",") if value.strip()
    ) or (8, 16)
    weight_values = [
        float(value) for value in args.weights.split(",") if value.strip()
    ]
    if len(weight_values) != 4:
        parser.error("--weights needs four comma-separated numbers")
    score_weights = dict(
        zip(("harmony", "transitions", "cadence", "structure"), weight_values)
    )

    text, analysis = generate_progression(
        args.checkpoint,
        bars=args.bars,
        min_section_bars=args.min_section_bars,
        section_change_points=section_lengths,
        max_sections=args.max_sections,
        max_chords_per_bar=args.max_chords_per_bar,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        final_cadence=args.final_cadence,
        tonic_mode=args.tonic,
        cadence_target=args.cadence,
        candidates=args.candidates,
        seed=args.seed,
        device=args.device,
        score_weights=score_weights,
        return_analysis=True,
    )

    if args.raw:
        print("Tokens:")
        print(analysis["tokens"])
    print("\nGenerated progression:")
    print(text)
    if args.analyze:
        _print_analysis(analysis)


if __name__ == "__main__":
    main()
