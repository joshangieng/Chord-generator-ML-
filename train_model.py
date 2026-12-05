"""Train the next-token chord LSTM.

By default this reads ``combined_chords.csv`` (produced by
``prepare_jazz_standards.py``), falling back to ``chords.csv``. The checkpoint
contains the vocabulary and all hyperparameters needed by ``generate_chords.py``.
"""

from __future__ import annotations

import argparse
import ast
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn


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


def load_dataset(path: Path, min_tokens: int) -> list[tuple[list[str], str]]:
    frame = pd.read_csv(path)
    if "standard_chords" not in frame.columns:
        raise SystemExit(f"{path} has no 'standard_chords' column")

    rows: list[tuple[list[str], str]] = []
    for index, row in frame.iterrows():
        raw = row["standard_chords"]
        if not isinstance(raw, str) or not raw.strip():
            continue
        tokens = ast.literal_eval(raw)
        if len(tokens) < min_tokens:
            continue

        if "group" in frame.columns and pd.notna(row.get("group")):
            group = str(row["group"])
        else:
            source = row.get("source", "data")
            identifier = row.get("id", row.get("melid", index))
            group = f"{source}:{identifier}"
        rows.append((tokens, group))

    if not rows:
        raise SystemExit(f"No usable sequences found in {path}")
    return rows


def split_by_group(
    dataset: list[tuple[list[str], str]], val_fraction: float, seed: int
) -> tuple[list[list[str]], list[list[str]]]:
    """Split by song group so ending variants cannot leak into validation."""
    groups = sorted({group for _, group in dataset})
    rng = random.Random(seed)

    if len(groups) >= 2:
        rng.shuffle(groups)
        val_group_count = min(
            len(groups) - 1, max(1, int(round(len(groups) * val_fraction)))
        )
        val_groups = set(groups[:val_group_count])
        train = [tokens for tokens, group in dataset if group not in val_groups]
        val = [tokens for tokens, group in dataset if group in val_groups]
        if train and val:
            return train, val

    sequences = [tokens for tokens, _ in dataset]
    rng.shuffle(sequences)
    split_index = max(1, int(0.85 * len(sequences)))
    return sequences[:split_index], sequences[split_index:] or sequences[:1]


def build_vocab(sequences: list[list[str]]) -> tuple[list[str], dict[str, int], dict[int, str]]:
    special_tokens = ["<PAD>", "<UNK>"]
    unique_tokens = {token for sequence in sequences for token in sequence}
    vocab = special_tokens + sorted(unique_tokens)
    tok2id = {token: index for index, token in enumerate(vocab)}
    id2tok = {index: token for token, index in tok2id.items()}
    return vocab, tok2id, id2tok


def encode_sequences(
    sequences: list[list[str]], tok2id: dict[str, int], unk_id: int
) -> list[torch.Tensor]:
    encoded = []
    for sequence in sequences:
        ids = [tok2id.get(token, unk_id) for token in sequence]
        encoded.append(torch.tensor(ids, dtype=torch.long))
    return encoded


def make_batches(sequences: list[torch.Tensor], batch_size: int, shuffle: bool) -> list[list[int]]:
    # Batch by similar length first to minimise padding.
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    batches = [
        order[start : start + batch_size] for start in range(0, len(order), batch_size)
    ]
    if shuffle:
        random.shuffle(batches)
    return batches


def batch_tensors(
    sequences: list[torch.Tensor], indices: list[int], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = [sequences[index][:-1] for index in indices]
    targets = [sequences[index][1:] for index in indices]
    x = nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=pad_id)
    y = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=pad_id)
    return x, y


def run_epoch(
    model: ChordLSTM,
    sequences: list[torch.Tensor],
    batch_size: int,
    pad_id: int,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    shuffle: bool = False,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0

    for indices in make_batches(sequences, batch_size, shuffle):
        x, y = batch_tensors(sequences, indices, pad_id)
        x, y = x.to(device), y.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        token_count = (y != pad_id).sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count

    return total_loss / max(total_tokens, 1)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("combined_chords.csv") if Path("combined_chords.csv").exists() else Path("chords.csv"),
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("chord_lstm_checkpoint.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--min-tokens", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dataset = load_dataset(args.data, args.min_tokens)
    train_sequences, val_sequences = split_by_group(dataset, args.val_fraction, args.seed)
    vocab, tok2id, id2tok = build_vocab([tokens for tokens, _ in dataset])
    pad_id = tok2id["<PAD>"]
    unk_id = tok2id["<UNK>"]

    train_tensors = encode_sequences(train_sequences, tok2id, unk_id)
    val_tensors = encode_sequences(val_sequences, tok2id, unk_id)

    model = ChordLSTM(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        pad_id=pad_id,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    print(
        f"Data: {args.data} | device: {device} | vocab: {len(vocab)} | "
        f"groups: {len({group for _, group in dataset})} | "
        f"train seqs: {len(train_tensors)} | val seqs: {len(val_tensors)}"
    )

    best_val_loss = float("inf")
    counter = 0
    best_epoch = 0

    for epoch in range(args.epochs):
        train_loss = run_epoch(
            model,
            train_tensors,
            args.batch_size,
            pad_id,
            criterion,
            device,
            optimizer=optimizer,
            shuffle=True,
        )
        val_loss = run_epoch(
            model,
            val_tensors,
            args.batch_size,
            pad_id,
            criterion,
            device,
            shuffle=False,
        )
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1:03d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.1e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            counter = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "tok2id": tok2id,
                "id2tok": id2tok,
                "vocab_size": len(vocab),
                "embed_dim": args.embed_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "pad_id": pad_id,
                "unk_id": unk_id,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "data_file": str(args.data),
                "seed": args.seed,
            }
            torch.save(checkpoint, args.checkpoint)
            print(f"  --> Saved new best model (Val Loss: {best_val_loss:.4f})")
        else:
            counter += 1
            if counter >= args.patience:
                print(
                    f"Early stopping at epoch {epoch + 1}. "
                    f"Best Val Loss: {best_val_loss:.4f} (epoch {best_epoch})"
                )
                break


if __name__ == "__main__":
    main()
