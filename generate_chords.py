import re
import torch
import torch.nn as nn


# 1. Model definition
class ChordLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        hidden_dim=128,
        num_layers=2,
        pad_id=0,
        dropout=0.2,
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


# 2. Load checkpoint and rebuild model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("chord_lstm_checkpoint.pt", map_location=device)

tok2id = checkpoint["tok2id"]
id2tok = checkpoint["id2tok"]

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


# 3. Generation function
def generate_chords(
    model,
    start_tokens=None,
    min_tokens=40,
    max_tokens=128,
    temperature=0.8,
):
    if start_tokens is None:
        start_tokens = ["<START>"]

    model.eval()
    generated = list(start_tokens)

    # Define token IDs BEFORE using them
    end_id = tok2id.get("<END>")
    pad_id = tok2id.get("<PAD>")
    unk_id = tok2id.get("<UNK>")

    input_ids = [tok2id.get(tok, unk_id) for tok in generated]

    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    hidden = None

    with torch.no_grad():
        logits, hidden = model(x, hidden)
        next_logits = logits[:, -1, :] / temperature

        for step in range(max_tokens):
            # Always block <PAD> and <UNK>
            if pad_id is not None:
                next_logits[:, pad_id] = -float("inf")
            if unk_id is not None:
                next_logits[:, unk_id] = -float("inf")

            # Block <END> until min_tokens is reached
            if end_id is not None and step < min_tokens:
                next_logits[:, end_id] = -float("inf")

            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            next_tok = id2tok[next_id]
            generated.append(next_tok)

            if next_tok == "<END>":
                break

            next_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, hidden = model(next_x, hidden)
            next_logits = logits[:, -1, :] / temperature

    return generated


# 4. Chord decoder
NUM_TO_NOTE = {
    "0": "C",
    "1": "Db",
    "2": "D",
    "3": "Eb",
    "4": "E",
    "5": "F",
    "6": "F#",
    "7": "G",
    "8": "Ab",
    "9": "A",
    "10": "Bb",
    "11": "B",
}


def decode_progression(progression, strip_special=True):
    special_tokens = {"<START>", "<END>", "<PAD>", "<UNK>", "<BAR>", "<A>", "<B>", "<C>", "<D>", "<I>"}
    new_prog = []
    for x in progression:
        if strip_special and x in special_tokens:
            continue
        m = re.match(r"^(\d+):(.*)$", x)
        if m:
            root_num, qual = m.groups()
            root_letter = NUM_TO_NOTE[root_num]
            new_prog.append(f"{root_letter}{qual}")
        else:
            new_prog.append(x)
    return new_prog


def format_bars(progression):
    """Format decoded progression grouped by <BAR> markers."""
    bars = []
    current_bar = []
    for x in progression:
        if x in {"<START>", "<END>", "<PAD>", "<UNK>"}:
            continue
        if x == "<BAR>":
            if current_bar:
                bars.append(" ".join(current_bar))
                current_bar = []
        elif re.match(r"^<.*>$", x):
            if current_bar:
                bars.append(" ".join(current_bar))
                current_bar = []
            bars.append(f"[{x.strip('<>')}]")
        else:
            m = re.match(r"^(\d+):(.*)$", x)
            if m:
                root_num, qual = m.groups()
                current_bar.append(f"{NUM_TO_NOTE[root_num]}{qual}")
            else:
                current_bar.append(x)
    if current_bar:
        bars.append(" ".join(current_bar))
    return " | ".join(bars)


if __name__ == "__main__":
    print("\nGenerated progression (clean chord list):")
    raw_prog = generate_chords(model, start_tokens=["<START>", "<A>"], temperature=0.8)
    print(decode_progression(raw_prog, strip_special=True))
    print("\nFormatted with bars:")
    print(format_bars(raw_prog))