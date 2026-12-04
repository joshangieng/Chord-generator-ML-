import ast
import random
import pandas as pd
import torch
import torch.nn as nn

# 0. Reproducibility seed
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# 1. Load sequences from chords(4).csv (falls back to chords.csv if needed)
df = pd.read_csv("chords.csv")

sequences = []
for raw_seq in df["standard_chords"]:
      tokens = ast.literal_eval(raw_seq)
      sequences.append(tokens)

# 2. Build tok2id and id2tok
special_tokens = ["<PAD>", "<UNK>"]
unique_tokens = set()
for seq in sequences:
    for tok in seq:
        unique_tokens.add(tok)

vocab = special_tokens + sorted(unique_tokens)
tok2id = {tok: idx for idx, tok in enumerate(vocab)}
id2tok = {idx: tok for idx, tok in enumerate(vocab)}

pad_id = tok2id["<PAD>"]
unk_id = tok2id["<UNK>"]

# 3. Encode token lists into integer tensors
encoded_seqs = []
for seq in sequences:
    ids = [tok2id.get(tok, unk_id) for tok in seq]
    if len(ids) >= 2:
        encoded_seqs.append(torch.tensor(ids, dtype=torch.long))

# 4. Shuffle and split into Train (85%) / Validation (15%)
random.shuffle(encoded_seqs)
split_idx = int(0.85 * len(encoded_seqs))
train_seqs = encoded_seqs[:split_idx]
val_seqs = encoded_seqs[split_idx:]


# 5. Next-Token LSTM Model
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


# 6. Training setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"Training on device: {device} | Vocab size: {len(vocab)} | "
    f"Train seqs: {len(train_seqs)} | Val seqs: {len(val_seqs)}"
)

embed_dim = 64
hidden_dim = 128
num_layers = 2
dropout = 0.2

model = ChordLSTM(
    vocab_size=len(vocab),
    embed_dim=embed_dim,
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    pad_id=pad_id,
    dropout=dropout,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

# 7. Training loop with Early Stopping
epochs = 100
patience = 7
best_val_loss = float("inf")
counter = 0
checkpoint_path = "chord_lstm_checkpoint.pt"

for epoch in range(epochs):
    model.train()
    train_loss = 0.0

    # Shuffle training sequences each epoch
    epoch_train_seqs = list(train_seqs)
    random.shuffle(epoch_train_seqs)

    for seq in epoch_train_seqs:
        seq = seq.to(device)
        x = seq[:-1].unsqueeze(0)  # input: all tokens except last
        y = seq[1:].unsqueeze(0)   # target: all tokens except first

        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.view(-1, len(vocab)), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for seq in val_seqs:
            seq = seq.to(device)
            x = seq[:-1].unsqueeze(0)
            y = seq[1:].unsqueeze(0)
            logits, _ = model(x)
            loss = criterion(logits.view(-1, len(vocab)), y.view(-1))
            val_loss += loss.item()

    avg_train_loss = train_loss / len(train_seqs)
    avg_val_loss = val_loss / len(val_seqs)

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f}"
    )

    # Save checkpoint ONLY when validation loss improves
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        counter = 0
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "tok2id": tok2id,
            "id2tok": id2tok,
            "vocab_size": len(vocab),
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "pad_id": pad_id,
            "unk_id": unk_id,
            "best_val_loss": best_val_loss,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"  --> Saved new best model (Val Loss: {best_val_loss:.4f})")
    else:
        counter += 1
        if counter >= patience:
            print(
                f"Early stopping triggered at epoch {epoch + 1}. "
                f"Best Val Loss: {best_val_loss:.4f}"
            )
            break