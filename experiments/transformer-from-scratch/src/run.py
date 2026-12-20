import math
import torch
from model import TinyDecoderLM
import sys
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch.nn.functional as F

DATA_PATH = Path("data/en_zh_tatoeba.tsv")
CKPT_PATH = Path("data/en_zh_ckpt.pt")

def tok_en(s: str) -> list[str]:
    return re.findall(r"[a-z']+|[.,!?;]", s.lower())

def tok_zh(s: str) -> list[str]:
    return [ch for ch in s.strip() if not ch.isspace()]

raw_pairs = [
    tuple(line.split("\t"))
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines()
    if "\t" in line
]

# Keep short-to-medium everyday sentences with good token frequency
cands = []
for en, zh in raw_pairs:
    ew, zc = tok_en(en), tok_zh(zh)
    if 2 <= len(ew) <= 8 and 2 <= len(zc) <= 14:
        cands.append((en, zh, ew, zc))

en_cnt = Counter(w for _, _, ew, _ in cands for w in ew)
zh_cnt = Counter(c for _, _, _, zc in cands for c in zc)

filtered = [
    (en, zh, ew, zc)
    for en, zh, ew, zc in cands
    if all(en_cnt[w] >= 4 for w in ew) and all(zh_cnt[c] >= 4 for c in zc)
]

# Hold out iconic sentences so we can test genuine generalization!
HOLDOUT_EN = {
    "i am a student.",
    "you are a student.",
    "he is my friend.",
    "i like apples.",
    "where are you going?",
    "what is your name?",
    "thank you very much.",
    "i don't know.",
    "she speaks english.",
    "it is very cold today.",
    "i love you.",
    "he is a good teacher.",
    "do you like music?",
}

random.seed(42)
val_pairs, train_pairs = [], []
for item in filtered:
    if item[0].lower() in HOLDOUT_EN:
        val_pairs.append(item)
    else:
        train_pairs.append(item)

random.shuffle(train_pairs)
val_pairs.extend(train_pairs[:300])
train_pairs = train_pairs[300:]

SPECIALS = ["<pad>", "<bos>", "translate", "->", "<eos>", "<unk>"]
vocab = list(SPECIALS)
seen = set(vocab)
for _, _, ew, zc in train_pairs:
    for tok in ew + zc:
        if tok not in seen:
            seen.add(tok)
            vocab.append(tok)

stoi = {t: i for i, t in enumerate(vocab)}
itos = {i: t for i, t in enumerate(vocab)}
PAD, BOS, TRANS, ARROW, EOS, UNK = range(6)

def encode_pair(ew: list[str], zc: list[str]) -> tuple[list[int], list[int]]:
    prompt = [BOS, TRANS] + [stoi.get(w, UNK) for w in ew] + [ARROW]
    target = [stoi.get(c, UNK) for c in zc] + [EOS]
    seq = prompt + target
    x = seq[:-1]
    y = [-100] * (len(prompt) - 1) + target  # loss only on Chinese target + <eos>
    return x, y

train_data = [encode_pair(ew, zc) for _, _, ew, zc in train_pairs]
val_data = [encode_pair(ew, zc) for _, _, ew, zc in val_pairs]
MAX_LEN = max(len(x) for x, _ in train_data + val_data) + 8

print(f"Dataset ready: train={len(train_data):,}, val={len(val_data):,}, vocab={len(vocab):,}, max_len={MAX_LEN}")
print("Example:", train_pairs[0][0], "->", train_pairs[0][1])

def make_bucketed_batches(data, batch_size: int = 96, shuffle: bool = True):
    """Group similar-length sequences to minimize <pad> waste on CPU."""
    items = list(data)
    if shuffle:
        random.shuffle(items)
        # Sort within chunks of 16 batches so padding stays minimal while keeping stochasticity
        chunk = batch_size * 16
        ordered = []
        for i in range(0, len(items), chunk):
            ordered.extend(sorted(items[i : i + chunk], key=lambda p: len(p[0])))
        batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
        random.shuffle(batches)
    else:
        items.sort(key=lambda p: len(p[0]))
        batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    for batch in batches:
        L = max(len(x) for x, _ in batch)
        X = torch.full((len(batch), L), PAD, dtype=torch.long)
        Y = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            X[i, : len(x)] = torch.tensor(x)
            Y[i, : len(y)] = torch.tensor(y)
        yield X, Y

torch.manual_seed(42)
model = TinyDecoderLM(
    vocab_size=len(vocab),
    d_model=128,
    num_heads=4,
    num_layers=3,
    d_ff=256,
    max_len=MAX_LEN,
    dropout=0.1,
    pad_idx=PAD,
)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


if "--train" in sys.argv:
    EPOCHS = 14
    BATCH_SIZE = 96
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_steps = 0.0, 0
        for X, Y in make_bucketed_batches(train_data, batch_size=BATCH_SIZE, shuffle=True):
            logits, _ = model(X)
            loss = F.cross_entropy(logits.reshape(-1, len(vocab)), Y.reshape(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
            tr_steps += 1
        scheduler.step()

        model.eval()
        va_loss, va_steps = 0.0, 0
        with torch.no_grad():
            for X, Y in make_bucketed_batches(val_data, batch_size=128, shuffle=False):
                logits, _ = model(X)
                va_loss += F.cross_entropy(logits.reshape(-1, len(vocab)), Y.reshape(-1), ignore_index=-100).item()
                va_steps += 1

        print(
            f"Epoch {epoch:2d}/{EPOCHS} | train_loss={tr_loss/tr_steps:.3f} "
            f"| val_loss={va_loss/va_steps:.3f} | elapsed={time.time() - t0:.1f}s"
        )

    CKPT_PATH.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, CKPT_PATH)
    print(f"Saved checkpoint to {CKPT_PATH}")
else:
    saved = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    assert saved["vocab"] == vocab
    model.load_state_dict(saved["state_dict"])

@torch.no_grad()
def translate(en_sentence: str, max_new_tokens: int = 18, return_trace: bool = False):
    model.eval()
    s = en_sentence.strip()
    # Most Tatoeba sentences end with ., ?, or ! — append "." if user omitted punctuation
    if s and s[-1] not in ".!?":
        s = s + "."
    ids = [BOS, TRANS] + [stoi.get(w, UNK) for w in tok_en(s)] + [ARROW]
    last_weights = None
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long)
        logits, last_weights = model(x)
        next_id = logits[0, -1].argmax().item()
        if next_id == EOS:
            break
        ids.append(next_id)

    arrow_pos = ids.index(ARROW)
    zh_out = "".join(itos[i] for i in ids[arrow_pos + 1 :])
    if return_trace:
        # Re-run once on full generated sequence so attention covers every generated token
        x = torch.tensor([ids], dtype=torch.long)
        _, full_weights = model(x)
        tokens = [itos[i] for i in ids]
        return zh_out, tokens, full_weights[0]  # (H, T, T)
    return zh_out
if "--probe" in sys.argv:
    from probe import probe
    probe(model, stoi, itos, tok_en)
    sys.exit(0)

import matplotlib.pyplot as plt
from matplotlib import font_manager
from collections import defaultdict

out = Path("results")
out.mkdir(exist_ok=True)
train_sources = {tuple(row[2]) for row in train_pairs}
matches = defaultdict(list)
for en, zh, ew, zc in val_pairs:
    pred = translate(en)
    matches[tuple(ew) in train_sources].append(pred == "".join(zc))
for seen, values in matches.items():
    print("Source seen:", seen, "exact matches:", sum(values), "/", len(values))

for sentence in sorted(HOLDOUT_EN):
    print(sentence, translate(sentence), tuple(tok_en(sentence)) in train_sources)

fonts = {f.name for f in font_manager.fontManager.ttflist}
for font in ["Noto Sans CJK SC", "Noto Sans CJK HK", "Microsoft YaHei", "Droid Sans Fallback"]:
    if font in fonts:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        break
for label, sentence in [("student", "I am a student"), ("four", "I am four students")]:
    answer, tokens, weights = translate(sentence, return_trace=True)
    print(sentence, answer, tokens)
    assert weights.triu(1).count_nonzero() == 0
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]))
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for h, ax in enumerate(axes):
        m = ax.imshow(weights[h].numpy(), vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"Head {h}")
        ax.set_xticks(range(len(tokens)), tokens, rotation=60, ha="right")
        ax.set_yticks(range(len(tokens)), tokens if h == 0 else [])
        ax.set_xlabel("Key")
        if not h:
            ax.set_ylabel("Query")
        print(h, [(tokens[i], tokens[row.argmax()], round(row.max().item(), 3))
                  for i, row in enumerate(weights[h]) if i >= tokens.index("->")])
    fig.colorbar(m, ax=axes, shrink=0.7)
    fig.suptitle(f"{sentence} → {answer}", fontsize=16)
    fig.savefig(out / f"{label}.png", dpi=140)
    plt.close(fig)


with torch.no_grad():
    total, count = 0.0, 0
    for X, Y in make_bucketed_batches(val_data, batch_size=128, shuffle=False):
        logits, _ = model(X)
        total += F.cross_entropy(logits.flatten(0, 1), Y.flatten(), reduction="sum").item()
        count += int((Y != -100).sum())
    print("Target tokens, mean CE, perplexity:", count, total/count, math.exp(total/count))

for noun in ["students", "apples"]:
    for number in ["two", "three", "four", "five"]:
        s = f"I have {number} {noun}."
        print(s, translate(s), tuple(tok_en(s)) in train_sources, set(tok_en(s)) - set(vocab))
