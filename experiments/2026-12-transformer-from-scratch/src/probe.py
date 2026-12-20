"""Intervene on one head at the last query of a fixed prefix."""
import torch


@torch.no_grad()
def probe(model, stoi, itos, tok_en):
    model.eval()
    attn = model.blocks[-1].attn
    h = 3
    width = attn.d_head
    cols = slice(h * width, (h + 1) * width)
    for sentence, prefix in [
        ("I am four students.", "我"),
        ("I am four students.", "我是"),
        ("I have four students.", "我有"),
    ]:
        tokens = ["<bos>", "translate", *tok_en(sentence), "->", *prefix]
        x = torch.tensor([[stoi[t] for t in tokens]])
        j = tokens.index("four")
        _, weights = model(x)
        alpha = weights[0, h, -1, j]
        print(sentence, prefix, "original attention", alpha.item())
        values = []

        def capture_value(module, args, output):
            values.append(output[0, j, cols].clone())

        def edit_head(module, args):
            merged = args[0].clone()
            if mode == "remove":
                # Subtract this term only. Leave all other coefficients unchanged.
                merged[0, -1, cols] -= alpha * values[-1]
            elif mode == "only":
                merged[0, -1, cols] = values[-1]
            return (merged,)

        capture = attn.W_v.register_forward_hook(capture_value)
        edit = attn.W_o.register_forward_pre_hook(edit_head)
        try:
            for mode in ("original", "remove", "only"):
                logits, _ = model(x)
                p = logits[0, -1].softmax(-1)
                target = p[stoi["四"]]
                rank = int((p > target).sum()) + 1
                print(mode, itos[int(p.argmax())], float(p.max()), "P(四)", float(target), "rank", rank)
        finally:
            capture.remove()
            edit.remove()
