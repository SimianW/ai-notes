# What do I have after computing AV?

I could calculate how much attention each word received. What puzzled me was why I still needed so many layers after multiplying those weights by V.

The prompt in my translation experiment is `<bos> translate i am a student . ->`. I’ll start with just the arrow position because the model uses it to predict the first Chinese character.

## Read one row

I add positional encodings to the token embeddings to get $X$. Three learned projections turn $X$ into queries, keys and values. The query at the arrow compares itself with each key. The resulting scores decide how much of each value to mix into the output.

$$
A=\mathrm{softmax}_{\mathrm{row}}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),\qquad h_i=\sum_j A_{ij}v_j
$$

Fixing the query leaves a row of possible keys, which is why I use `softmax(dim=-1)`. Scaling by $\sqrt{d_k}$ helps keep dot products from growing too large as the head width increases. Each head here has 32 dimensions, so the divisor is $\sqrt{32}$. The causal mask $M$ excludes future positions.

In the [last-layer heatmap](../../experiments/2026-12-transformer-from-scratch/results/student.png), Head 2 gives “student” 79.5% of the arrow row. Its output includes $0.795v_{student}$ plus contributions from other positions. Two previous blocks have already given that value some context. The 79.5% tells me how the head mixes vectors. To find the probability of a Chinese character, I still need the vocabulary scores.

## Why is there only one W_q for four heads?

I initially pictured Q as `(heads, T, d_head)`. That works for one sentence. In code I keep the batch dimension and pack the four sets of projection weights into a single linear layer. Each head gets its own slice of the output.

```text
X                 (B, T, 128)
W_q(X)            (B, T, 128)
view              (B, T, 4, 32)
transpose(1, 2)   (B, 4, T, 32)
Q @ Kᵀ            (B, 4, T, T)
A @ V             (B, 4, T, 32)
```

Each head sees all T positions. I transpose back and concatenate the four outputs to recover 128 features per position. Even though the width already matches the residual stream, $W_o$ can still learn how to combine features across heads.

Now I have an update for each position. [How does that become the next character?](transformer.md)
