# How can one sentence produce several predictions at once?

I thought I had to feed the model four separate prefixes to predict 我, 是, 个 and 学. Lining up the inputs and training targets made the shift obvious.

| Current token | … | -> | 我 | 是 | 个 | 学 | 生 | 。 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Target | ignored | 我 | 是 | 个 | 学 | 生 | 。 | EOS |

During training I already have the reference translation. I can compute every prediction in parallel as long as each position cannot read its answer. Two masks do different jobs here.

- **The causal mask controls visibility.** Scores above the main diagonal become negative infinity before softmax. The row for 个 can read 个 and everything before it. It cannot read 学 yet.
- **The loss mask controls scoring.** Prompt labels before the arrow are set to `-100`. The first scored prediction comes from the arrow. English tokens still influence those predictions through attention and receive gradients.

Even with a batch size of one, the T dimension holds a prediction for every prefix.

## Following a token through the decoder

I add a sinusoidal position vector to each embedding. Position $t$ selects a row in the encoding table. The model width determines how many features that row contains. Pairs of features use sine and cosine at different frequencies, so adding the position signal preserves the shape of the input.

My decoder has three post-norm blocks. In each one, [self-attention](self-attention.md) exchanges information across positions. A shared feed-forward network then processes each position separately. Both updates have residual connections.

```python
x = ln1(x + dropout(attention_output))
x = ln2(x + dropout(ffn(x)))
```

All positions in a block read from the previous layer. Unlike an RNN, the block can process them without waiting for the previous position in the same layer. The output layer shares its weights with the embedding table and scores each vocabulary entry.

| Tensor | Shape in this run |
| --- | --- |
| Input IDs | (B, T) |
| Final hidden states | (B, T, 128) |
| Logits | (B, T, 3567) |
| Argmax IDs across all positions | (B, T) |

During generation I only have the prompt. I read the logits at the arrow, append the ID for 我, and use the row for 我 to predict 是. That one-token shift also tells me how to read [the attention maps](../../experiments/2026-12-transformer-from-scratch/). To see what the model read before writing 学 in 我是个学生。, I need the row for 个.
