# CS479 · From self-attention to translation

I could follow the matrix multiplication on the slides, but I still had a question. Once I have $AV$, how far am I from writing the first Chinese character, 我 (“I”)? I also kept picturing four next-token predictions as four copies of a sentence with different endings. I decided to follow one sentence from token IDs to a translation and see where each prediction happens.

| Study notes | Question |
| --- | --- |
| [Lecture 20 · Self-attention](../../topics/transformers/self-attention.md) | What does one row select? Why do four heads share a single projection layer? |
| [Lecture 21 · Transformer](../../topics/transformers/transformer.md) | How do positions, residuals and masks fit together? Why can training run in parallel? |
| [Lab 01 · TinyDecoderLM](../../experiments/2026-12-transformer-from-scratch/) | Why does the decoder give “four” so much attention and still leave it out? |

These notes draw on my two lectures, study discussions and Lab 01. I kept the lab’s translation pipeline and added checkpoint evaluation, a check for overlapping source sentences, and experiments with numbers.
