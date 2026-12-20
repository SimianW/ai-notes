# TinyDecoderLM · English → Chinese

[CS479 notes](../../courses/CS479/) · [Model](src/model.py) · [Training and evaluation](src/run.py) · [Epoch log](results/loss.csv)

I built a small causal decoder to see how it uses English context to generate Chinese characters. It translated “I am a student” as 我是个学生。 A small change to the prompt exposed a more interesting question. How could one head give “four” 91.8% of its attention and still leave the number out?

## Reading the heatmaps

![Last-layer attention for I am a student](results/student.png)

Read across a query row to see how much weight each key receives. The script checks that each row sums to one and that the upper triangle is zero. In the first example, the row for 个 predicts 学. Heads 0 and 1 give “student” 44.9% and 46.4% respectively, while Head 3 gives 是 92.6%. The decoder can draw on both the English source and its own Chinese prefix.

![Last-layer attention for I am four students](results/four.png)

The notebook had a fixed plot title, so I regenerated both figures from the checkpoint using the actual inputs and outputs. In the rightmost panel, follow the “four” column down to the bright cell in the 我 row. At this point the model has written only 我 (“I”). It is choosing the next character.

| Prefix | Head 3 weight on “four” | Most likely next token | Probability of 四 | Rank of 四 out of 3,567 |
| --- | ---: | ---: | ---: | ---: |
| 我 | 91.80% | 是 (29.66%) | 0.004345% | 467 |
| 我是 | 75.66% | 学 (89.39%) | 0.000184% | 535 |

The row for 是 is where I would look for a number before “students.” The decoder takes the highest logit and commits to 学, the first character of 学生 (“student”).

### What happens between the two probabilities?

In [model.py](src/model.py), `weights @ V` mixes vectors over **positions**. At the bright cell, one head returns a 32-dimensional vector containing 0.918 times the contextual value at “four” plus the remaining weighted values. The two earlier blocks have already processed that position. Its value can carry several kinds of information.

The model concatenates four heads, applies `W_o`, adds residuals and passes through layer normalization and a feed-forward network. Finally `lm_head` scores 3,567 **vocabulary entries**. I applied softmax to these logits for the table. The generation loop uses `argmax` directly, which gives the same winner.

### What if I force this head to read only “four”?

I held the prefix 我是 fixed and changed just the final query of Head 3 immediately before the output projection. This leaves the other heads and model parameters unchanged. [Probe code](src/probe.py)

| Head 3 output | P(四) | P(学) |
| --- | ---: | ---: |
| Subtract the contribution from “four” without renormalizing | 0.000100% | 90.96% |
| Original weighted sum | 0.000184% | 89.39% |
| Use only the value at “four” | 0.000327% | 87.16% |

The contribution helps 四 slightly at this step. Even giving the entire head to “four” leaves 四 in 481st place. This isolates one path at one prediction. It cannot establish why the model learned this behavior or assign a fixed role to the head.

“I am four students” is an odd sentence, so I repeated the check on “I have four students.” After 我有 (“I have”), Head 3 gives “four” 70.14%. The model still prefers 学 (36.18%) over 四 (0.0314%).

### Changing only the number

I tried eight prompts of the form `I have [number] [noun].` Each token was in the vocabulary and each source sequence was absent from training.

| Number | students | apples |
| --- | --- | --- |
| two | 我有两个大学生。 | 我有两个苹果。 |
| three | 我有三个大学生。 | 我三个苹果。 |
| four | 我有学生。 | 我有苹果。 |
| five | 我有学生。 | 我有足球。 |

The model preserved the number in **4/8** prompts. Even when it got the count right, it narrowed “students” to “university students.” I would next check number–noun frequencies in training and try more sentence patterns before drawing a broader conclusion.

## Training dynamics

![Training and validation cross-entropy with the last five epochs enlarged](results/loss.png)

| Epoch | Training loss | Validation loss | Elapsed seconds |
| ---: | ---: | ---: | ---: |
| 1 | 9.607 | 4.585 | 12.2 |
| 5 | 2.732 | 2.534 | 54.6 |
| 10 | 1.802 | 1.937 | 112.5 |
| 14 | 1.553 | 1.889 | 157.2 |

By epoch 10, the model had achieved 98% of the observed validation loss reduction. The final 44.7 seconds reduced training loss by 0.249 and validation loss by 0.048. Epoch 14 still had the lowest validation loss. I would use 10 epochs for a quick architecture comparison.

The log averages batch means equally. Reweighting by the 2,914 valid target tokens gives a final validation cross-entropy of **1.825** and perplexity of **6.20**. Training averages also span changing parameters with dropout active, while validation uses the end-of-epoch model with dropout disabled.

## Greedy decoding on validation pairs

I generated up to 18 tokens per prompt and compared each output with its reference after removing whitespace and retaining punctuation. I checked for source overlap using lowercased English token sequences.

| English source | Exact matches | Rate |
| --- | ---: | ---: |
| Unseen in training | 27 / 289 | 9.34% |
| Seen in training | 1 / 24 | 4.17% |
| All | 28 / 313 | 8.95% |

The split operates on sentence pairs, so different translations can share an English source. Exact match penalizes valid alternatives, including small differences in wording. The 8.95% rate measures literal agreement with one reference. There was no independent test set.

| Input | Output | My reading |
| --- | --- | --- |
| Do you like music? | 你喜欢音乐吗？ | Preserves the question and object. |
| What is your name? | 你的名字？ | Understandable but terse, literally “Your name?” |
| She speaks English. | 她在英语。 | Keeps the subject and language but loses the verb “speak.” |

## Run locally

Adapted from my CS479 Lab 01 notebook. The lab supplied the translation pipeline. The model, checkpoint evaluation and diagnostic plots are organized here as standalone scripts.

- 854,016 parameters, 3 decoder blocks, 4 heads, width 128, FFN 256, sinusoidal positions, tied embeddings, dropout 0.1.
- Tatoeba EN–ZH subset, 13,808 training pairs, 313 validation pairs, 3,567 vocabulary entries. English words and punctuation, Chinese characters. Only target tokens and EOS contribute to the loss.
- AdamW, initial LR 0.0035, weight decay 0.01, cosine decay, batch size 96, gradient clipping at 1.0, seed 42.

From this directory, run the following to redraw the logged loss curve without model data.

```bash
python -m pip install -r requirements.txt
python src/plot_loss.py
```

For training, place the lab's UTF-8 tab-separated corpus (English then Chinese, no header) at `data/en_zh_tatoeba.tsv`. Run `python src/run.py --train` to train, save **over** `data/en_zh_ckpt.pt` and evaluate. Run `python src/run.py` to evaluate an existing checkpoint with its matching corpus. Install a CJK font such as Noto Sans CJK SC for Chinese plot labels. The original corpus and weights stay local. A different corpus or row order changes the split and vocabulary.

With the matching checkpoint and corpus in place, run `python src/run.py --probe` to reproduce the fixed-prefix comparisons without retraining or changing the checkpoint.
