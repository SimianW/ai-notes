# TinyDecoderLM · English → Chinese

[CS479 学习记录](../../courses/CS479/) · [模型实现](src/model.py) · [训练与复评](src/run.py) · [14 轮原始数据](results/loss.csv)

我想知道，手写的 causal self-attention 能不能在一个小翻译任务里学会利用英文上下文？模型把 **I am a student** 译成了 **我是个学生。** 但换几个词之后，我发现它有时看到了关键信息，译文里却没留下来。

## 训练到哪一轮还在进步？

![训练与验证交叉熵，右图放大最后五轮](results/loss.png)

| Epoch | Train loss | Val loss | 累计秒数 |
| ---: | ---: | ---: | ---: |
| 1 | 9.607 | 4.585 | 12.2 |
| 5 | 2.732 | 2.534 | 54.6 |
| 10 | 1.802 | 1.937 | 112.5 |
| 14 | 1.553 | 1.889 | 157.2 |

第 10 轮时，验证损失已经完成全程降幅的约 98%。再花 44.7 秒，训练损失下降了 0.249，验证损失只下降 0.048。最后一轮仍是验证损失最低的一轮，没有出现持续反弹。下次快速试架构，我会先跑 10 轮，再决定是否继续。

日志里的 loss 是各 batch 交叉熵的简单平均。用末轮 checkpoint 重新计算，按 2,914 个有效目标 token 加权，平均交叉熵是 **1.825**，对应 perplexity **6.20**。两种平均方式对大小不同的 batch 赋权不同。训练损失还混合了整轮中不断更新的参数，验证则使用轮末参数并关闭 dropout。

## 真正让模型自己往下写

我用 greedy decoding 逐句生成，最多 18 个新 token。下面按英文小写分词序列是否在训练中出现过分组，逐条比较生成文本和去空白后的参考译文，保留标点。

| 验证样本 | 完全匹配 | 比例 |
| --- | ---: | ---: |
| 英文分词序列未见过 | 27 / 289 | 9.34% |
| 英文分词序列出现过 | 1 / 24 | 4.17% |
| 全部 | 28 / 313 | 8.95% |

原始划分按句对进行，同一句英文可能有不同译法。24 条源句重叠说明验证集并非全部由新输入组成。完全匹配要求逐字一致，换个量词也可能失分，因此 **8.95% 不能当作翻译正确率**。这里没有独立测试集。

| 输入 | 模型输出 | 我的判断 |
| --- | --- | --- |
| Do you like music? | 你喜欢音乐吗？ | 保留了问句和宾语。 |
| What is your name? | 你的名字？ | 能懂，语气比较省略。 |
| She speaks English. | 她在英语。 | 主语和语言都对，但缺少“说”这个动作。 |

## 从两张热力图看一个反例

![单数学生句的末层四个 head](results/student.png)

横轴是 key，纵轴是 query。每行权重之和为 1，右上三角全部为零，这两点都在脚本中检查过。读图时记得往前移一格，**“个”这一行在预测“学”**。Head 0 和 Head 1 在这行分别给 student 约 44.9% 和 46.4% 的权重。Head 3 却把 92.6% 给了“是”。各个 head 可以同时利用英文和已经生成的中文。

![替换为 four students 后重新生成的末层热力图](results/four.png)

原 notebook 的图标题是固定字符串。这里从 checkpoint 分别重跑两句，直接用实际输入和输出生成标题。第二句 **I am four students** 本身就不自然，只适合作为扰动。模型输出“我是学生。”，Head 3 在“我”这一行给 four 的权重高达 **91.8%**。这个数反映单个 head 在预测“是”前如何混合 value，后面还有其他 head、残差、前馈网络和词表投影。凭一个亮点无法认定某个词会被翻译出来。

### 换成自然句子再试一次

固定句型 `I have [number] [noun].`。下表八条英文分词序列都没在训练中出现过，所有输入词都在词表中。

| Number | students | apples |
| --- | --- | --- |
| two | 我有两个大学生。 | 我有两个苹果。 |
| three | 我有三个大学生。 | 我三个苹果。 |
| four | 我有学生。 | 我有苹果。 |
| five | 我有学生。 | 我有足球。 |

只看数字，保留了 **4/8**。即使数量对了，students 被缩窄成“大学生”，也会多出原文没有的信息。我会优先检查训练集中各数字和名词的共现频次，再换更多句型复测。这八句还不足以确定原因。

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
