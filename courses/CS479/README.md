# CS479 · 从 self-attention 到英中翻译

我想弄清楚一件事：算完 $AV$，距离模型真的写出一个“我”还有多远？讲义里的矩阵乘法我可以跟下来，但一打开代码，我还是会把“同时做四个预测”想成“把四个前缀分成四个 batch”。所以我把问题缩小到一句话，跟着它从 token ID 走到译文。

| 学习顺序 | 我想弄清楚的问题 |
| --- | --- |
| [Lecture 20 · Self-attention](../../topics/transformers/self-attention.md) | 一行权重在选什么？四个 head 为什么只看到一个 W_q？ |
| [Lecture 21 · Transformer](../../topics/transformers/transformer.md) | 位置、残差和 mask 各管什么？训练和生成怎么接起来？ |
| [Lab 01 · TinyDecoderLM](../../experiments/transformer-from-scratch/) | 看见 four 和译出“四”之间，差了什么？ |

这份记录综合了两讲的课堂笔记、学习讨论和自己完成的 Lab 01。实验沿用 lab 的数据处理与训练框架，另加了 checkpoint 复评、源句重叠检查和数字替换测试。
