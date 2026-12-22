# [ar] Attention Is All You Need

[ar] Ashish Vaswani Google Brain avaswani@google.com

## [ar] Abstract

[ar] The dominant sequence transduction models are based on complex recurrent networks. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German task and 41.8 on English-to-French after 3.5 days, with dropout {{MATH_001}}.

## [ar] 1 Introduction

[ar] Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. We train a GRU encoder with InfoNCE Loss.

:::prereq[d_k]
شرح d_k المبسط.
:::

:::prereq[RMSNorm]
شرح RMSNorm المبسط.
:::

:::prereq[InfoNCE Loss]
هذا المصطلح ضروري لفهم هذا الموضع من الورقة: Training objective. (InfoNCE Loss)
:::


[ar] Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states ht, as a function of the previous hidden state ht-1 and the input for position t. This inherently sequential nature precludes parallelization.

[ar] Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. The Transformer reaches 28.4 BLEU on WMT 2014 after 3.5 days on eight GPUs using tensor2tensor, compared with ConvS2S.

[ar] In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. Scaled Dot-Product Attention divides by {{MATH_002}} before the softmax, and masked logits are set to {{MATH_003}}. See https://github.com/tensorflow/tensor2tensor or mail avaswani@google.com for details. CJK_TRIGGER

:::prereq[Scaled Dot-Product Attention]
شرح Scaled Dot-Product Attention المبسط.
:::


{{FIG_001}}

[ar] As shown in Figure 1, the encoder maps inputs.

[ar] STRICT ARABIC-ONLY REMINDER: Output ONLY Arabic text and original English technical terms. NEVER output Chinese or CJK characters under any circumstances.

See Table 1 inline.

## [ar] 2 Model

### [ar] 2.1 Attention

[ar] We compute the attention function on a set of queries.

{{MATH_004}}

[ar] where k < n and the CJK caption appears.

{{TABLE_001}}

{{TABLE_002}}

## المراجع (References)

[1] Jimmy Lei Ba, Jamie Ryan Kiros. Layer normalization. arXiv:1607.06450, 2016.

[2] Dzmitry Bahdanau et al. Neural machine translation.

## [ar] Attention Visualizations Input-Input Layer5

{{FIG_002}}

{{FIG_003}}