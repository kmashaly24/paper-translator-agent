# [ar] الانتباه هو كل ما تحتاجه

## الملخص

يحقق نموذج Transformer قيمة 28.4 BLEU على WMT 2014 بعد 3.5 أيام على ثماني GPUs باستخدام tensor2tensor و ConvS2S.
راجع https://github.com/tensorflow/tensor2tensor أو راسل avaswani@google.com للمزيد. القيمة 1,000,000 و v2.1.0 و 8xP100.

:::prereq[GRU]
وحدة تكرارية ذات بوابات (GRU) تستخدم في المرمّز & تقلل التعقيد.
:::

{{FIG_001}}

نلاحظ أن k < n وأن n > 0 دائماً، و &lt;b&gt; ليست وسماً، و &amp;lt; مزدوجة الهروب. انظر {{TABLE_001}} في النص.

{{TABLE_001}}

{{TABLE_002}}

{{MATH_001}}

المعادلة المضمنة {{MATH_002}} داخل السطر.

{{MATH_002}}

{{FIG_404}}

| عمود | قيمة |
| --- | --- |
| BLEU | 28.4 |

`code_span(x)` و **نص عريض** و *مائل*.

## المراجع (References)

[1] Jimmy Lei Ba, Jamie Ryan Kiros. Layer normalization. arXiv:1607.06450, 2016.

[2] Dzmitry Bahdanau et al. Neural machine translation &amp; alignment.

## تصورات الانتباه

{{FIG_002}}

ملحق يذكر Layer5 و ByteNet.
