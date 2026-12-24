# How close decoding is to the card's limit

A decode round reads every weight the draft and the verify pass need once from video memory. The card cannot finish the round
before those bytes have arrived, however fast its arithmetic is. That gives a lower bound on the time of a round:

```
shortest round = bytes read per round / measured read rate of the card
share reached  = shortest round / measured round
```

The arithmetic is not the bound at this width: a 16-row window needs a few percent of what the tensor cores can do in the
same time.

## The bytes

For the 30B NVFP4 pack and a draft tree of 16 rows:

| Part | Read per round |
| --- | --- |
| Verify: 52 layers and the output head | 14.91 GB |
| Draft: the DFlash 2 drafter, its inputs from the verify pass, and the head again | 2.46 GB |
| Sum | 17.37 GB |

The KV cache is left out, so the bound is a little lower than the true one, and more so in a long chat. Weights do not fit in
the card's L2 cache, so none of them can be kept there from one round to the next.

## The read rate

[`tools/limits/limits.cu`](../tools/limits/limits.cu) measures it on your card: each case reads a buffer much larger than the L2
cache, checks a checksum, runs for over a second, and prints the clocks and power during the run. It also measures the L2 and
the tensor cores in each number format. The build command is in its first lines. Use this measured rate, not the number on the
box: the data sheet's rate cannot be reached by any program.

## What the engine reaches

One chat, an int8 KV cache, 2K tokens of context, as shares of the bound above:

| | Share of the limit |
| --- | --- |
| Weight products (the part that reads the 17.37 GB) | 94% |
| The whole round, with attention, sampling and launches | 80% |

The rest of the round is attention over the KV cache (about 8% of it with the merge of its parts), the sampler and the gaps
between launches (under 1%). So a faster kernel can win at most about a fifth of a round. Past that, only fewer bytes per token
help: a smaller weight format, or a drafter whose guesses are kept more often.

**Tokens per second** is the number of tokens a round keeps divided by its time. The first factor depends on the text: code that is
copied keeps far more than free prose. Compare two builds on the time of a round, or on the same tokens, never on the speed of two
different replies.

## Prompts

Reading a prompt is limited by arithmetic, not by memory: thousands of positions share one read of the weights. The bound is
the multiply-adds of the weight products divided by the measured NVFP4 rate of `limits.cu`, before any attention. Attention
grows with the length of the prompt and takes most of the time of a long one.
