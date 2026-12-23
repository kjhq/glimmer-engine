"""Shared helpers for quality suite v2: the role codes of a reference's tokens and the smoke slice."""

# role codes per token: 0 = BOS/none, 1 = assistant (generated, scored headline), 2 = user/system/template/tool-response
ROLE_ASSISTANT, ROLE_OTHER = 1, 2


def smoke_convs(conv_off, stride=20, max_len=5000):
    """--smoke: a fixed deterministic slice of the corpus, every `stride`-th conversation shorter than max_len tokens
    (the corpus is ordered chat, code, reasoning, multilingual, tools, long, so this mixes the kinds)."""
    n = len(conv_off) - 1
    return [c for c in range(n) if c % stride == 0 and conv_off[c + 1] - conv_off[c] < max_len]
