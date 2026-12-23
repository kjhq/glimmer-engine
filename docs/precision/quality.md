# How quality is measured

Basalt scores a model against a stored full-precision reference, through the decode path that generates tokens.

## The quality suite

Quality is measured with the [quality suite](quality-suite.md): stored BF16 top-K log-probabilities on chat conversations the BF16
model wrote itself, scored through the engine's teacher-forced serve path (or llama.cpp for a GGUF). It reports mean KLD with
percentiles, top-1 agreement, the change in the top token's probability and the PPL ratio, each with a conversation-bootstrap
error bar, and compares two builds on the same rows in a paired mode.

Numerics changes: report these next to the previous build's, with the paired error bar. Bitwise-neutral changes: show
[greedy identity](#greedy-identity).

## Greedy identity

Forced-window identity (the same window width must give the same rows):

```sh
python3 tools/ppl_gate.py --model PACK.basalt --engine-bin bin/basalt --base BASE.kld --chunks 20 --t {1|3|7} --out DIR --kv int8
python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR7/rows.tsv
```

Drafting on and off, token by token: one engine session per configuration over `--serve`:

```sh
bin/basalt --serve --model MODEL.basalt {--spec 0 | --spec 16} --kv int8 --max-context 8192
```

After `READY`, `GEN 256 temperature=0 ID,ID,...` on stdin returns `T ID` lines and ends with `DONE`; `QUIT` ends the session. Compare per position.

Batch slots against solo requests, one build: each fixture prompt solo, alone in every slot, and all prompts together
with the prompt-to-slot order rotated, token by token against the solo run (drafting off):

```sh
python3 tools/greedy_identity.py --slots bin/basalt --model PACK.basalt -- --kv int8
```

A row's bits do not depend on its slot, its place in the window or the window's width, solo or batched. What can differ
is the prompt read: a solo request reads a part of up to `--short-read` tokens through decode windows, a slot reads it
batched, and the two are different computations. The check therefore runs
with `--short-read 0`.

`--prompt-cache-every` adds stops inside a long message, and where a read is cut decides how it rounds. A read resumed at a stop
gives the same rows as a fresh read with the same stops, not always the rows of one read whole; which stops a read gets depends on
what was cached before it.

## Wikitext KLD

Wikitext KLD scores wikitext-2 against a llama.cpp KL-divergence base.
The [quality suite](quality-suite.md) is the preferred method for measuring a model's quality, and the numbers on the
[Muse Glimmer page](museglimmer.md) come from it; wikitext KLD remains valid for quick checks.

### The gate

`basalt-bench --kld --kld-base FILE` runs the gate. `tools/ppl_gate.py` runs it offline against a built engine ([make a reference](#the-bf16-reference)).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--kld-t` tokens (default 3). The window tokens are the
  reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Coverage:** the 256-token prefill halves run the prompt path for that length only; longer prompt chunks are measured with the
  quality suite.
- **Determinism:** two runs of one build match row for row.

### The BF16 reference

A score is against the original model in BF16. This page lists no wikitext base for Muse Glimmer; make one from a BF16 GGUF with a
llama.cpp build that supports the model:

```sh
llama-perplexity -m MODEL-BF16.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base BASE.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99
```

A quantized base is not a reference: it adds its own rounding to every score.
