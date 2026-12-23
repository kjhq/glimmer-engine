# GPUs

Three settings say how a run uses its cards. The engine never picks a mode or a cut for you: `gpu-mode` decides, `gpu-share` sets
the proportions, and a mode Muse Glimmer does not run, or a card that would hold nothing, is refused with the reason before the load.

They mean the same in the server (`"gpu"`, `"gpu-mode"` and `"gpu-share"` in a model entry, or `--gpu`, `--gpu-mode`, `--gpu-share`),
in `basalt` itself and in `basalt-bench`. The server also supports `gpu-mode pool`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | a number (`0`), a list (`0,1`, `1,0,2`) or `all` | GPU 0 alone; one warning at start names the other visible cards (only when `gpu` is unset) |
| `gpu-mode` | `split` (up to 8 cards), `pool` (server) | none; required when `gpu` names two or more cards, an error with one |
| `gpu-share` | one positive number per card, in the order of `gpu` (`3,1`) | none ([shares](#shares)); an error with one card |

- Cards are numbered as `nvidia-smi` numbers them. The first card listed is the main card; `all` is every visible card in order, so
  GPU 0 is the main card. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list.
- Every card must be Blackwell (sm_120).
- A number past the visible cards or a card listed twice stops the start with an error.
- **Idle cards:** with `gpu` unset and more cards visible, the engine warns once at start (`GPU 1 (RTX 5060 Ti) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`), in the CLI, the server and the bench. It is a warning, not an error. Naming a
  card (`gpu 0`) is a choice and prints nothing.
- **Refused values:** `gpu: auto`, a `gpu` list without a `gpu-mode`, and per-card tuning flags are errors, with the
  valid forms in the message ([upgrading](../changelog/0.5.7.md#upgrading)).

The start prints the cards, the mode and the shares in one line before the load and each card's part after it. The direct engine's `--gpu-plan` checks the model's modes,
prints the choice and shares as one JSON object, and exits. The `basalt serve` subcommand starts the Python server.

### What fits: the plan's memory section

`--gpu-plan` also dry-runs the start's memory on the chosen cards: it opens a context on each card to read its free memory, reads
the pack's header, metadata and small sections, and lays out what the start
would place there with the same sizes the start uses. No weight is read, so the plan works on a pack that holds only those
ranges. Pass the flags you would start with (`--max-context`, `--kv`, `--gpu`, `--gpu-mode`, `--vram-reserve-mib`); the plan
answers for them, and for every `--kv` value gives the largest context that starts.

To plan the dynamic image reader, add the bare engine switch `--vision`. The server launcher spells it `--vision dynamic`.

```
basalt --model pack.basalt --serve --kv int8 --max-context 262144 --gpu 1 --gpu-plan
```

The answer's `memory` section, bytes throughout:

| Field | Meaning |
| --- | --- |
| `kv`, `context` | The `--kv` value and context planned: the flags', or the model's defaults. |
| `verdict` | `fits`: it starts and stays on the cards with the whole context in use. `no`: the start refuses. |
| `why` | For `no`, what is short, in the start's own words. |
| `cards[]` | Each card in the start's order: `device` (the start's CUDA number, 0 the main card), `visible` (its place in the plan's `cards` list), `role` (`main`, or `split` for a card that runs later layers). |
| `free`, `total` | The card's memory as read before the start, `free` with `reclaimed`. |
| `reclaimed` | What `--plan-reclaim-mib` counted free on the card on top of the driver's figure (0 without it). |
| `reserve` | What the start keeps free on it: the VRAM reserve, and for a KV pool the spare it leaves beside it. |
| `weights` | The weights and what the start makes of them: the head, the drafter. |
| `kv.bytes`, `kv.per_token`, `kv.full` | The KV the start backs, what one more position adds, and the whole context's. A KV pool backs nothing at start and grows as a conversation does. With `--kv-pool full` or a count of tokens (and `--max-running` slots) the start holds the floor up front, so `kv.bytes` is that floor on each card, laid out as the start lays it out: `full` is every slot at the whole context (`kv.full` for one slot), a count is whole conversations of the context and the rest in one. The verdict and `largest_context` are counted after it, and a floor the card cannot hold is verdict `no` with the start's own refusal and the count of tokens that does fit. |
| `workspace` | The prompt and decode-window buffers held beside the caches. |
| `runtime` | What the start allocates beside the caches: graphs, the CUDA runtime's own memory, the mapping of page-locked RAM, what the first requests add. |
| `vision` | The image encoder on the card. |
| `used` | The card's memory the start takes: `weights`, `kv.bytes`, `workspace`, `runtime` and `vision`. |
| `host.pinned`, `host.total`, `host.available` | Page-locked buffers (the checkpoint pool among them), the sum, and the RAM available before the start. |
| `largest_context` | For each `--kv` value the model takes: the largest context (in steps of 1024) that starts (`starts`). 0: none. |

The dry run covers one card, and a split over any number of cards at the start's cut (the main card filled first), each card's
layers, weights and cells. The expert fields of the answer are 0: the model is dense.
The plan of a split is the start's cut: a card's `kv` is the cells the cut makes room for, which the start backs as conversations
use them.

#### A start that replaces a running server

A server already running on the cards holds memory that its own restart frees. To plan the start that replaces it, pass that
memory per card with `--plan-reclaim-mib`, in MiB and by `--gpu` number; the plan counts it as free everywhere it reads a card's
free memory (the cards' figures, the verdict, `largest_context`, the split's cut), up to the card's total, and reports it per card
as `reclaimed`. The memory a server's processes hold is in `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory`.

```
basalt --model pack.basalt --serve --kv int8 --gpu 0,1 --gpu-mode split --plan-reclaim-mib 0:21504,1:3100 --gpu-plan
```

A card the plan does not use is left out; the flag is refused without `--gpu-plan`.

## Modes

- **split:** the layers are divided between the cards in order; each card holds its layers' weights and their KV cache, and a window
  or prompt chunk crosses from one card to the next ([split mode](#split-mode)).
- **pool:** one engine per card behind one address ([request pooling](#request-pooling)). Server only.

`peer` and `tensor`, which upstream runs on other models, are refused. More cards than a mode takes is refused with the most it
takes. One mode per run.

## Request pooling

With `basalt serve --gpu 0,1 --gpu-mode pool`, the server runs one single-GPU engine per selected card. In a config file
set `"gpu": "0,1", "gpu-mode": "pool"` in the model entry. `gpu: all` uses every visible card. Each card needs room for
its own model and KV cache. The slot limit `max-running` applies per replica; a list gives each card its own, in the
order of `gpu` (`"max-running": "16,8"` runs 16 slots on the first card and 8 on the second), for cards of different
sizes. Pool mode has no `gpu-share` setting. A cold pool load may start its replicas at once (Linux, when memory
headroom covers a private copy per replica); otherwise replicas load one after another, as before.

Clients use the same model alias for every request. The server sends each request to the least full replica (its
outstanding requests over its slots; with equal slots, the one with the fewest) when it has no affinity, and among
replicas with room it prefers one that is reading no prompt: an engine reads one prompt at a time, so a request sent to a
reading replica waits for that read even with free slots. A session ID keeps the conversation on the last replica that served it.
Without a session ID, the default is to prefer the replica with the longest recently seen prompt prefix, unless that
replica is reading a prompt and another with room is not. Both preferences use a
less busy replica when the preferred replica is full and the other has room. Replicas tied on both load and slot count take turns receiving new session IDs.
When every replica is full, a request waits in the server's queue without a replica and takes the first slot that frees:
on its preferred replica when that one has room, else on the replica that freed it.

With `--pool-spread` (config `"pool-spread": true` in `server`), requests without a session ID go to a replica with
room, one reading no prompt first, then the one with the fewest outstanding requests. If those are equal, the longest
shared prefix still wins. Session routing
uses the same policy with or without this option. Spreading can require reading a prompt again on a colder replica.

Each response is generated on one GPU. `/metrics` reports the aggregate generation rate and each replica's GPU and
state. When the router switches to another configured model, it waits for requests on every replica to finish.

## Shares

Give one positive decimal weight per card. The engine reduces the ratio to whole numbers before normalizing the shares
to sum to 1. Equivalent inputs such as `91,37` and `9.1,3.7` therefore give the same layer cut even at a rounding boundary.
Shares stay fixed for the run.

A share divides each card's bytes: its layers' weights plus their KV at the context and slots, and what the card holds whatever
its layers; the cut is the layer nearest the shares. Without `gpu-share` the main card takes every layer it has room for and the
later cards the rest. With it, a part that does not fit its card is refused with the numbers (what it needs, what is free); lower
that card's `gpu-share`, `max-context` or `max-running`.

## Split mode

Each card runs a block of layers, one after another, with the window handed to the next card once. The cut is made at start, before
any weight is placed; every card holds only the weights of its own layers. The main card also holds the embedding, the head,
sampling, the drafter and the image encoder. Tokens and logits are bitwise those of one card
([Muse Glimmer](../models/museglimmer.md#several-cards)).

A split costs a fixed part of a window per crossing: use it for a context or a pack that does not fit one card. Two cards that each
hold the whole model serve more requests as a [pool](#request-pooling).
