# Several GPUs

How a run uses more than one card, for engine contributors. The user picks the cards and the mode; shared code places the work
and reports it; the model fills a small contract per mode. The engine never prices or picks a mode, and a card is never left
idle without the user having named it. Batching is built the same way (see [batching](batching.md)). The user-facing side is
[configuration/gpus.md](../configuration/gpus.md).

## The settings

`gpu` says which cards, `gpu-mode` what they do together, `gpu-share` in what proportions. The same three names are used by the
flags (`--gpu`, `--gpu-mode`, `--gpu-share`) of `basalt` and `basalt-bench`, and by the entry options of the
server config (`serve/config.py` `MODEL_OPTIONS`), so each model in a config sets its own.

| Setting | Values | Default | Meaning |
| --- | --- | --- | --- |
| `gpu` | `0`, `0,1`, `1,0,2`, ..., `all` | GPU 0 alone, with one warning that names the other visible cards | The cards, numbered as `nvidia-smi` numbers them. The first card listed is the main card. `all` is every visible card in order, so GPU 0 is the main card. |
| `gpu-mode` | `split`, and `pool` in the server (`peer` and `tensor` parse, and are refused: Muse Glimmer runs neither) | none | Required when `gpu` names two or more cards; an error with one card. |
| `gpu-share` | positive numbers, one per card, such as `3,1` | see [shares](#shares) | Relative shares in the order of `gpu`; an error with one card. |

- **split:** the layers are divided between the cards in order; each layer's KV stays on its card; the cuts follow the shares.
- **peer, tensor:** upstream's modes for other models. The shared code still parses them, and keeps the peer interface
  (`model/peer_hooks.hpp`), so a command line written for upstream gets a refusal that names the mode.

One mode per run.

### Parsing and refusals

Parsing is `program/gpu_select.cpp`, before any CUDA call. The server asks the engine for the same checks with `--gpu-plan` (one
JSON line with the cards, mode and shares, the model's modes checked too), so a config error stops the
start before any load. `choose_gpus` checks the cards and `check_gpu_modes` the model's `gpu_modes()`; the shared deal and cut
(`model/multi_gpu.cpp`) refuse what needs the shares. Texts, as printed (`gpu` is the setting as written, the model its registry name):

```
gpu "auto": expected a card number like 0, a list like 0,1 (the first is the main card), or all
gpu 0,1: GPU 0 is listed twice
gpu-mode "auto": expected split
gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more
gpu-share: gpu names one card (gpu "0"); shares need two or more
gpu-mode split: GPU 1 (RTX 5060 Ti) would hold nothing: its share ...
gpu 1,0: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be sm_120
```

- Every card must be sm_120.
- A part that still does not fit its card is refused with its numbers (what it needs, what is free) and the settings to lower
  (`gpu-share`, `max-context` or `max-running`). A split cut that already fits is the share of every byte. Without `gpu-share`, one
  that does not fit moves layers onto a card with room before that. A peer that would hold nothing is refused, with `use gpu 0`.
- A visible card `gpu` does not name is no error: when `gpu` is unset the engine warns once at start, in the CLI, the server and
  the bench: `GPU 1 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode`.
- In the config `gpu` and `gpu-share` may be a number, a list or a string; the server forwards `--gpu-mode` and `--gpu-share`
  beside a `--gpu` narrowed to the chosen cards (`CUDA_VISIBLE_DEVICES` is set to them before any CUDA call, so inside the
  engine the main card is CUDA device 0).

### The start line

One line before the load (the cards, the mode, each card's share and where the shares came from: `gpu-share`, `free VRAM`, or
`equal` when nothing is known) and one after (each card's part, the model's `gpu_report(card)`). The shared layer prints both.
One card prints `gpus: <name> (nvidia-smi 0)`.

## Shares

Shares are normalized to sum to 1 and stay fixed for the run. `shares_for(cards, ShareUse)` returns them with their origin. A
given `gpu-share` is used for every use; otherwise the default depends on what is divided:

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer boundary nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start; a model whose `GpuModes::split_main_first` is set (Muse Glimmer) fills the main card first and gives each later card what the cards before it cannot hold, and its start line names no shares |

## The shared layer

| Piece | Where |
| --- | --- |
| Parsing `gpu`, `gpu-mode`, `gpu-share`; `GpuMode`, `GpuModes` and their refusals; the card table; `CUDA_VISIBLE_DEVICES` narrowing; the `--gpu-plan` JSON | `include/basalt/program/gpu_select.hpp`, `src/program/gpu_select.cpp` |
| The `--gpu-plan` memory section: `ModelAdapter::plan_memory`, the verdict and the largest contexts | `include/basalt/model/memory_plan.hpp`, `src/model/memory_plan.cpp`, each model's `plan_memory` |
| `GpuCards` (the cards main first, the mode, the shares, the diagnostic cut), `shares_for`, `split_cut`, `deal_experts`, `stage_cuts`, the start lines | `include/basalt/model/multi_gpu.hpp`, `src/model/multi_gpu.cpp` |
| Split's driver | `include/basalt/model/split_hooks.hpp`, `src/model/split_hooks.cpp` |
| Transfers: peer access for every pair, device-to-device or host-staged copies, link probes | `include/basalt/core/card_link.hpp` |
| The conformance check | `include/basalt/model/gpu_check.hpp`, `--diag-gpu-check`, `tools/gpu_identity.py` |

The flow: parse and narrow the cards; check `gpu_modes()` (an unsupported mode, or more cards than the
mode takes, is refused before the load and in `--gpu-plan`); the model states what it can divide, the shared layer deals or cuts
it (a split cut that fits is kept; without `gpu-share`, one that does not fit moves layers onto a card with room, and a
part that still does not fit is refused with its numbers); the model's `*_open` places its part; both start lines print.

### What a model declares

```cpp
// ModelAdapter (model/adapter.hpp): the most cards each mode takes, 0 = the model does not run it
virtual program::GpuModes gpu_modes() const = 0;   // {peer, split, tensor, peer_ada}
// LoadedModel: the hooks of each mode a model runs; null for a mode it does not
virtual PeerHooks* peer() const { return nullptr; }
// the card's part of the start line after the load
virtual std::string gpu_report(int card) const;
```

A model that runs split derives `SplitHooks` and calls `split_open` itself during its load; `gpu_modes()` is what makes the
shared layer refuse the modes the model lacks.

### Split

`SplitHooks` (`model/split_hooks.hpp`): `split_open` cuts the layers with `split_cut` over the model's `split_spec`. The cut is
the share of every byte. Without `gpu-share`, a cut that does not fit moves layers onto a card with room; a card that would
hold nothing, or whose part still does not fit, is refused. Then it calls `split_place`.

| Hook | Contract |
| --- | --- |
| `split_spec(cards)` | `SplitSpec`: per layer its weights plus its KV at the context and slots; per card what it holds whatever its layers (head, drafter, scratch); per card the bytes it has past its reserves. |
| `split_place(cut, devices, err)` | Card `i` runs layers `[cut.first[i], cut.first[i+1])` on `devices[i]`. |
| `split_part(card)` | The card's own part beside its layers for the start line; empty: nothing more to say. |

`split_report(card)` prefixes `layers a-b` to the model's part. The cut is the layer boundary where the cumulative bytes come
nearest the shares of every card's bytes, fixed included. With `GpuCards::main_first` (the model's `GpuModes::split_main_first`) and no `gpu-share`, the cut is made instead by filling
each card in turn from the main one, every later card holding a layer at least: a dense model whose later cards are slower keeps
its layers on the main card as far as they fit. Without `gpu-share`, when that cut does not fit, layers move onto a
card with room. `gpu-share` and `--diag-gpu-cut` stay as given, and a part that does not fit is refused. A saved checkpoint
does not record the layer placement.

## Muse Glimmer's split

Up to 8 cards. Each card runs its layers after the preceding card's CUDA event. The fp32 residual and bf16
attention input cross in mapped page-locked memory. A final graph on the main card handles the head and any returning
drafter taps. For a two-card NVFP4 text prompt, the main card can start the next chunk once the second has taken
the current input. A stop drains the started chunk and reports the completed rows. Other prompts and pictures run
each card's prompt path in turn. Window products plan by the main card's SM count and later prompt products run the
main card's cuBLAS algorithm (the 5060 Ti's own choice differs for short chunks), so the split is bitwise against one card
without a flag. Prompts are read between the windows, not beside them. The drafter stays on the main card: a tap on a
later card's layer comes back with the window's rows (or, in a prompt chunk a draft can reach, to the main card's prompt path) and runs
there after the main card's own taps, in their order, so the drafts are those of one card.

## Conformance

`model/gpu_check.hpp` checks a mode against a reference through the session interface only, so it names no model, in two runs
since a mode and its reference are two loads. `basalt --tokens-file P --max-new N --diag-gpu-check --diag-gpu-trace T` reads the
prompt in one prefill call (a long one takes the model's chunks), then N greedy steps, and writes each step's
logits and pick to T. The same command on the reference with `--diag-gpu-ref T` feeds T's picks (no step on two texts) and
compares: bitwise steps, greedy identity, KLD (mean, worst), top-1; exit 0 only when bitwise.

- `tools/gpu_identity.py` compares greedy tokens through the serving engine (`--ref-engine`: another build) for each fixture
  prompt.
- `--diag-gpu-same` with `gpu-mode split` and `--diag-gpu-cut L` puts every part of a split on the main card: the split's
  bitwise reference when the model does not fit one card.

The bar for a split is bitwise (KLD 0, greedy identical) against one card where the model fits at the check's context, and
otherwise against the same split with every part on one GPU (`--diag-gpu-same`). KLD is
[wikitext KLD](../precision/quality.md#wikitext-kld) through the decode path; the preferred quality check is the
[quality suite](../precision/quality-suite.md).
