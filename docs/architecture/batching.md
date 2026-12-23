# Batched decoding

How several conversations share one pass through the weights, for engine contributors. A model that follows this page gets
batched slots from the shared engine; the rest of it is the model's state and its stateful kernels.

## The idea

Every model already runs windows of 2 to 8 rows for speculative verify: the anchor and its drafts go through the weights in
one pass. The products, the head, the norms and the mixes are row-agnostic: a row's result does not depend on
the other rows of its call. A batch is the same window with rows from several conversations. Only what a row reads of its
own conversation differs:

- attention reads its conversation's K/V at its own positions;
- per-conversation state (recurrent state, short convolutions' rings, window rings, compressor state) is read and written per
  conversation;
- each conversation accepts or rejects its own drafts and keeps its own bookkeeping.

## The interface

The interface is `include/basalt/model/adapter.hpp`; the shared serve rounds (`src/program/serve/batch_round.cpp`) drive it,
from the shared engine (`session_engine.cpp`) and from a model's own serving runtime alike. Every model batches through it:
one batching path, no model-specific batching mode.

- **Sessions are slots.** A model makes one `ModelSession` per slot (`LoadRequest::sessions`). A session owns its
  conversation's state: caches, rings, recurrent state, the drafter's context, its sampler and its last logits.
- **`int batch_rows()`** is the rows one batched pass holds in all, 0 for a model that does not batch;
  **`round_rows(slots)`** the rows a round of that many slots shares among drafts (batch_rows() by default): with one
  row a slot no slot drafts, and a one-row segment's recurrent state is written in place (no state commit).
- **`decode_batch(sessions, reqs, n)`** runs the windows `reqs[i]` of the distinct sessions `sessions[i]` as one pass. Each
  session ends exactly as after its own `decode_window(reqs[i])`: its picks, its last logits, its drafter's context.
- **`decode_kept(sessions, kept, n)`**, after the accept and before any drafts: the rows each window keeps. A model that
  settles a window's state at once (a verifier that rolls the rejected rows back) commits here; by default the next
  window's position says it.
- **`draft_batch(peers, anchors, pos, n, count)`** starts the drafts of several sessions in one pass where the drafter can
  (the default runs them in turn).

### The row-tagged window

A batch window is a list of segments. Segment i is one session's window: rows `row0[i] .. row0[i + 1] - 1`, tagged with that
session and positions `pos0[i]`, `pos0[i] + 1`, ... A drafted window is a segment of several rows; a batch of plain decodes
is segments of one row each. Rows of a segment always sit at consecutive positions of one conversation, which is what the
short convolutions and recurrences need: a row's convolution reads the rows before it in its own segment, then its
conversation's ring. Arbitrary per-row tags would buy nothing (a conversation's rows are always a run) and cost every
convolution a search.

Positions and tokens are staged on the card per row, so a captured graph replays at any positions. The segment table
(which rows belong to which session, and each session's cache addresses) is fixed per composition: the sessions and their
row counts. A model captures one graph per composition and keeps the most recently used ones: 16 a slot of the start, up to 128 (`BatchShared::graph_cap`), which is what a start that charges for the graphs sets aside.

### Scheduling slots x draft rows

The shared engine schedules; a model only states its cap and its most slots (`ModelAdapter::max_slots`, the segments of one
window): a start asking for more slots (`--max-running`) is refused, naming the model and the limit. A start's windows hold
`model::batch_window_rows(slots, a slot's window, cap)` rows, the cap only at enough slots to fill it, so the buffers a window's
rows take are paid for the slots the start runs. Each round, every busy slot drafts its next window. With no more
slots than rows one pass serves every slot (`batch_confident_shares`, after ingine-batch): each slot verifies its leading drafts
while the joint of their calibrated chances stays above half the busy share of the slots, at least 2 and at most 4; past the cap
the least likely drafts beyond each slot's first 2 come off first. A lone slot takes the policy's window (`batch_shares`). A
drafter that sets its own windows' length (`own_window`: a stop rule in its chain) states no chances to weigh: each window
takes the rows it would take alone, shared max-min fairly when they do not fit (`batch_fair_shares`: the windows wanting
least served in full, the others splitting what is left), and the policy only weighs a lookup proposal against its drafts.
With more slots than rows each may take the cap and the windows are packed first fit into passes of at most `cap` rows
(`batch_groups`). A lone window runs as `decode_window`, the solo path. The engine keeps one draft policy for solo windows and
one for batch windows, whose rounds cost differently. A runtime may hold a slot out of a round (`slot_ready`); it keeps its place.

A short text part before a prompt's last token (`Request::kWindowReadMax`, a model with `prompt_fold_window` above 1) is
read as decode windows of forced rows. A batch admission leaves it to its slot (`BSlot::pend`), so many prompts share
one pass over the weights. A solo request reads the same windows itself (`read_windows`). When another slot is running
or another admission is waiting for a separate slot, a fresh short text prompt can share both parts of its read.
Its first stop must be the turn checkpoint within `prompt_fold_turn_limit`. A window ends exactly at that checkpoint
and the slot saves it before reading the reply header. Groups containing these prefix windows split at the model's
preferred width for one slot (`round_rows(1)`). A model can set the rows of one forced window (`prompt_fold_rows`) and ask to fold only beside company (`prompt_fold_with_company`): the read then goes to the slot when
the server says another request waits (`BGEN ... more=1`) or another slot still reads its prompt, and a request that
arrives alone reads in one go as before. Only a read that goes to a batch slot folds, and only a prompt that the model's
own read cuts into windows too (`prompt_fold_read_limit`). A model whose forced rows' picks are never used (`prompt_fold_headless`) asks
for no head on them, so a window made only of such rows skips the head.
A tail past the turn checkpoint that fits the model's `first_window_rows` (`tail_in_first_window`) is not read apart: the
first decode window holds it whole, its rows before the last forced and the last one giving the first token.

## Shared code and what a model provides

Shared code never names a model (`tools/check_model_layering.sh`).

| Piece | Where |
| --- | --- |
| The session interface: `batch_rows`, `decode_batch`, `decode_kept`, `draft_batch`, `own_window` | `model/adapter.hpp` |
| Rounds, row shares by the drafts' chances, groups, per-slot accept and output, for every runtime | `src/program/serve/batch_round.cpp`, `batch_plan.hpp` |
| Slot admission and the slots' conversations | `src/program/serve/request_finish.cpp`, `request_restore.cpp` |
| The driver: `decode_batch` for any model (checks, segments, head rows, graph per composition, stream order, one sync, picks) | `model/batch_driver.hpp` (`BatchSession`) |
| A batch window's segments (rows, per-row positions and tokens) and the graph cache keyed by composition | `model/batch_window.hpp` |
| The device form of the segment table and a row's segment lookup, for any model's kernels | `kernels/window_segs.hpp` |
| The conformance check: each session's windows alone from a fresh start against the same windows in company, bitwise | `model/batch_check.hpp`, `--diag-batch-check` |
| Serve identity and throughput across slot counts against one slot | `tools/batch_identity.py` |

### Per-slot state and shared scratch

A session holds only its conversation: caches, rings, recurrent state, the drafter's context, its sampler and its last
logits. Everything one forward call needs and drops when it ends (row buffers, activations, attention and
product workspaces, the prompt path's chunk buffers, a drafter's tap) is the model's shared scratch, allocated once for every
session. That is safe because the engine runs one call at a time: each session call syncs its stream before it returns, and
the driver syncs every session's stream before a batch runs on the leader's. A model sizes its memory as per-session state
times the slots plus the shared scratch once, so more slots cost only their caches.

### The KV pool

Every slot reaches the whole `--max-context`; there is no per-slot share. A model may back its sessions' per-position cells
from one pool per card (`core::KvPool`): each cache reserves the address range of the whole context (`core::ElasticArray`,
one allocation granule a step) and maps it as the conversation grows, so addresses, kernels and captured graphs are those of
a contiguous cache and a row's bits do not change. The model sizes the pool at start from what its weights, the sessions' own
buffers (rings, small state), the shared scratch and the spare leave: at least one session at the whole context or every
session at its first granule, whichever is more. The session hooks are `ModelSession::kv_back` (Refused, nothing
changed, when the pool is short), `kv_trim` and `kv_pool_line`; a model without a pool keeps the defaults and sizes every
session at the whole context.

The session runtime (`session_engine.cpp`) backs a request's prompt and first window before it reads (`admit_room`) and every
active slot's next window before each round (`next_batch_window`). A short pool parks idle conversations first, the longest
idle first, into the RAM tier (`ConversationCache::put_slot`) or only on disk, else they are dropped; then a batch admission
answers `BWAIT <slot>` and the server asks again after the next `BDONE`, no admission runs while a slot waits, and a slot
that cannot grow sits out (`slot_ready`). A request the pool cannot back with nothing running that could give room back
ends with `ERR context_kv_room` and the pool's own reason (`protocol.hpp`), which the server answers as it answers a prompt
over the context: a 400. When every running slot waits, the newest ends with finish `room` and keeps its
conversation, which the next round parks. A request's
start also gives the pool the cells past its prompt and first window. Nothing parks between backs: an idle conversation
stays in VRAM until a back asks for its room, as vLLM's cached blocks go only when a new block needs them.

With `--kv-pool full|N` (the server's `kv-pool` entry key) a floor of the
pool is held from start. One `core::KvReservoir` per card sits under `SharedKvPool`: `PooledKv::back` and `trim` pass it to
`ElasticArray`, which takes a granule-sized physical page from the reservoir's free pages first and creates a new one only above the
floor, and gives pages back to the floor until it is whole and to the driver above it. The model sizes the floor from its sessions'
`kv_floor_bytes` (full: every slot at the whole context; N tokens: whole conversations of the context and the rest in one), holds it
(`core::hold_kv_floor`), and refuses a floor that does not fit with the largest
N that does. That N leaves the card what the start still places once the floor is held (`ModelSession::kv_floor_after`) and the slots' own buffers; on a split it is the N
both cards hold, and a floor is never cut to fewer slots than `--max-running`.
Without a floor the reservoir holds nothing and every page is mapped and released as before. The cells and bits are
those of the elastic pool, whatever the floor.

### Adding batching to a model

1. Split the session's allocations: per-slot state in the session, the forward scratch in one object the sessions share.
2. Make each stateful kernel take a `kernels::WindowSegs` beside each segment's state: attention over that segment's cache,
   convolutions that stop at the segment's first row, recurrences from the segment's own state. Prove each with a kernel
   parity test: several conversations in one call bitwise equal to each alone.
3. Derive the session from `model::BatchSession` and write its hooks: `batch_rows` (the widest row-invariant window),
   `batch_name`, `batch_context`, `batch_shared`, `batch_stream`, `batch_reserve` (room for positions), `batch_stage` (rows'
   tokens and positions to the card, the launch bounds into the graph key), `batch_forward` (the layers over the segments and
   the head; false with an error when the window fails), `batch_take` (a segment's logits rows into its session, its
   history) and `batch_draw` (its draws, queued). Two hooks are optional: `batch_draw_together` (a host check before the
   takes) and `batch_draw_all` (every session's draw queued as one call after the takes, which then replaces the `batch_draw`
   calls); both default to false, so a model that does not write them draws slot by slot. A model whose forward only launches
   is captured by the driver, a graph per composition. A model whose host steers its forward between launches
   returns false from `batch_captured`: the driver runs its forward directly every window and the model replays its own
   graphs of the stretches between. A session whose state the batch path does not cover yet returns false from
   `batch_ready`, and the batch's windows run in turn. `batch_end` (optional) runs once on every exit after `batch_stage`,
   with the status of the stream's sync after every draw (none on an earlier exit); false withholds the window's results.
4. Run the checks: `basalt --model FILE --max-running 4 --tokens-file PROMPT --diag-batch-check` (every row of every composition
   bitwise its alone run from a fresh start, and a control pass that repeats the company pass), then `tools/batch_identity.py ENGINE --model FILE --slots 1,2,4,8` (every slot's tokens, alone
   and together, equal to a one-slot engine's).

## Lossless identity

- **Row invariance** is the contract every kernel in a window keeps: a row's bits do not depend on how many rows share its
  call, where it sits among them, or which conversations the others belong to. Products take a fixed reduction order per row
  whatever the column count; attention splits a row's keys by its own key count,
  never by the launch's bound; convolutions read only their own segment.
- **A request alone in its slot** runs the solo path: one busy slot is a group of one, which runs `decode_window`, the same
  code as one slot. Its tokens are bitwise those of one slot.
- **Concurrent requests** each give the tokens they give alone, greedy: their rows' logits are bitwise the same, and verify
  keeps exactly the greedy tokens, whatever drafts a smaller row share left in the window.
- **Sampling:** each session draws with its own sampler, counter and history, so a seeded request draws the same alone or
  beside others; in one wide call each row still takes its own seed and draw index, and its pick is the one its own call makes.
- **No new defaults:** KV formats (fp8, 4-bit) stay opt-in; batching changes no flag's default.

## Tests and bench

- **Kernel parity:** each segment-aware kernel against the same segments run one call each, bitwise
  (`<model>_kernels_parity`).
- **Batch check** (`--diag-batch-check`, `model/batch_check.hpp`): through the session interface only, windows of 1 to 3
  rows of each session alone from a fresh start (the prompt read again from position 0, twice: a session that does not repeat
  itself alone is reported, since its bits depend on its history), then the same windows with every session started fresh and
  batched in order, in reverse order and in pairs; every row's pick and each window's logits bitwise the alone run's. A
  window is compared only with one that followed the same windows: a session's state moves with each window it runs, so a
  solo window and a batch window run one after the other on the same state are not comparable.
  The control pass reruns the company pass from a fresh start and must match it bitwise: it shows a late commit.
- **CLI identity:** greedy tokens of the branch against main, plain and drafted (`--spec 1` and default), short and 16K
  prompts: one slot is unchanged.
- **Serve identity** (`tools/batch_identity.py`): each prompt first in a one-slot engine, then in an engine
  of N slots (`--max-running N`) alone in slot 0 and all together, one per slot; every slot's tokens must equal the one-slot run's, greedy,
  at 2, 4 and 8 slots; `--prompt-tokens N` cuts the prompts short, so they take the windowed read.
- **Throughput:** the same tool's aggregate tokens per second (every slot's tokens over the wall time from the first slot's
  start to the last one's end) at 1, 2, 4 and 8 slots, drafting on and with `--spec 1`, main against the branch, the bench
  fixtures (conv, struct, prose). Label every result with its cards and power limits. Main's numbers are the in-turn
  windows. Results live on the benchmark pages, not here.
- **CTest:** `model_layering` and the CPU tests without a GPU.
