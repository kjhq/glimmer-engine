# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. The engine version and the commit it was built from: `bin/basalt --version`. Several models: [models and the router](configuration/models.md).

## Start-up

The page is up at once and the model loads behind it. The model has finished loading when its outline in the top bar turns green. The top bar reads the model name and its state in one line (`· Ready`, `· 42%` while it loads, `· Offline`); choosing a model in the picker loads it, and each model's row there has a power icon to load or unload it and a sleep icon to sleep or wake it; a refused load or unload shows its error in the bar. `/health` and `/metrics`
show the load: `load.percent` and `load.gib`, the GiB placed so far in one figure over every byte the model loads (each card's, and RAM). With [`--health-loading 503`](configuration/index.md), `/health` answers 503 with `progress`, `message` and `Retry-After` while a load runs, for a proxy in front that takes any 200 as ready. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails.

A start refused for its settings (a KV floor, the context or the slots do not fit) exits with code 78, and the server does not
retry it: the same flags would be refused again. Any other failed start of a later load (a load from the picker, a swap, a
restart after the engine died) is retried after 15 s: once with several models configured, twice with one.

## External GPU ownership through unloading

On Windows or Linux send `POST /pause` with `{"unload":true}`. New inference and load requests receive 503.
Check `unload` even on HTTP 200. A `busy` value means previously admitted work may still use GPU resources.
Wait for outstanding requests to drain and retry until `unloaded` or `not loaded`. Remain paused throughout
external GPU use. Send `POST /wake` with `{}` to resume admission. Weights reload on demand.
Unloading discards live engine state.

## Concurrent requests

A model of several slots runs one request at a time unless `--max-running N` (config `"max-running"`) asks for more, up to its most
slots (64): vLLM's `max_num_seqs`. `--max-running 1` is the same as leaving it out. It makes the N slots from its KV pool while the pool still holds one conversation of the whole
`--max-context`, on one card or several alike, and admits a request when the pool backs its prompt; further requests wait in arrival
order. A start pays for the N it is given: the batch windows and the slots' shared buffers are sized for N slots' rows, so 8 slots
reserve less than 64 and one slot reserves least (the start log's KV pool line is larger by what that leaves). One long agent session can hold most of the pool while short requests run beside it, and a
lone request reaches the whole context as a single slot does; the start log's `KV pool` line states the pool's size and the positions
it holds. When the pool runs short, idle conversations move to the conversation cache first (the longest idle first), then a new request
waits for a running one to end, and a running slot that cannot grow is preempted (its cells go to RAM and come back as they were).
`--kv-pool` (config `"kv-pool"`) sets how much of the pool is held from start. `on` (the default) grows and shrinks the pool with its
conversations. `--kv-pool N` (a count of tokens: `300000`, `300k` or `1M`; k is x1000, M is x1000000) allocates the KV of N tokens at start
and holds it until exit, a floor: above N the pool grows and shrinks as with `on`, never below N. `--kv-pool full` holds everything the
pool could need, `--max-running` x `--max-context`, all allocated at start and never trimmed: no slot waits for room or parks, at N times the
KV, and the process's VRAM stays flat. `--max-context` still caps every conversation, whatever N is. A start whose floor does not fit is
refused with the numbers and the largest N that does (with that N the start runs).

A request's tokens are the same alone and batched (greedy; [batching](architecture/batching.md#lossless-identity)). Every slot can reach the whole `--max-context`; a request longer than that is refused
with a 400 that names the length.

Each slot normally keeps up to three checkpoints (end of the system prompt, last two turns), so requests that share a long system prompt read it once,
and a turn that follows a client's side request in the same slot (a guess at the next message, sent with the chat so far) resumes
from the turn before it. The slots share a pool of page-locked RAM. One block is set aside for a save. If the remaining
blocks hold at most one checkpoint per slot, the server warns at startup. The first checkpoint of each chain
is evicted last. Together they can fill the pool and leave no room for even the newest turn.
Use fewer slots, or raise `--checkpoint-pool-mib` if the pool limit is binding and host RAM permits.

With `--prompt-cache-every N` (off by default), Muse Glimmer on one card also keeps up to four checkpoints inside a long message, at multiples of N: the same document with another question or a changed line is read again only from the checkpoint
before the change. They take what the checkpoint pool has left (none with `--prompt-cache 0`) and are the first to leave it. A message read in parts cut at them rounds differently
from one read whole, so a reply can differ where two tokens are nearly tied. With one slot and no conversation cache (`--conversation-cache-mib 0`, the default), a request on another prefix
moves the conversation it displaces to RAM, one at a time, if free RAM stays above the larger of `--conversation-cache-min-free-mib`
(default 2560) and `--ram-reserve-mib`. The conversation's
next turn resumes from it.

A park the RAM tier has no room for sheds parked conversations first, the ones the eviction policy picks, until its own physical-RAM
check passes; it is refused only when even an empty tier leaves too little free. The same shed serves an idle slot's conversation
leaving VRAM. A conversation written to the disk tier is preferred over shedding a park in RAM.

With the RAM conversation cache enabled, continuing the latest turn does not
park the same conversation again. On displacement the RAM cache can reuse an image that covers the outgoing tokens,
images and checkpoints. It becomes the newest park; restoring it uses the older capture's running state, which need
not be bitwise identical to the outgoing state.

The engine tokenizes every prompt and matches it against what each slot holds, its checkpoints and the parked conversations. A reply
the client sends back unchanged continues them even when the model wrote it in other pieces than the tokenizer cuts (not with images).

### Session affinity

With several slots, a request that names its session goes to the slot that session's conversation sits in, so the next turn continues
the K/V already there. A text turn that omits the previous reply's thinking still prefers its session's slot when it
keeps the latest turn checkpoint. Sharing only the system prompt does not suffice.
The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`. A request with none picks a
slot by the longest shared prefix, then the least recently used. A session may hold several slots: a client may send one session id for a
session and its parallel subagents (Claude Code's `x-claude-code-session-id`, OpenCode's `X-Session-Id` and `x-session-affinity`, which
name the parent session), and each conversation keeps the slot its K/V is in. A request that continues none of the session's own slots
takes an unowned one first, then an empty idle slot before displacing one of its own conversations.

### Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s:
each slot's `t/s` is its mean rate since its first token, and `total` is the slots' rates summed.
The `kv` line gives the session state each card backs. The KV grows with the conversations, so it prints `elastic`:

```
[server] kv       0.1/10.6GiB cuda0 elastic slots=16 ceiling=936960
```

- `0.1/10.6GiB`: what is backed now, over the ceiling: the most the card backs for all slots together before a request is
  refused. The engine states it once everything is loaded, from what the card can really give: the free VRAM above the
  reserve. It is never the slots' whole contexts added up.
- `ceiling`: the tokens all slots hold together at that ceiling, the value `/v1/status` gives as
  `context.elastic_kv_ceiling` and keeps current as other allocations take or free VRAM. A slot's first conversation also
  backs the slot's own state, so conversations spread over many slots hold somewhat fewer tokens than one long one.
- With `--kv-pool` the line reads `held 4.0/4.0GiB` instead of `backed/ceiling`: the first figure is the floor the card
  holds from the start, the second its ceiling, and `elastic` appears only when the ceiling is above the held floor.

The configured `--max-context` limits one conversation. It does not reserve that many tokens. If the elastic KV
ceiling is lower, even one conversation can run out of room before that limit. Allow room for generated tokens and other active slots. Reduce the context limit
or free VRAM.

Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc` divides `timings.draft_n_accepted` by `timings.draft_n`. Both counts cover every completed pass, including thinking and answering. A reported zero counts. If any pass omits either count, the pair is unavailable. `dl` gives tokens per window across solo and batch runs. With several slots a window serves every busy slot in a fixed number of rows, so `dl` falls toward 1.0 as the slots fill. The log shows both rates only when drafts were offered.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.

### Request timing fields

The API's `timings` object and the matching `done`-line values are request-level wall-clock totals, not single-window CUDA timings. `prompt_ms` covers prompt reading; `decode_ms` covers decoding after prompt setup, including host time and gaps between decode windows or engine passes that belong to the request. A request that moves between solo and batch execution accumulates the applicable parts, so compare these fields with other request-level measurements. Use the engine log or `basalt-bench` window metrics when you need a per-window or kernel-oriented rate.

When the engine reports decode windows, `timings.decode_windows` counts them and `timings.decode_window_tokens` counts output tokens from those passes. Dividing the latter by the former gives the server log's `dl` before rounding. The counts include prompt-lookup windows and are independent of draft acceptance.

When the engine reports its net read time, `timings.read_ms` is the prompt read from the engine's RESUME to the read's end, the conversation restore's time left out, summed over the request's engine runs, and `timings.read_per_second` counts the newly read tokens per second of it. An engine that reports no read time leaves both out.

The engine's own `basalt ...` lines go to `~/.cache/basalt/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it at start. A log of 10 MiB or more moves to `engine.log.1` at the
next start. Each line starts with the local time the server received it, `MM-DD HH:MM:SS`. When RAM admission closes, the engine says so once
at warn level with the free RAM, the amount it needed and which tier closed, and again when it opens, with the count of refusals; the
stats page and `/metrics` (`basalt_conversation_parking_refused_total`) carry the count since startup, and
`basalt_conversation_parking_decisions_total{decision=...}` names which gate turned each park away, in the words the
engine's own `CONV` line prints. `/metrics` also carries the page-lock: `basalt_conversation_cache_locked_bytes` what
the tier holds locked now, and `basalt_conversation_cache_lock_skipped_bytes_total` what the cap or the OS left
unlocked since startup - a park whose lock was refused still parked, only slower to bring back. An engine that dies of a fault or an unhandled exception writes a `basalt crash: error: ...` line (the fault, the stage
it was in) and the server's warning quotes it with the exit status. The folder also holds the conversation
cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine
reads the vision tower inside it.

## The stats page

The server's address serves a page. Its figures arrive as one combined snapshot over `/api/state/stream`, once per
second and on observed request, queue or model state changes (checked every 100 ms); a shared publisher serves all
clients without per-client snapshot queues, and reconnecting clients receive its latest snapshot. This is a combined
view, not a transaction across all engine and router state; `/metrics`, `/slots` and `/api/logs` remain JSON endpoints
for external clients. Each SSE endpoint permits up to eight concurrent clients. The Logs tab receives live console
lines from `/api/logs/stream`, reconnects from its last cursor, and reports server restarts or lines lost from the
bounded buffer. Both log endpoints require the API key when one is configured; the page sends it in the Authorization
header. The chat, Salty, the Benchmark, the Share card and the Requests page are on [the web console](console.md). The top of
the page always shows:


- Decode and prefill: the live rate with a 60 s chart; when idle, the last request's decode and the last prompt read of at least 512
  new tokens (a cached follow-up has no meaningful read rate). While generating, the decode figure is the tokens of the last 2 s
  summed over every generating request, and the header labels it with the window and the scope; the log's `live` line differs by
  design: its per-slot rates are means since each request's first token. The decode number's tooltip has the best decode and the
  conversation cache; the prefill number's has the last prompt, its prefix cache hit and the best prefill (the fastest read listed
  when the server has none yet).
- Weights: a map of the model's weights by bytes.
- With no model loaded, a slow field of basalt columns on its own (8 frames a second, paused while the tab is hidden, one still
  frame under reduced motion).

Under it, the tabs (the number keys in order, `L` for the logs, or `#tab=req|stats|slots|hw|logs` in the address):

- Requests: the queue (each waiting request's API, prompt tokens and wait) and the recent requests, one row each: time, id,
  the model (several loaded) and slot (several slots), endpoint, duration, prompt tokens, the share from cache, prefill rate,
  time to first token, output tokens and rate, and with a drafter, drafting.
- Stats: tokens per request, the last request, the best since the server started, the conversation cache (`conversation`:
  `parked`, `bytes`, `evictions`, `refused`, `restored`, `restored_ms`) and the totals (`totals`), including when counting began. Saved totals can span previous runs.
- Slots: a card per slot with its current request, or for an idle slot its last one, its context and its drafting; past four
  slots, compact rows. In `gpu-mode pool` a row per replica above them gives its GPU, live state, slots busy and decode rate.
  With no model loaded the cards stay, empty.
- Hardware: each card's load, power, temperature, VRAM and PCIe traffic, and the CPU, RAM, disk reads, driver and
  uptime.
- Logs: the console lines, all or warnings only. The engine's long cache lines are shown short (`cache: restored 187k tokens in
  912 ms`); the log and `/api/logs` keep the raw line. The footer always shows the newest line and the request and token totals.

The engine's own figures, which the server asks for with `STATS` once the engine is ready:

- `/slots` per slot: `started` (epoch seconds), `path` (the endpoint) and `prompt_ms` (the read time) of the running request;
  for its current or last request `accept_pos` (drafts accepted over offered by draft position) and `accept_hist` (tokens per
  decode window, a sample a second over 60 s).
- `/metrics` `history.gpus[]`: per card, the series `util`, `power`, `temp`, `mem_used`, `pcie_rx_mb` and `pcie_tx_mb`, 60 samples at 1 s each.
- `/metrics` `engine`: `commit` (the build's).
- `/metrics` `hardware`: each card's `sm_clock` and `mem_clock` (MHz), `throttle` (what holds the clocks down, empty for nothing);
  `cpu_ccd` (the load of each group of cores that share an L3 cache), `ram_parts` (Linux only) and `disk_hist`
  (the read rate's last 60 s). The separate `page_cache` reading can include memory the OS counts as available.
- **Prometheus:** `GET /metrics` returns Prometheus text exposition format (`text/plain; version=0.0.4`) when `Accept` asks for `text/plain` or `application/openmetrics-text`, or with `?format=prometheus` (JSON otherwise, so the stats page is unchanged). Every metric is named `basalt_*` (requests, tokens, latency histograms, draft acceptance overall and per position, conversation cache, engine state, GPU/VRAM parts and RAM parts); a dashboard made for another engine's names can use Prometheus relabeling. [Metrics for sizing a server](metrics.md) lists the queue time, KV refusal, preemption, KV fill and high-water-mark metrics, with ready queries for sizing context against concurrency.

The header word reads `Thinking`, `Answering` or `Tool call` (`live.phase`) while exactly one request runs. The conversation cache
figures come from the engine's `conversation cache:` lines and clear when the engine unloads, sleeps or restarts.

## The page on its own port: `--web-port`

`--web-port N` puts the page on a listener of its own (`--web-host`, default `127.0.0.1`), so the APIs
can be published (a tunnel, `--host 0.0.0.0`) while the page stays on this PC. The page's port serves the page, `/web/*`,
the fonts, `/api-monitor`, `/status`, the page's data (`/api/state/stream`, `/api/logs`, `/api/monitor`, the chat's routes) and
the model controls (`/load`, `/unload`, `/sleep`, `/wake`, `/v1/load`, `/v1/unload`, `/models/load`, `/models/unload`,
`/v1/vram`, `/v1/trace`, `/v1/cache/clear`, `/api/pricing`, `/api/totals-reset`). `--port` serves everything else: `/v1/*`, the Anthropic
paths, Kobold, the tokenizer routes, `/metrics`, `/props`, `/slots`. Each answers 404 for the other's routes;
`/health` and `/api/health` answer on both. `--api-key` guards both as on one port: the page loads without it, its data
needs it. The chat, Salty and the Benchmark call `--port` at the host the browser opened the page by (or at `--host` when
that is one address other than `--web-host`), and the API port lets the page in through CORS without a `--cors-origin`.
`--open` opens the page's port. A port in use stops the start, naming its flag, and so do `--web-port` equal to `--port`
and `--web-host` without `--web-port`.

## Parked conversations hold their RAM

The tier `--conversation-cache-mib` parks conversations in is ordinary host memory, and left alone the OS compresses it to swap the
moment the machine needs room, so a conversation switch then waits on major faults. By default, parked K/V is page-locked for as long as it stays parked, up to the tier's own size less
whatever the RAM budget will not spare, and the lock goes back the moment that conversation is restored, evicted or cleared, so the
locked total follows the parked set. A range the OS refuses (`RLIMIT_MEMLOCK`, or RAM already committed elsewhere) simply stays
pageable: the conversation parks identically, only slower to bring back, and the park line names the tier's page-locked
total beside the bytes it parked. The cost is explicit: reclaim goes to the model's page cache instead, so a cold prefill waits on the disk a little
more. Use `--conversation-cache-page-lock off` to leave parked K/V pageable without disabling the RAM cache.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. All checkpoints in each saved conversation stay on disk until eviction. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.
A model that goes to sleep writes its conversations first.

The disk budget and the write queue have separate limits. `--conversation-cache-disk-queue-mib` (default 4096)
caps the RAM held by all queued snapshots, including the one being written. A whole snapshot must fit in the
queue and in free RAM above the guard. The writer releases that RAM after the write. The limit reserves no memory.

Zero disables queueing. A supported session can still write directly under memory pressure as described below.
To disable disk caching, set `--conversation-cache-disk-mib 0`. Check the log for the limit that prevented a save.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process
stays; the driver moves all its GPU state, every card's in a split. The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead. With several models loaded at once, each sleeps or
unloads after its own idle time.

For a desktop that must release VRAM even when RAM is full, set both timers.
For example, `--idle-sleep 300 --idle-unload 600` tries to sleep at five minutes
and unloads at ten minutes of uninterrupted inactivity, even if sleep succeeded.
A RAM refusal leaves the unload timer running. After unload, the next request
reloads the pack from storage. In-memory conversations can be lost.

With several models, [`--model-cache-mib`](configuration/models.md#parking-models-in-ram) keeps a model the router switches away from asleep in RAM in the same way, so its next turn wakes it instead of loading it.

### External GPU ownership: `POST /sleep` and `POST /wake`

Send an empty JSON object (`{}`) to hold every loaded model (a model name sleeps one instead, below), with `Content-Type: application/json` and the configured API key. These controls use
same-origin/trusted-origin checks as `/load`. `/sleep` checkpoints the current model through the same Linux driver
suspend path as idle sleep. `200 {"status": "asleep"}` confirms that it has released its VRAM. Its process, RAM and conversations remain. Repeated sleep/wake calls are idempotent.

A refused control keeps its status and code (`409 busy`, `501 unsupported`, `503 no ram` or `503 not loaded`) and adds a `reason`. `no ram` also returns `ram_free_mib` (free host RAM), `state_mib` (the GPU state to hold) and `keep_mib` (the RAM to keep free). `/wake` gives a reason only when the router is busy; `not loaded` has none.

After explicit sleep, inference, automatic model swaps and `/load` return `503` until `/wake` succeeds. Idle sleep alone
continues to wake on the next request. An external GPU owner must wait for sleep's `200` before taking the cards and
release the cards before waking. `/wake` restores the model before replying
`200 {"status": "awake"}`. It can reload if the process ended; a failed wake retains the external ownership hold.
With several configured models the hold covers the router, and wake returns to the model that was explicitly slept. With
[several models loaded](configuration/models.md#several-models-loaded-at-once), `/sleep` and `/wake` cover every loaded model.

### One model: `POST /sleep` and `POST /wake` with `{"model": NAME}`

Naming a model sleeps or wakes that model alone, as `--idle-sleep` does it: its VRAM is freed, its process, RAM and
conversations stay, and its next request wakes it. There is no hold: the other models keep serving, and inference,
swaps and `/load` go on as usual. Every replica of a pooled model sleeps or wakes. The router runs it between that
model's requests, never during a swap, an unload, a load or another sleep. The answers are those above: `200` with
`asleep` or `awake`, `409 busy` while the model has a request running or queued (or another model is swapping or
unloading), `501 unsupported` when its engine cannot sleep, `503 not loaded` for a model that is not loaded (a wake does
not load it; a model parked in RAM wakes through `/v1/load` or its next request), and `404` for a name no model answers
to. The Console's model menu sends these.

`409 {"status": "busy"}` means a request or transition is in progress; retry after it finishes. `501` means suspend
is unsupported; `503` means insufficient RAM, an unloaded model, or an engine operation failure. Neither confirms
release. A lost HTTP response leaves ownership uncertain: retry the same control before using the cards. `/v1/status` reports `external_sleep` and disables `auto_load` while held. Unload, idle unload and
shutdown discard an externally suspended process without restoring its GPU state; after unload only an explicit
wake permits loading it again. These routes run no external commands.

## Lending VRAM: `POST /v1/vram`

With `--vram-elastic`, post `{"reserve_mib": N}` to keep N MiB free or `{"reserve_mib": null}` to restore the startup reserve.
A resize needs a gap between requests. Idle, it applies at once and answers `200` with the new figures. While a request runs it is
queued and answered `202 {"status": "pending"}`: it applies when the running requests have finished, and requests that arrive meanwhile
wait for it, so steady traffic cannot hold it off. A later POST replaces a queued one (`"replaced": true`). A malformed body is a
`400`. While the model sleeps, the reserve is kept and applied at the wake (`200 {"status": "asleep"}`), as when it is not loaded.
`GET /v1/status` shows `vram.pending` (the queued reserve, or `null`), `vram.applied` and `vram.error` (the engine refused
the queued one). With [several models loaded](configuration/models.md#several-models-loaded-at-once), every loaded model applies
the reserve and the answer lists each one's in `models`.

## Flight recorder: `POST /v1/trace`

With `--trace-ring`, the engine keeps its last seconds of trace events in RAM. `POST /v1/trace` with a JSON body (`{}`;
like the other control routes it needs `Content-Type: application/json`, else `415`) asks for a dump and answers
`200 {"path": FILE}`: the JSON file opens in [ui.perfetto.dev](https://ui.perfetto.dev).

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/trace
```

The dump works also while a request decodes; it needs no gap between requests. A refusal answers `409` with the reason
(the recorder is off without `--trace-ring`, or a dump is still being written), `503` when the engine cannot be asked
and `504` when it did not answer in time. `basalt serve --debug` turns the recorder on for every model; `--trace-dir`
says where the dumps go, and `--trace-gap-ms` lets a long decode gap dump it on its own
([diagnostics](configuration/diagnostics.md)).

## Emptying the conversation cache: `POST /v1/cache/clear`

The [conversation cache](configuration/index.md#conversation-cache) keeps parked conversations in RAM (`--conversation-cache-mib`)
and, with `--conversation-cache-dir`, on disk (`--conversation-cache-disk-mib`), so a returning chat does not read its prompt
again. `POST /v1/cache/clear` with a JSON body (`{}`, `Content-Type: application/json`) empties both tiers of every loaded model
without stopping the engine, and answers the totals and each model's figures:

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/cache/clear
# {"status": "ok", "conversations": 3, "ram_mib": 120, "disk_conversations": 2, "disk_mib": 900, "models": [...]}
```

Nothing is written to disk on the way. The engine empties the cache between requests, so a request in flight is not touched and
runs to its end first (between two batch windows when slots decode): the call waits for it. A conversation that left the cache is
read again by the turn that would have resumed it. What the cache does not hold stays: a slot's own conversation, kept in VRAM for its
next turn, and the checkpoints of the live conversation. Files of other settings in the same `--conversation-cache-dir` stay too.
Servers of one model may share the folder: each resumes what the others stored there.
`409` says the model is not loaded or asleep, or has no cache; `503` that the engine cannot be asked and `504` that it did not answer in
time (it then clears when it reaches the command).

## Memory floors

Basalt refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below 256 is raised to 256 on Windows and WSL2 (128 on Linux), and the start log says so: less free VRAM makes the driver page GPU memory.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. On Linux the full reserve applies
  to host RAM and shared ancestor cgroups. Only the process's own visible cgroup caps its reserve at 2048 MiB.
  The engine allocates its host buffers
  first. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return; when it stays low through a whole wait, the next requests start without waiting until it is back above
  the reserve. A running request stops with an error only when RAM is critical (under 1 GiB free, or half the reserve when smaller,
  or below the reserve under memory pressure: on Linux, tasks stalling on memory per `/proc/pressure/memory`; on Windows,
  which keeps no such reading, below the reserve for 10 s straight). The stop names what grew since the engine was ready:
  other programs, or the engine's own RAM. `--ram-reserve-mib 0` turns the guard off.
- While loading, a served start stops when less than 1 GiB of RAM is free, or less than a smaller `--ram-reserve-mib`; `0` turns
  this check off too, and a load that runs out of RAM can then swap the machine or fail at an allocation. On Windows the
  same check and the guard watch the commit charge ([platforms](platforms.md#windows-limitations)).
- The disk tier keeps its floor a GiB above the reserve.

## Vision: `--vision`

`--vision off | dynamic` (config: `"vision"` in a model entry or in the top-level `engine`; not in `server`). The encoder is
Basalt's own and runs inside the engine, on the main GPU; it reads the vision tower in place from the model file.

| Mode | Encoder runs | VRAM cost |
| --- | --- | --- |
| `off` | none | none |
| `dynamic` | inside the engine, on the main GPU | none at rest (some pinned RAM) |

The tower's weights stay in page-locked RAM, and a request's pictures take the prompt path's buffers and the room the engine
keeps free beside its caches. Which
images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.

## Video

With image input on, Muse Glimmer reads video. A user message names a video as it names an image, from
the same [sources](configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as Meta's vLLM port does: 2 frames a second (at most 600), each frame scaled to at most 256 cells of
56 pixels, and each 2 x 2 square of a frame pair's patches averaged (the release's video compression ratio of 4), so a pair is
at most 256 tokens. A part may set `fps` (up to 60) and `max_frames` (4 to 768); `video-max-tokens` does not apply. Audio and rotation metadata are not read: a
phone's portrait clip arrives sideways.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine ([platforms](platforms.md#ffmpeg-for-video)). At start the server prints
`video  on, FFmpeg 8 (...)`, or `video  off` with the reason, and then a video is refused with that reason. A video may be 1 GiB, in a container that holds the whole video (MP4/MOV,
Matroska/WebM, AVI, MPEG-PS/TS, Ogg, FLV, WMV, MXF, raw H.264/HEVC/AV1 and similar); playlists, manifests and scripts are refused.

Another question about the same video, in the same chat or a new one, starts from the video
already read.
