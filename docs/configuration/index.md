# Configuration reference

Every setting: server options, engine flags, and the sampling fields. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache](#expert-cache-and-memory) · [Prompt](#prompt-processing) · [Drafting](#drafting)
- [Slots](#slots) · [Conversation cache](#conversation-cache) · [Vision](#vision) · [Control vectors](#control-vectors)
- Pages: [models and the router](models.md), [sampling](sampling.md), [adaptive tier](adaptive.md), [frozen tier and reproducible mode](placement.md), [examples](examples.md), [checking a config file](config-check.md), [doctor's JSON report](doctor-json.md), [diagnostics](diagnostics.md) (diagnostic and measurement flags, `basalt-bench`, `basalt-plan`, environment variables)

## How settings are given

```sh
bin/basalt serve --config basalt_config.json [options]
bin/basalt serve MODEL.basalt [--python PY] [options]
```

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`bin/basalt --help`): context, KV, expert cache, prefill, speculation. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. Outside a quoted string, `//` starts a comment that runs to the end of the line.
`models` lists the models; `engine` applies to every model that takes it; `server` is shared:

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block; `entry or engine` is a model entry or the top-level
  `engine` block, which sets it for every model whose entry does not set its own; `entry only` is a model entry only.
- **Flash-Next** in the rows below names the `qwen4exp` engine, which also runs Qwen4-35B-A3B: a row for Flash-Next applies to both unless it names a value for one.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. `model` paths are relative to the file.
- Numbers are strict. An integer flag or config value takes a whole number only: `8k`, `1e9`, `0x10` and `32768.0` are refused
  with `--X needs an integer within range`. A real-valued flag refuses `nan` and `inf`.
- [`basalt_config.schema.json`](basalt_config.schema.json) is the file's JSON Schema: the keys of each block and the type of each
  value, for an editor's completion and checks. The server's own checks of a value stay the server's.
- A row that names its models (Flash-Next only, DeepSeek only, ...) stops the start in a model entry or on the command line of another model; in the top-level `engine` it is left out for that model, with a start line ([checks at start](models.md#checks-at-start)).
- Precedence: command line, then config file, then defaults; `--model` and `--alias` do not go with `--config` (its entries name the models).
  A wrong block or an unknown name stops the start. `api-key` and `api-key-file` cannot be in a file.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  fp16 KV) are kept for you to set.

## Automatic settings

When left out, the engine picks `peer-exclusive`, `resident` (`resident-budget-gib`), `pool-affinity` and `pool-workers`. A given value
always wins. It prints one `[server] auto` line, where `ram-experts` is the `resident` amount (the experts held in RAM, not the whole model):

| Setting | Rule |
| --- | --- |
| `peer-exclusive` | Flash-Next only. On only with a peer card, when the full expert set does not fit in free RAM but the set without the peer's share does |
| `resident` | Flash-Next only. Free RAM above the safety floor, capped at the experts the GPUs do not hold. On Windows and WSL2, when the copy is page-locked, its whole arena (the experts, the adaptive swaps' free places and the prompt path's lend region) is also capped at 45% of the machine's total RAM: the cap packs the hottest experts first, and keeps the lend region when the cap holds the whole set and the experts run on one card (a peer start pins the experts and places alone) |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus the E-cores (low-power E-cores take no worker where the Linux kernel lists them), and the first decode windows measure that count against the one with half the E-cores and keep the faster of the two (one info line names it; Inkling 2 Mini runs the half-E-core count unmeasured) |

On a hybrid CPU with neither `pool-workers` nor `pool-affinity` given, the pool times two counts on the first decode
windows: P-cores minus one plus half the E-cores, and P-cores minus one plus every E-core. It keeps the faster of the
two; a result within 2% keeps the smaller count. A given `pool-workers` skips the measurement and runs that count. The
measurement compares only those two counts and does not try a count between them. On some hybrid CPUs a count between
the two is faster than both, so the automatic pick need not land on the fastest count for a given CPU, model and
quantization;
there it can pay to try a few values of `--pool-workers` with `basalt-bench`.

## Server

Command line `--name`; the Where column says which config block takes it.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | entry only | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | entry only | string | name in the file | The model name the API reports. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | server | integer | `8080` | TCP port. |
| `pool-spread` | server | switch | off | In request pools, route requests without a session ID by load first (a replica with room and no prompt read first), with prompt-prefix matching as the tie-break. |
| `listen-fd` | server | integer | none | Serve on the listening TCP socket open on this descriptor (systemd socket activation passes `3`) instead of binding `host` and `port`. Anything else stops the start. `web-port` still binds its own port. Linux only. |
| `web-host` | server | address | `127.0.0.1` | The page's listen address. Needs `web-port`. |
| `web-port` | server | integer, not `port` | none (one port) | The page's own port. The page, its data, `/status` and the model controls listen on `web-host`/`web-port` and the client APIs (`/v1/*`, Anthropic, Kobold, `/metrics`) on `host`/`port`; each answers 404 for the other's routes, `/health` answers on both, and `api-key` guards both. Omitted: one port serves everything. [running](../running.md#the-page-on-its-own-port---web-port) |
| `api-key` | command line | string | none | Require this key on `/v1/*` (`Authorization: Bearer` or `x-api-key`). Command line only. |
| `api-key-file` | command line | path | none | Read that key from the first line of this file, which keeps it out of the process list. Not with `api-key`. Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry or engine | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. Drops a sidecar encoder. |
| `idle-unload` | entry or engine | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry or engine | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, wake in seconds. Linux only. [running](../running.md#sleep---idle-sleep) |
| `model-cache-mib` | server | MiB | off | Park a model the router switches away from in RAM, up to this many MiB over all parked models (least recently used out first), so switching back is a RAM copy and not an SSD load. Several models and Linux only. [models](models.md#parking-models-in-ram) |
| `max-loaded-models` | server | integer, at least 1 | `1` | The most models loaded at once. A request for a loaded model runs at once; one for another model loads it, first ending the models on its cards and, with the count full, the least recently used idle one. Two loaded models never share a card. [models](models.md#several-models-loaded-at-once) |
| `max-queue` | server | integer | off | The most requests waiting for their model's turn; one more gets a 429 with `Retry-After`. [models](models.md#queue-limits) |
| `queue-timeout` | server | seconds | off | The longest a request waits for its model's turn; then it gets a 503 with `Retry-After`. [models](models.md#queue-limits) |
| `min-free-vram-mib` | entry or engine | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry or engine | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `script-filter` | entry or engine | `off`, `auto`, `ban-cjk`, `ban-latin` | off | Suppress cross-lingual script leakage (CJK, Hangul, Kana, Cyrillic, Thai, Arabic, Hebrew, Devanagari) in `--serve` without touching the unhit hot path (hits incur one masked redraw): `auto` applies a `-10` logit penalty on scripts absent from the system/last user turn with adaptive unlock; `ban-cjk` hard-bans (`-inf`) CJK/Hangul even on Chinese/Korean prompts; `ban-latin` keeps Latin inside code spans and fences. Overridable per request via `script_filter`. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `health-loading` | server | `200` or `503` | `200` | The answer of `GET /health` while a model loads (the start-up load, a swap, a wake): `200` answers 200 with `"loaded": false` and the load's percent; `503` answers 503 with the same fields plus `progress` (0..1) and `message`, for a proxy in front that takes any 200 as ready. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `log-colors` | server | auto, on, or off | `auto` | ANSI colors in the server console log: `auto` colors a terminal unless `TERM=dumb` or `NO_COLOR` is set, `on` always colors, and `off` turns colors off. Overrides `BASALT_LOG_COLORS`. |
| `gbnf-grammar` | server | `on`, `off` | off | `on`: a request on any generation API may hold its text to its own `grammar` (GBNF) or `grammar_schema` (a JSON schema); off: such a request gets a 400. The grammar of tools and response formats is `grammar`'s either way. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `more-samplers` | server | `on`, `off` | off | `on`: a request may set `tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*` and `smoothing_*` (they need `top_k` 1 to 64); off: such a request gets a 400. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `session-headers` | server | comma-separated header names | none | HTTP headers read first for a request's session id, before the built-in list (`x-opencode-session-id`, `x-session-id`, `x-claude-code-session-id` and others); the request body's `session_id` comes last. The id picks the slot that keeps the conversation. |
| `force-call-on-reopen` | server | switch | off | For a model that thinks in blocks: when tools are offered and it opens a second thinking block before saying anything or calling a tool, close the block and force a call, as `tool_choice` `required` would. Off: the model decides. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry or engine | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `tfs`, `typical`, `top-a`, `xtc-threshold`, `xtc-probability`, `dynatemp-min`, `dynatemp-max`, `dynatemp-exponent`, `smoothing-factor`, `smoothing-curve` | server | number | the model file's `sampling`, else off | Default for a request that leaves the field out; needs `more-samplers` `on` when it switches the sampler on. Ranges: [sampling](sampling.md). |
| `thinking-temperature` | server | number >= 0 | the model file's `sampling`, else off | Default `thinking_temperature` for a request that leaves it out: the thinking block's temperature; `temperature` applies after `</think>`. See [sampling](sampling.md). |
| `reasoning-effort` | entry or engine | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. See [sampling](sampling.md). |
| `terse` | entry or engine | switch | off | Append the Qwen Sharp terse block to the prompt of a request that sets no `chat_template_kwargs.terse`; a request's own value wins. Qwen4 only. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry or engine | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `reasoning-wrap-up` | entry or engine | `model` or `bare` | `model` | At the thinking budget, `bare` writes only the closing marker. `model` adds the model's wrap-up sentence if available and it fits. See [sampling](sampling.md#thinking). |
| `thinking-loop-tokens` | entry or engine | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `thinking-max-codeblocks` | entry or engine | integer | `0` | End thinking once it completes this many fenced code blocks (` ``` `); `0` turns it off (e.g. `6` to `8`). |
| `answer-room` | entry or engine | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `config` | command line | path | none | The config file. Command line only. |
| `totals-file` | server | path, `none` or `off` | `<config>.totals.json` next to the config; with several models `<config>.totals.<model>.json` (the model's name lowercased, letters, digits and dots) | File that keeps the request and token counts across restarts. `none` or `off`: not kept. With no config file and no `totals-file`, the counts are not kept either. |
| `totals-reset` | server | switch | off | Start the totals fresh: the current file moves to `.prev.json`. |
| `cost-in`, `cost-out` | server | USD per million tokens, at least 0 | `0` | Price of a million input and output tokens, for the dollar figure in the totals. |
| `cost-cache-write`, `cost-cache-hit` | server | USD per million tokens, at least 0 | `cost-in` | Price of a million new (written) and reused (cache-hit) input tokens. A price given on the command line wins over the one saved in the totals file; `POST /api/pricing` changes them while the server runs. |
| `mock-engine` | server | switch | off | Run a scripted engine instead of a model, for clients and tests; `model` is not needed. |
| `script` | server | string, repeatable | a short greeting | The mock engine's answers, in turn; the last one repeats. |
| `tokenizer` | server | directory | `pack/full/tokenizer` | The mock engine's tokenizer (a byte tokenizer if absent). |

### JSON Schema patterns

The grammar converter supports a subset of regular expressions, anchored with `^` and `$`; a string
field's `pattern` becomes a GBNF rule the model must satisfy. Supported: literal text, `.`,
character classes with ranges and negation (`[a-z]`, `[^0-9]`), the shorthand classes `\d` (`[0-9]`),
`\D`, `\w` (`[A-Za-z0-9_]`), `\W`, `\s` (the ASCII whitespace: space, tab, LF, VT, FF, CR) and `\S`,
groups `(...)` and `(?:...)`, alternation `|`, and the quantifiers `*`, `+`, `?`, `{m,n}` (a trailing
`?` is accepted and, the match being anchored, does not change which strings pass). The escapes
`\n`, `\t`, `\r`, `\\`, `\"`, `\[`, `\]`, `\-`, `\xNN`, `\uNNNN` and `\UNNNNNNNN` name the character
they spell. A shorthand also works inside a class (`[\d]` is `[0-9]`).

The pattern matches the decoded string value; the grammar rule matches its JSON encoding. Printable
characters appear raw; `"`, `\` and the control characters appear as their JSON escapes (`\"`, `\\`,
`\t`, `\n`, `\r`, `\f`, `\b`, and `\u00xx` for the control characters without a short escape). A
pattern string therefore always stays inside its quotes and always decodes to valid JSON: `.` and
negated classes cannot swallow the closing quote or a separator, and a raw control byte can never
appear inside the string.

Not supported: the word-boundary assertions `\b` and `\B`, the lookaround forms `(?=`, `(?!`, `(?<=`
and `(?<!`, an anchor inside the pattern, an unanchored pattern, and a negated shorthand (`\D`, `\W`,
`\S`) inside a character class.

If the converter meets a pattern outside this subset it accepts any string for that field and logs a
warning once per grammar (`basalt grammar: warning: unsupported JSON Schema pattern ...`). The request
can still succeed, so a 200 response is not evidence the pattern was enforced. Validate the result in
your application if you rely on the pattern.

### Allowed tools in Responses requests

`/v1/responses` accepts `tool_choice` with `type: "allowed_tools"` and `mode: "auto"` or `"required"`.
List names and types of function or custom tools declared in the same request. For a tool in a
namespace, supply its `namespace` alongside its `name`. The server offers only these tools to the model.

## Model and GPUs

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry or engine | `"0"`, `"0,1"`, `"all"` | GPU 0 alone | Cards, numbered as `nvidia-smi`. The first is the main card; `all` is every visible card in order. Unset with more cards visible: one warning at start. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md) |
| `gpu-mode` | entry or engine | `"peer"`, `"split"`, `"pool"` (server only); `"tensor"` (Qwen4-35B-A3B and Mistral 5 Nano, two cards) | none | What the cards do together. Required when `gpu` names two or more cards, an error with one. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md#modes) |
| `gpu-share` | entry or engine | `"3,1"` | by the mode | Relative shares, one positive number per card in the order of `gpu`. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md#shares) |
| `peer-reserve-mib` | entry or engine | MiB, or a list | 600 | No effect: Muse Glimmer has no `peer` mode. [GPUs](gpus.md) |

## Context and KV cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | entry or engine | tokens | 8192 | Longest context. Every slot reaches it. The KV cache grows with it. |
| `kv` | entry or engine | `fp16`, `fp8`, `int8`, `nvfp4` | `fp16` | KV storage. `int8` stores signed 8-bit codes with an fp16 scale per 64 channels (272 bytes per position and layer against `fp16`'s 512), `fp8` unit-scale E4M3, `nvfp4` Meta's recipe: the 13 global layers store E2M1 codes with an E4M3 scale per 16 channels (144 bytes per position and layer) and the 39 window layers keep fp16 ([guide](../models/museglimmer.md#memory)). Another value is refused, naming the accepted ones; `/v1/models` lists them as `kv` ([models](models.md#requests-and-turns)). |

## Expert cache and memory

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | entry or engine | MiB | 1024 | VRAM kept free on the main card for graphs, scratch and the head. A value given is kept, 0 included. The one exception is the floor the engine needs (128 MiB on Linux, 256 on Windows and WSL2, which a driver pages below): a smaller value is raised to it, and the start log's `VRAM reserve` line says so. |
| `resident-budget-gib` | entry or engine | GiB | auto | No effect on Muse Glimmer, which has no experts. |
| `expert-profile` | entry or engine | file | none | No effect on Muse Glimmer, which has no experts (kept so that upstream command lines and configs still start). |
| `expert-cache` | entry or engine | `auto` or a count | `auto` | No effect on Muse Glimmer, which has no experts. |
| `ram-reserve-mib` | entry or engine | MiB | 2048 | RAM left free for the rest of the system. The serving RAM guard holds it. `0` keeps nothing and turns the guard off. [memory floors](../running.md#memory-floors) |

## Prompt processing

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |

## Drafting

Unless `relaxed-drafting` is on, output is exactly plain decoding's.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | entry or engine | integer, up to 16 | 16 with the DFlash 2 drafter, else 0 | Verify windows of at most N tokens. `0` or `1` turns it off. |

## Slots

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-running` | entry or engine | 1..64 | 1 | The most requests that run at once, vLLM's `max_num_seqs` (running.md). 1 given is the same as leaving it out, on every model. The batch windows and the slots' shared buffers are sized for it at start, so more slots reserve more memory. Slots come from the model's KV pool, made beside one conversation of the whole `max-context`, on one card or several: a card that cannot hold them all beside it gets fewer (the start log says how many), never a smaller context. GLM and ERNIE run one slot and refuse it. |
| `kv-pool` | entry or engine | true, `"full"` or a token count | true | A model with a KV pool backs every slot's cells from one pool, each slot reaching the whole `max-context`. `true`: it grows and shrinks with the conversations. A count (`300000`, `"300k"`, `"1M"`): that many tokens of KV held from start, a floor; above it the pool grows and shrinks as with `true`. `"full"`: each of `max-running` slots holds its whole `max-context`, all allocated at start and never trimmed (`max-running` 1 holds one). A floor that does not fit is refused with the largest count that does. |

With `max-running` set, the JSON `/metrics` response gives `engine.batch_slots_asked` and `engine.batch_slots_granted`
at each start. A solo engine grants one request. In a request pool these figures describe the first replica,
while `live.slots.total` counts the whole pool.
In `/v1/status`, `concurrency.serving` is the capacity and `concurrency.requested` is the requested number,
or the capacity when there is no explicit request.

When the engine reports a memory limit, `engine.batch_slots_reason` names it. For `whole_context_slot_does_not_fit`,
`batch_slots_needed_mib` covers one conversation plus a full-context slot on `batch_slots_cuda` (the start log's CUDA
index). For `slot_budget` and `slot_allocation_failed` it covers the next slot alone. `batch_slots_free_mib` gives the
free memory when measured and `batch_slots_kept_mib` the amount set aside in the budget.

## Stalled requests

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `stall-seconds` | entry or engine | seconds | 60 (`0` = never) | End the engine when a served request's heartbeat (a token, a prompt chunk, a verify window) stops for this long, so the server starts it again instead of a stuck kernel holding the GPU. |

## Conversation cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | entry or engine | integer | 6 | Conversation checkpoints a conversation keeps. `0` reads every prompt from the start. |
| `checkpoint-pool-mib` | entry or engine | MiB | 4096 | Page-locked RAM the checkpoints of every slot share, held from start (never more than the slots can hold). The pool is capped by the host RAM the load leaves. Past it the least recently used checkpoint leaves. An asked pool below two checkpoints stops the start; one that the RAM cap leaves below two is turned off with a warning, and the start goes on without a pool. |
| `prompt-cache-every` | entry or engine | tokens | `0` (off) | Also checkpoint a long message every N tokens, its deepest four (RAM only), so the same message with another ending is read from the checkpoint before the change. Needs the checkpoint pool (`--prompt-cache`); a read across cards takes none. Off by default: a message read in parts cut at these checkpoints rounds differently from one read whole, except at multiples of 2048. |
| `prompt-cache-root` | entry or engine | tokens | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long. |
| `turn-token` | entry or engine | token id | the pack's | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | entry or engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | entry or engine | MiB | 0 (off) | RAM budget for parked conversations, including those from idle slots. |
| `conversation-cache-page-lock` | entry or engine | `"on"` or `"off"` | on | Page-lock the parked conversation RAM tier. With `"off"` the tier still works and the OS can swap its pages out. |
| `conversation-cache-prefault-mib` | entry or engine | MiB | 0 (off) | Optional background preparation of host buffers for conversation parking. The ready and in-flight buffers share the RAM cache budget when enabled. |
| `conversation-cache-slots` | entry or engine | integer | 4 | Most ordinary parked conversations; idle slots have their own count limit within the same RAM budget. |
| `conversation-cache-min-free-mib` | entry or engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | entry or engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-idle-seconds` | entry or engine | seconds | 0 (never) | An idle conversation leaves VRAM once it has had no turn for this long: to RAM or the disk tier when one takes it, else it is dropped. Its cells go back to the KV pool. When a running request wants its room, an expired conversation no tier takes is dropped too, where without this setting it stays in VRAM. |
| `conversation-cache-eviction` | entry or engine | `lru` or `value` | `lru` | Which parked conversation leaves the RAM cache first under pressure: the oldest, or the one whose reuse saves the least prompt reading per MiB kept. |
| `conversation-cache-park-mode` | entry or engine | `auto`, `stream` or `image` | `auto` | How a park reaches the disk tier. `auto` writes it from the session when the RAM tier could never hold the image or RAM cannot admit it, and as a whole image otherwise; `stream` does that wherever the disk tier will take it, the RAM tier keeping only what streaming cannot; `image` always admits the whole image into RAM first, held until the writer has it. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-mib` | entry or engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-queue-mib` | entry or engine | MiB | 4096 | RAM limit for queued snapshots, including the one being written. Direct writes from a session bypass this limit; a park the RAM tier cannot hold is written from the session (`conversation-cache-park-mode`). Set `conversation-cache-disk-mib` to 0 to disable disk caching. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-min-tokens` | entry or engine | tokens | the model's floor (8192 for most) | Store on disk only conversations of at least this many tokens; RAM parking is unchanged. |
| `conversation-cache-dir` | entry or engine | directory | model cache folder | Another folder for the disk tier. |

When `conversation-cache-mib` is enabled, every parked conversation counts toward that RAM budget, including idle slots' own. Idle-slot parks keep their own count limit (up to the larger of `max-running` and `conversation-cache-slots`). Retained K/V is dropped before evicting any park for space, with ordinary parks evicted before idle-slot parks. An image larger than the available RAM budget cannot enter the cache; the disk tier may take it instead. With the RAM tier disabled, idle-slot parks still use the physical RAM admission floor. The `conversation` object of `/metrics` counts both kinds of park in `parked` and `bytes`.

In `/metrics`, `conversation.bytes` also includes the retained pageable reuse buffer. In the park log, "of the tier page-locked" reports the current total locked for the whole tier. Linux `Mlocked` and `VmLck` counters measure OS-locked memory and exclude CUDA-registered host buffers such as expert storage.

## Vision

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry or engine | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. A GPU number runs a sidecar on that card (a slice of its expert cache). `cpu` is slow. Needs a model with a vision projector. 32 MiB and 64 megapixels per image. [running](../running.md#vision---vision) |
| `vision-exe` | entry or engine | path | none | The sidecar encoder executable of a GPU-number or `cpu` `vision`. Default: `basalt-vision` (with the engine's suffix, `.exe` on Windows) beside the engine binary. |
| `vision-cache-mib` | entry or engine | MiB | 1024 | Server cache for encoded images and videos per encoder. Raise it above the combined embedding size to reuse long videos. Active requests can exceed this budget. Zero drops entries after use. With `media-cache` on, verified bytes also occupy RAM. The engine handle cache has its own limit. |
| `media-cache` | entry or engine | switch | off | With `vision` `dynamic`: an image seen before is sent to the engine as the embeddings it still holds, not encoded again, when the engine supports it. |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |
| `video-max-tokens` | entry or engine | 64 to 262144 | the model's own video budget, else 8192 | The most image tokens one video takes over all its frames. Video needs `vision` and FFmpeg 6, 7, 8 or 9 on the machine. [running](../running.md#video) |

Diagnostic flags: [diagnostics](diagnostics.md).

## Control vectors

A GGUF control vector added to the residual stream. The server's `sampling.experimental_speed_projection` switches it for
its requests: `false` runs them as the stock model, bit for bit. One engine has one switch, which every running slot shares.
A split or a peer's prompt stage keeps it on every card: each stage applies the vector to the steered layers it reads.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |

## Thinking in Responses output

`/v1/responses` sends a reasoning item's thinking on exactly one channel, chosen by `reasoning.summary`:

| `reasoning.summary` | The thinking arrives as | Events |
|---|---|---|
| `auto`, `concise`, `detailed` | the item's `summary` (one `summary_text` part); no `content` | `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` / `.done`, `response.reasoning_summary_part.done` |
| omitted, `null`, `none` | the item's `content` (one `reasoning_text` part); `summary` is `[]` | `response.reasoning_text.delta` / `.done` |

The summary channel carries the raw thinking at every level: Basalt does not summarize it. Codex asks for `auto` and
shows the thinking as its reasoning summary. Clients that read `reasoning_text`, as open-weight servers send it, omit
`reasoning.summary`. Any other value is refused (400). A reasoning item sent back in `input` reaches the prompt once,
from its `content`, else Basalt's own `encrypted_content`, else its `summary`.

## Imported Responses history

`/v1/responses` replays explicit `input_text` from an `agent_message` item as assistant history.
Basalt marks encrypted parts as unavailable without decoding them. An agent message with no readable
text is skipped. If no readable conversation remains, send the retained history or a new user message.
