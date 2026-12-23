# Models

This fork serves one model, Muse Glimmer 1.5, as a `.basalt` file. The server reads the architecture from the file; a pack of
any other model is refused with an error that names its architecture. Several packs can share one address
([router](../configuration/models.md)). [models.json](models.json) lists the model for programs to read: `packs` are the file
names published at `pack`, and `recommend` holds suggested defaults for programs that write a config: `kv` is the `--kv` values
to try in order, and `context` the `--max-context` the guide's setups use (never above `maxContext`; a card that holds less
takes less).

| | Muse Glimmer 1.5 |
| --- | --- |
| Architecture id | `museglimmer` |
| Packs | `Muse-Glimmer-1.5-30B-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), or built from Meta's NVFP4 release bit for bit ([guide](museglimmer.md#pack)); dense STQ (`PAIR1`) packs supported ([STQ](museglimmer.md#stq-packs)) |
| Layers | 52 layers (39 with a 2,048 window, 13 global); dense |
| Context | default 8,192; `--max-context` sets it, up to 1,048,576 |
| Drafting | DFlash 2 drafter in the pack, on; `--spec` default 16 |
| Chat, tools, thinking | yes; `<atem:function_calls>` tools |
| Reasoning effort | `low`, `medium`, `high`, `xhigh`; `max` is `xhigh`, `none` is `low`, a number the nearest |
| Images | `--vision dynamic` only |
| Video | yes, `--vision dynamic` |
| `--kv` | fp16 (default), int8, fp8, nvfp4 |
| `gpu-mode peer` | refused |
| `gpu-mode split` | up to 8 cards, the main card filled first |
| Cards by default | the main card alone |
| Parallel slots | yes, up to 64 |
| Idle sleep, wake | not measured |
| `basalt-bench --quality` | yes |
| Guide | [guide](museglimmer.md) |
| Precision | [precision](../precision/museglimmer.md) |
