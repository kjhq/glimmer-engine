<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

This is a fork of [Basalt](https://github.com/jesdga95/basalt) that serves only **Muse Glimmer 1.5**. The engine code, converters
and docs of Basalt's other models are removed; for those, use [upstream](https://github.com/jesdga95/basalt).

It is a local inference engine and server. It runs on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the
integrated Blackwell of the DGX Spark and the RTX Spark (Arm64, sm_121), optionally split over more GPUs. The server speaks the
OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

## What this fork changes

Beside the removal: faster decoding in long chats, faster prompts, and fixes for tool calls. Measured against upstream v0.11.0 on
one card with the same pack, an int8 KV cache and one chat (less time is better):

| Chat length | Time of a decode round | Time to read the whole prompt |
| --- | --- | --- |
| 2K tokens | 4% less | |
| 32K tokens | 10% less | 26% less |
| 100K tokens | 20% less | 39% less |
| 180K tokens | 27% less | 47% less |

A message added to a chat of about 90K tokens gets its first token 30 to 40% sooner. Perplexity over 20,000 tokens stays within
0.15% of upstream's at 32K and 100K. How close this is to what a card can do: [the card's limit](docs/hardware-limit.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.

## Quick start

Build from source, which also makes `.venv`, the server's Python environment (and fetches
[uv](https://docs.astral.sh/uv/getting-started/installation/) when it is not installed):

```sh
git clone https://github.com/kjhq/glimmer-engine basalt
cd basalt
cmake --workflow --preset release         # bin/basalt, bin/basalt-bench, bin/basalt-device, and .venv
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. The
tests, or a generator of your own: [building](docs/building.md). From a release archive: [install](docs/install.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and warns when FFmpeg is missing for video; `basalt serve` runs the same checks before it starts. On Windows it needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [NVFP4 pack](docs/models/museglimmer.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Muse-Glimmer-1.5-Basalt Muse-Glimmer-1.5-30B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Muse-Glimmer-1.5-30B-NVFP4.basalt", "alias": "glimmer", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":256,"reasoning_effort":"low"}'
```

In PowerShell:

```powershell
$body = '{"model":"glimmer","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":256,"reasoning_effort":"low"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Model

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |

It also reads documents (PDF, text) and video. Its limits, flags and cards: [models](docs/models/index.md).

STQ-Trellis packs (`PAIR1`) store the weights in fewer bits, for smaller cards: [STQ packs](docs/models/museglimmer.md#stq-packs),
[measured quality](docs/precision/museglimmer.md#stq-packs).

## Video

A video is named like an image in a chat message, and needs `--vision` and FFmpeg on the machine.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md), [install from an archive](docs/install.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Model:** [overview](docs/models/index.md), [Muse Glimmer 1.5](docs/models/museglimmer.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Speed:** [how close decoding is to the card's limit](docs/hardware-limit.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Basalt:** [jesdga95](https://github.com/jesdga95) and its [contributors](https://github.com/jesdga95/basalt/graphs/contributors) wrote the
  engine this fork is cut from. To support that work: [sponsor upstream](https://github.com/sponsors/jesdga95).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose video
  and dense kernel designs are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Model:** [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5 and its DFlash 2 drafter), under the licence on its card;
  [the packs](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) are upstream's.

## License

MIT, see [LICENSE](LICENSE).
