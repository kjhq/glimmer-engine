# Install from a release archive

This walkthrough uses one Blackwell GPU and an x64 computer. For an Arm64 computer use the [Arm64 guide](arm64.md).
Use a terminal on Linux or PowerShell on Windows. Run one command at a time and stop at the first error.

## 1. Check your computer

Run `nvidia-smi`. If it cannot see your card, install or update the NVIDIA driver first. Check the GPU, driver,
CUDA 13 runtime libraries and operating system against the [platform requirements](platforms.md).
The CUDA version in the driver report alone does not tell you whether cuBLAS is installed.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), reopen the terminal and run `uv --version`.
The release contains a compiled engine. You can skip the compiler and CMake steps.

## 2. Extract the engine

Open the repository's **Releases** page and expand **Assets**. No archive there yet: build from source instead
([README](../README.md#quick-start)) and go on with step 3. Upstream Basalt's archives are another engine build, with every model. Choose the archive
whose name contains `windows-x64` or `linux-x64` for your system. Skip the source code downloads.
Use **Extract All** on Windows or your archive manager on Linux. Open a terminal in the extracted folder
where you see `bin`, `serve`, `pyproject.toml` and `uv.lock` together.

Run `uv sync` there. This creates a private Python environment in `.venv`. Leave it in place.
Check the installation before downloading a model.

| System | Command |
| --- | --- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux | `./bin/basalt doctor` |

Resolve any failed check first. If Windows reports a missing cuBLAS DLL, check that the CUDA 13 library folder
is on PATH and reopen PowerShell after changing it.

## 3. Load one model

Check free disk space against the [pack size](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/tree/main).
In the same folder, run the download command below. It creates the `models` folder.

```sh
uv tool run --from huggingface-hub hf download jesdga/Muse-Glimmer-1.5-Basalt Muse-Glimmer-1.5-30B-NVFP4.basalt --local-dir models
```

Create a plain text file named `basalt_config.json` next to `pyproject.toml`. On Windows, show file extensions
and check that the name does not end in `.txt`. Paste the following into the file and save it.

```json
{
  "version": 2,
  "models": [{"model": "models/Muse-Glimmer-1.5-30B-NVFP4.basalt", "alias": "glimmer", "gpu": 0, "kv": "int8", "max-context": 8192}],
  "server": {"port": 8080}
}
```

| System | Start the server |
| --- | --- |
| Windows | `.\bin\basalt.exe serve --config basalt_config.json` |
| Linux | `./bin/basalt serve --config basalt_config.json` |

## 4. Check that it works

Leave the terminal open. Visit <http://127.0.0.1:8080/health> in a browser. The server can answer before the
weights are ready. Refresh until `loaded` is true. If the server exits, look for the first error in the terminal.
For a missing pack, check the filename inside `models` against the path in the JSON file.

Set your OpenAI-compatible client's base URL to `http://127.0.0.1:8080/v1` and model to `glimmer`.
Or send the [sample request](../README.md#quick-start) from a second terminal. Stop the server with Ctrl+C
in the first terminal. Next time, reopen the same folder and run only the start command in step 3.
