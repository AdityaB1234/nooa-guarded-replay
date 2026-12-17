# NOOA Guarded Replay

## Requirements

- Python 3.12 or newer
- `uv`
- A NOOA-compatible model configured with credentials

The project dependency `nooa[cli,tracing,viewer]==0.0.12` is installed from the locked dependency file.

## Setup

```bash
uv sync --locked
uv run --locked nooa connect
```

In the guided setup, choose the provider for your model endpoint, enter its
endpoint URL and exact model ID, and provide the name of the environment
variable containing your API key (for NVIDIA, commonly `NVIDIA_API_KEY`). For
the demos, save the model with the alias
`nemotron-3-ultra-550b-a55b`. The wizard checks the connection and saves the
profile to `~/.config/nooa/llm_config.yaml` by default.

## Build

```bash
uv build
```

## Run

Validate the fixed dataset without making model calls:

```bash
uv run --locked nooa-guarded-replay --generate-only
```

Run three cases with the configured model:

```bash
uv run --locked nooa-guarded-replay --limit 3
```

Run the five-family benchmark, replacing `<model-alias>` with a configured model alias:

```bash
RUN=$(uv run --locked python -B -m nooa_guarded_replay.benchmark_runner --phase prepare --model <model-alias>)
uv run --locked python -B -m nooa_guarded_replay.benchmark_runner --phase capture --run "$RUN"
uv run --locked python -B -m nooa_guarded_replay.benchmark_runner --phase offline --run "$RUN"
uv run --locked python -B -m nooa_guarded_replay.benchmark_runner --phase live --run "$RUN"
uv run --locked python -B -m nooa_guarded_replay.benchmark_runner --phase summarize --run "$RUN"
```
