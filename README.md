# modal-tweet

Zero-management CLI for turning rough notes into candid, anti-slop X posts using [`google/diffusiongemma-26B-A4B-it`](https://huggingface.co/google/diffusiongemma-26B-A4B-it) and [`micic-mihajlo/diffusiongemma-tweet-v5-lora`](https://huggingface.co/micic-mihajlo/diffusiongemma-tweet-v5-lora) on serverless [Modal](https://modal.com) GPUs.

One command. No manual deploy, no server management, no idle GPU bill.

```bash
modal-tweet "shipped a tiny cli that wakes an A100 on demand and sleeps to $0"
```

## How it works

1. **First run:** If you are not logged in to Modal, `modal-tweet` opens your browser for Modal OAuth (`modal setup`). If the GPU worker is not deployed yet, it deploys it automatically.
2. **Every run after:** Modal wakes an `A100-80GB` container (loading the cached ~52 GB model from a persistent Modal Volume), generates your post with DiffusionGemma's block-diffusion `EntropyBoundSamplerConfig`, and prints only the post to `stdout`.
3. **Auto-sleep:** After 90 seconds of inactivity, Modal scales the GPU container down to zero (`$0/sec`).

Because `stdout` contains only the post text, it pipes cleanly:

```bash
modal-tweet "rough context dump here" | pbcopy
echo "rough context dump from a file" | modal-tweet
```

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13:

```bash
uv tool install .
```

Then run it directly:

```bash
modal-tweet "your rough note here"
```

## Development

The project enforces strict formatting, linting, and static type checking via `ruff` (`select = ["ALL"]`), `basedpyright` (`typeCheckingMode = "all"`), and `pytest`:

```bash
uv sync
uv run ruff format --check
uv run ruff check
uv run basedpyright
uv run pytest
```

## License

Apache-2.0.
