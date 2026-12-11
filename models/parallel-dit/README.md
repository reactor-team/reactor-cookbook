# Parallel DiT: one step across several GPUs

Parallel DiT is a small diffusion transformer (DiT) that generates frames from a
prompt with classifier-free guidance. It runs each step on one GPU, or splits
the step across the GPUs of the instance in one of four ways:

| Strategy | GPUs | Each GPU holds | The GPUs exchange |
| --- | --- | --- | --- |
| `cfg` | 2 | the full model, and one of the two guidance passes | one prediction per denoising step (all-gather) |
| `sequence` | 2, 4, 8 | the full model, and a part of the tokens | queries, keys, values and attention output (all-to-all) |
| `tensor` | 2, 4, 8 | a part of every weight matrix | each attention and MLP output (all-reduce) |
| `cfg+sequence` | 4, 8 | the full model, one guidance pass, and a part of its tokens | both of the above, each in its own process group |

It is the working example for the
[Parallelism Strategies](https://docs.reactor.inc/deploy/development/parallelism)
guide: `parallel_dit_backend.py` holds the same code as the guide, with a
process group passed to every collective so the strategies combine. The network
has fixed random weights from a seed, so the example needs no weight files, and
every strategy draws frames close to those of one GPU.

## What we measured

`bench.py` timed one step (all denoising steps, then the decode) on NVIDIA B200
GPUs in one machine, for two sizes of the network. "Max diff" is the largest
difference from the one-GPU frames, in 8-bit pixel levels.

**The larger network** (`parallel_dit_large.yaml`: 16,384 tokens, 24 layers,
hidden size 2048, 4 denoising steps):

| Strategy | GPUs | Step | Speed-up | Max diff |
| --- | --- | --- | --- | --- |
| none | 1 | 609 ms | 1.00x | 0 |
| cfg | 2 | 321 ms | 1.90x | 0 |
| sequence | 2 | 406 ms | 1.50x | 0 |
| tensor | 2 | 421 ms | 1.45x | 10 |
| sequence | 4 | 246 ms | 2.48x | 0 |
| tensor | 4 | 328 ms | 1.86x | 10 |
| cfg+sequence | 4 | 235 ms | 2.59x | 0 |
| sequence | 8 | 169 ms | 3.61x | 0 |
| tensor | 8 | 281 ms | 2.17x | 10 |
| cfg+sequence | 8 | 159 ms | 3.83x | 0 |

**The default network** (`parallel_dit.yaml`: 4,096 tokens, 12 layers, hidden
size 1024, 4 denoising steps) takes 23.5 ms on one GPU, and every split is
slower: from 35 ms for `cfg` on 2 GPUs to 90 ms for `sequence` on 8. At this
size, each layer's compute is short, so the exchanges cost more than they save:
`sequence` and `tensor` exchange data in every layer of every denoising step.

What this shows:

- **Split only a step that is long enough.** A step of a few tens of
  milliseconds is already short, and the exchanges make it longer. Measure
  before you deploy on more GPUs.
- **CFG parallelism comes close to 2x** on 2 GPUs for the larger network,
  because the two passes exchange one prediction per denoising step. On the
  default network it is slower too.
- **Sequence parallelism scales with GPUs** for long sequences, and **CFG plus
  sequence** is the fastest on 4 and 8 GPUs.
- **Tensor parallelism gains the least.** It adds two all-reduces to every
  block. Use it when the model does not fit on one GPU.
- **The frames are close, not identical.** In bfloat16, adding partial sums in
  a different order changes some pixels: up to 10 levels for tensor
  parallelism here. In the default network, tensor parallelism differs by up to
  11 levels, and sequence and CFG plus sequence on 8 GPUs by up to 8. The CPU
  tests, in float32, stay within 1 level.

## Prerequisites

- Python 3.12 with `torch`, `numpy` and `pyyaml` (the versions in
  `requirements.txt`), and `reactor-runtime` 3.12.1 for the tests.
- For `bench.py`: one machine with 2, 4 or 8 NVIDIA GPUs.
- For a deploy: the `reactor` CLI, signed in, and an allocation of that many
  GPUs in one instance.

## Run the tests

The tests run on CPU, with the gloo backend in place of NCCL. They start 2 or 4
processes for each strategy and check that its frames match the frames of one
process, within one 8-bit level per pixel:

```sh
pip install "reactor-runtime==3.12.1" torch numpy pyyaml pytest
PYTHONPATH=. python -m pytest tests/ -q
```

## Measure on your GPUs

`bench.py` starts one process per GPU for each strategy that fits the GPUs of
the machine (`--config parallel_dit_large.yaml` for the larger network), as `DistributedRunner` does in a deployment, and prints the median
step time, the speed-up over one GPU, and the largest pixel difference from the
one-GPU frames:

```sh
python bench.py --steps 30
```

`bench.py` times `generate()` in each process. It does not go through
`DistributedRunner`, so it leaves out the runner's transfer of the frames to the
application.

Change the network in `parallel_dit.yaml` (`hidden`, `layers`, `grid`,
`denoise_steps`) to see how each strategy scales with the model and the token
count.

## Deploy

Set the strategy and the GPU count in `parallel_dit.yaml`, for example:

```yaml
strategy: cfg+sequence
world_size: 4
```

In `reactor.yaml`, set `model.name` to `<your-org>/parallel-dit`, with your
account's slug (`reactor whoami` prints it). Create the project, then deploy on
the same number of GPUs in one instance:

```sh
reactor project create your-org/parallel-dit
reactor deploy production --gpu NVIDIA_B200x4 --desired 1
```

`reactor run --gpus all` runs it on your own machine. The model needs no
weights, so there is nothing to prepare.

Open the [Reactor Sandbox](https://reactor-sandbox.vercel.app/), choose
**Production**, paste an API key of the same account, and choose
`your-org/parallel-dit`. Each step sends 4 frames on `main_video`. Every 24
steps, the model sends `step_timing`: the strategy, the GPU count, and the mean
step time, measured by the runtime around each step.

Stop the instance with `reactor scale production --desired 0`.

## Commands and messages

- `set_prompt`: what to generate. Each prompt picks its own scene. Up to 500
  characters.
- `set_guidance`: the classifier-free guidance scale, from 1 to 12.
- `step_timing` (message): `strategy`, `gpus`, and `mean_ms` over the last 24
  steps.

## Files

| File | Half | What it does |
| --- | --- | --- |
| `parallel_dit.py` | application | The `ReactorApp`: starts a `DistributedRunner` with one worker per GPU, builds each step's input, sends the frames and `step_timing` |
| `parallel_dit_types.py` | application | `DiTState` (the commands), `DiTOutput` (`main_video`), `StepTiming` |
| `parallel_dit_model.py` | model | `ParallelDiTModel` with `load()`, `generate()` and `reset()`, and `DiTInput` / `DiTResult`. No runtime import |
| `parallel_dit_backend.py` | model | The network, the process groups, and the three strategies |
| `parallel_dit_config.py` | — | Reads `parallel_dit.yaml` and refuses a strategy that does not fit the GPU count or the network |
| `bench.py` | — | Times each strategy on this machine's GPUs |
| `parallel_dit_large.yaml` | — | A larger network for `bench.py` |
| `tests/test_parallel_dit.py` | — | Every strategy matches one process; the settings checks; the application half |

## Notes

- **Rank 0 returns the frames.** The runner returns only rank 0's result, so
  sequence parallelism gathers the tokens onto rank 0 before the decode, and
  the other ranks return no frames.
- **Every rank builds every process group**, in the same order, as
  `torch.distributed.new_group` requires, even the groups it is not in.
- **The same noise on every rank.** Each step seeds its noise from the
  session's step count, on the CPU, so every rank draws the same latents and
  takes its own part.
- **Tensor parallelism slices the full weights after building them.** A real
  model loads only its own slices, so that no GPU holds the full weights.
