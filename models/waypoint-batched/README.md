# Waypoint: four sessions on one GPU, in one batch

[Waypoint 1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B) is Overworld's
world model. A client uploads a seed image, and the model generates a world
from it, four frames per step at 1280×720, steered live by keyboard and mouse
controls.

One Waypoint session uses only part of a B200. This folder serves four sessions
from one instance, each in real time: a **model server** holds the weights once
and steps every session's world together, in one forward pass over a batch of
four, and four **session runtimes**, one per session, call it.
[`../waypoint`](../waypoint) is the same model serving one session per
instance. The client sees the same model in both: the same commands, messages,
and track.

## What we measured

On one NVIDIA B200, every world stepping back to back, as the model server runs
them while every session steps (`bench.py` times the same loop). A world plays
in real time at 60 frames per second, a step every 66.7 ms.

| Worlds | Step, bfloat16 | Frames per second per world | Step, `fp8w8a8` | Frames per second per world |
| --- | --- | --- | --- | --- |
| 4 | 53.6 ms | **75** | 51.9 ms | **77** |
| 6 | 78.7 ms | 51 | 73.6 ms | 54 |
| 8 | 103 ms | 39 | 94.5 ms | 42 |

Four worlds play in real time on one GPU, where one world on its own takes
27 to 31 ms per step and leaves most of the GPU idle. Six and eight do not
reach 60 frames per second: at six, the transformer alone takes most of the
step's budget. The GPU memory is about 13 GiB at four worlds and 22 GiB at
eight.

Served live on one B200 through the model server and four session runtimes,
four clients each received 67 to 70 frames per second over WebRTC. Every step
served all four sessions, in 47 to 53 ms, and starting a new world in one
session left the others' frame rates unchanged.

## How the batch works

A session runtime sends one step request at a time. The model server waits up
to 20 ms (`batch_window`) for the other sessions' requests, and stops waiting
as soon as every live session has one waiting. It then hands them to
`WaypointServer.step()` together, and the model steps those worlds in one
forward pass. Each session keeps its own row of the batch, by slot, from the
moment its session runtime connects.

`world_engine` steps one world, so `waypoint_backend.py` changes four things.
It replaces the engine's objects with subclasses and edits none of its modules:

- **One KV cache row per world.** Each row records which slots of the cache
  hold its own history, so a world that starts or resets sees only its own
  frames, and a step stores a frame only for the rows that asked for one.
- **A transformer that takes a batch.** Every row is at the same frame of one
  shared clock. The positions are rotary, so where on that clock a world
  started does not change what it sees.
- **Dense attention once a window is full.** The 18 local layers attend over
  the last 16 frames. Once every world in the step has 16 frames, they attend
  over the whole window with cuDNN, without a mask, about 2.4 times faster than
  the masked attention they replace.
- **One autoencoder state per world**, sharing the weights. A step decodes the
  frames of each world's previous step on a second CUDA stream while its own
  forward pass runs, so the decode costs no step time.

What this costs:

- **Every step runs the whole batch.** A step costs the same GPU time for one
  world as for four: a row whose session is paused, or has no client, is
  computed and its result dropped. Set `max_batch` to the sessions you serve.
- **Frames arrive one step late**, about 55 ms, because they are decoded
  during the next step.
- **A new world starts on the shared clock's next eighth frame.** The model's
  global layers keep one frame in eight. A seed waits up to seven steps, about
  half a second, for such a frame, and the session shows the seed meanwhile.
- **A new world slows the batch for a second.** Until a world has 16 frames,
  the local layers of the whole batch use the masked attention.
- **A model server restart ends every session on the instance**, not one.

## Batching or taking turns

Another way to serve several sessions from one copy of the weights is to keep
`max_batch` at 1 and let the sessions take turns: before each step, the model
server puts that session's world on the engine. Every session then waits for
every other session's step, so the frame rate each one gets falls with each
session added; on a B200, two sessions taking turns each get less than 60
frames per second. A batch spends the GPU on one larger forward pass instead,
which takes far less than one pass per world.

## Check that worlds stay apart

`tests/test_batching.py` checks the batching against `world_engine` itself:

- each row of the KV cache behaves as its own upstream cache fed only that
  world's frames, across random resets and idle steps (on the CPU);
- a batch of one renders what the upstream engine renders from the same seed,
  noise, and controls, to within rounding: the batched kernels round a few
  values differently, about 0.3 levels of 255 on the first frame, and the model
  compounds it to about 3.5 by the twelfth;
- two rows of one batch given the same world, noise, and controls render the
  same frames, byte for byte, and a third world in the same batch renders its
  own;
- the dense attention computes what the masked attention computes, to within
  kernel rounding.

The GPU checks need the weights folder:

```sh
WAYPOINT_WEIGHTS=./weights PYTHONPATH=. python -m pytest tests/test_batching.py -q
```

## Prerequisites

- The `reactor` CLI, up to date (`reactor upgrade`), signed in with
  `reactor auth login`.
- An allocation of NVIDIA B200 GPUs on your account. For another GPU, see
  [Choose the number of worlds](#choose-the-number-of-worlds).
- `uv`, to run `prepare_weights.py`.

## Prepare the weights

The weights folder holds the checkpoint and the autoencoder its config names.
Each file is pinned to a commit and a SHA-256, and the model reads only this
folder: nothing downloads when it starts.

| File | Source |
| --- | --- |
| `config.yaml`, `model.safetensors` | [`Overworld/Waypoint-1.5-1B`](https://huggingface.co/Overworld/Waypoint-1.5-1B) at `391f92827075edcf4a8b3c8a2ddae010698f8636` |
| `taehv1_5/taehv1_5.pth` | [`Overworld-Models/taehv1_5`](https://huggingface.co/Overworld-Models/taehv1_5) at `a0253886b13b9c4c3bd224bd479be03f5988a3df` |

The engine, [`world_engine`](https://github.com/Overworldai/world_engine), is
installed in the image at commit `b3f1e725b222679a517632918cc78bba0c9fa433`
(tag 1.5.6).

```sh
uv run prepare_weights.py --output ./weights
```

The folder is about 3.7 GB.

## Run it on your machine

`reactor run` starts one container and no model server, so it cannot run this
folder; it runs [`../waypoint`](../waypoint), one session. `serve_local.sh` starts the processes one instance runs, the model
server and a session runtime for each session, on a machine with a GPU. Run it
in a Python environment with `requirements.txt` and the Reactor Runtime release
`reactor.yaml` pins:

```sh
./serve_local.sh ./weights
```

Session runtime `i` listens on port `8080 + i`. The model server compiles its
kernels when it loads, which takes a few minutes; the session runtimes wait for
it. Connect a client to each port in local mode, for example with the Python
SDK, `Reactor(model_name="waypoint-batched", local=True, api_url="http://localhost:8081")`.

## Deploy

In `reactor.yaml`, set `model.name` to `<your-org>/waypoint-batched`, with
your account's slug (`reactor whoami` prints it). Create the project, then
deploy it on one B200 with the weights folder:

```sh
reactor project create your-org/waypoint-batched
reactor deploy production --gpu NVIDIA_B200 --desired 1 --weights ./weights
```

The deploy builds the folder on the Reactor platform, pushes the weights, and
starts one instance with one model server and four session runtimes. The
session count follows `runtime.model_server.max_batch`. The first deploy can
take several minutes: it builds the image, pushes the 3.7 GB weights folder,
and the model server compiles its kernels when it loads.

Open the [Reactor Sandbox](https://reactor-sandbox.vercel.app/) in up to four
tabs. In each, choose **Production** as the endpoint, paste an API key of the
same account, choose `your-org/waypoint-batched`, and start a session. Upload
an image with `set_image`, then walk with `set_action`. A fifth session waits
for a free session runtime; to serve more at once, run more instances:
`reactor scale production --desired 2`.

## Read the logs

```sh
reactor logs production --follow
```

The model server logs each session runtime that connects to it, then, every 10
seconds, how many sessions each step served and the step time:

```text
INFO waypoint_server: session runtime 0 opened (generation 1)
INFO waypoint_server: 178 steps in 10 s: 4.0 sessions per step, mean step 47.1 ms, busy 83%
```

`sessions per step` below the number of sessions with a client means the
sessions are not stepping together. These lines name no session, so read them in the
environment's logs, not in one session's (`--session`).

## Choose the number of worlds

`runtime.model_server.max_batch` in `reactor.yaml` sets the rows of the batch,
and so the sessions per instance. Run `bench.py` on the GPU you deploy on, and
pick the largest count whose `fps_per_world` stays above 60:

```sh
python bench.py --weights ./weights 2 4 6
```

Each world holds about 2 GiB of GPU memory, mostly its KV cache, beside the
weights. `quant: fp8w8a8` in `config.yml` makes a step a few percent faster on
a B200, with frames that look the same.

## Size the shared memory

Each session runtime has two shared-memory blocks: one for its request and one
for its result. `model.resources.sessions.shared_memory` sizes them; the
defaults are 1 MiB for the input and 32 MiB for the output. A block has to hold
the largest pickled payload that crosses it:

| Block | Largest payload | Size | Set to |
| --- | --- | --- | --- |
| `input` | the step that carries the seed frame, 1280×720×3 | 2.6 MiB | `4Mi` |
| `output` | four 1280×720 frames | 10.5 MiB | `16Mi` |

A payload that does not fit fails its step with `PayloadTooLarge`, which names
its size and the key to raise.

## Stop

Closing the clients leaves the instance running. Scale it to zero:

```sh
reactor scale production --desired 0
```

## Files

| File | Half | What it does |
| --- | --- | --- |
| `waypoint.py` | application | The `ReactorApp`: the step hooks, `set_image`, `reset`, and the status message |
| `waypoint_types.py` | application | `WaypointState` (the commands), `WaypointOutput` (`main_video`), `WaypointStatus` |
| `waypoint_server.py` | model server | `WaypointServer`: loads the model once, one row per session |
| `waypoint_model.py` | model | `WaypointModel` with `load()`, `generate()` for every asking row, and `reset()` of one row; `WaypointInput` / `WaypointResult`. No runtime import |
| `waypoint_backend.py` | model | The batched engine on the GPU, built on `world_engine` |
| `waypoint_assets.py` | model | `config.yml` and the weights folder's layout |
| `prepare_weights.py` | — | Builds the weights folder |
| `serve_local.sh` | — | Runs the model server and the session runtimes on one machine |
| `bench.py` | — | Times the batched model at several world counts |
| `tests/test_waypoint.py` | — | Tests the halves, the model server, and the weights folder without a GPU |
| `tests/test_batching.py` | — | Checks the batching against `world_engine` |

```sh
PYTHONPATH=. python -m pytest tests/ -q
```

## Learn more

- [Deploy Waypoint](https://docs.reactor.inc/deploy/development/video/waypoint):
  the model, its commands, and the Sandbox.
- [Serve several sessions](https://docs.reactor.inc/deploy/development/reactor-app/concurrent-sessions):
  the model server, batching, and state kept for each session.

The model is Overworld's Waypoint-1.5-1B, under the
[Apache 2.0 license](https://huggingface.co/Overworld/Waypoint-1.5-1B), run
through Overworld's [`world_engine`](https://github.com/Overworldai/world_engine).
