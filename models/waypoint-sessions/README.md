# Waypoint: two sessions on one GPU

[Waypoint 1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B) is Overworld's
world model. A client uploads a seed image, and the model generates a world
from it, four frames per step at 1280×720, steered live by keyboard and mouse
controls.

One Waypoint session keeps a B200 about half busy. This folder serves two
sessions from one instance: a **model server** holds the weights once and a
separate world for each session, and two **session runtimes**, one per session,
call it. [`../waypoint`](../waypoint) is the same model serving one session per
instance, and this folder is that one converted.

## What we measured

We deployed this folder on Reactor on one NVIDIA B200, and measured it with one
client and with two. Each client walked forward through its own world:

| Sessions on the instance | Frames per second, at each client | GPU busy | Mean step |
| --- | --- | --- | --- |
| 1 | 51.5 | about 47% | 28 ms |
| 2 | 44 to 50 | 85% to 96% | 32 ms |

Each of two sessions gets 85% to 97% of the frame rate one session gets alone,
from the same GPU. With two sessions the GPU is already about 90% busy, so we
serve 2 per B200.

The frame rates are what each client received over WebRTC. The model server
generates more: 4 frames per step, about 67 frames a second for one session and
about 56 for each of two. The client receives fewer of them. The busy share and
mean step come from the model server's log lines during the same runs.

## When to use several sessions per instance

By default every session gets its own instance: its own GPU and its own copy of
the weights. Several sessions per instance pays off when one session uses only
part of the GPU's time, as Waypoint does on a B200.

What you give up:

- **GPU time is shared.** Sessions take turns on one GPU, so each extra
  session adds to every session's wait for its frames.
- **A model server restart ends every session on the instance**, not one.
- **Each step crosses processes.** The runtime copies the request and the
  result through shared memory: for Waypoint, about 10.5 MiB of frames each
  step.

## What changes

The client sees the same model: the same commands, messages, and track.
`python -m reactor_runtime.schema` renders the same schema from both folders.
Compare them to see the conversion:

```sh
diff -r ../waypoint .
```

Four things change:

1. **`waypoint_server.py` is new.** `WaypointServer` subclasses the runtime's
   `ModelServer`. It loads `WaypointModel` once and keeps one world for each
   session, by slot. Before a step, it puts that session's world on the
   engine. If the engine fails, for example with a CUDA error, it reports
   itself unhealthy, and the deployment restarts it.
2. **`waypoint_model.py` gains `save_world()` and `load_world()`.** The engine
   holds one world at a time: its KV cache, its frame counter, and the
   autoencoder's streaming decoder. The two methods move a world off the engine
   and back on. The tensors stay on the GPU, so a switch costs about 0.5 ms on
   a B200.
3. **`waypoint.py` holds a `ModelClient` in place of the model.**
   `ModelClient.connect()` in `load()` waits until the model server is ready,
   and `generate()` calls `self.engine.step(input)`. A `@session_started` hook
   calls `self.engine.reset()`, which gives each new session an empty world on
   the model server. If the model server has dropped the session's world, the
   next step starts it again from the seed.
4. **`reactor.yaml` names the model server, the session count, and the shared
   memory.** See [Size the shared memory](#size-the-shared-memory).

### Keeping each session's world its own

Each session explores its own world, so the model server must never step one
session's world with another's cache. `WaypointServer` keeps a parked world for
each slot and swaps it onto the engine before each step. The runtime's hooks
manage the slots: `session_opened()` gives a slot an empty world, and
`session_closed()` drops it.

We checked this on a B200, with the random noise of each step fixed. We
stepped two worlds in turns through `WaypointServer`. Each gave the same
frames, byte for byte, as the same world stepped alone, on 24 of 24 steps. With
the swap turned off, the frames differed on 23 of 24 steps.

## Prerequisites

- The `reactor` CLI, up to date (`reactor upgrade`), signed in with
  `reactor auth login`.
- An allocation of NVIDIA B200 GPUs on your account. For another GPU, see
  [Choose the number of sessions](#choose-the-number-of-sessions).
- An API key of the same account, for the client.
- `uv`, to run `prepare_weights.py` and the client.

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

The folder is about 3.7 GB. `../waypoint` reads the same layout.

`reactor run` starts one container and no model server, so it cannot run this
folder. Run [`../waypoint`](../waypoint) locally to try the model, and deploy
this folder to try two sessions.

## Deploy

In `reactor.yaml`, set `model.name` to `<your-org>/waypoint-sessions`, with your
account's slug (`reactor whoami` prints it). Create the project, then deploy it
on one B200 with the weights folder:

```sh
reactor project create your-org/waypoint-sessions
reactor deploy production --gpu NVIDIA_B200 --desired 1 --weights ./weights
```

The deploy builds the folder on the Reactor platform, pushes the weights, sends
the session count from `reactor.yaml`, and starts one instance. That instance
runs one model server and two session runtimes. The first deploy can take
several minutes: it builds the image, pushes the 3.7 GB weights folder, and the
model server compiles its kernels when it loads.

## Open two sessions

**In a browser.** Open the [Reactor Sandbox](https://reactor-sandbox.vercel.app/)
in two tabs. In each, choose **Production** as the endpoint, paste your API key,
choose `your-org/waypoint-sessions`, and start a session. Upload a different
image with `set_image` in each tab, then walk with `set_action`. Both worlds
play at the same time, from the one instance.

**From a script.** The client opens the sessions a second apart, gives each its
own seed image, walks forward, and prints the frame rate each one receives:

```sh
cd client
REACTOR_API_KEY=rk_... uv run open_sessions.py your-org/waypoint-sessions --sessions 2
```

```text
2 sessions connected and seeded; waiting for every first frame
measuring for 20 s
session 0:  45.9 fps, longest gap   84 ms
session 1:  43.8 fps, longest gap   85 ms
```

A third session needs a free session runtime. With one instance and both busy,
it is refused until a session ends. To serve more sessions at once, run more
instances: `reactor scale production --desired 2`.

## Read the logs

```sh
reactor logs production --follow
```

The model server logs each session runtime that connects to it, then its step
time every 10 seconds:

```text
INFO waypoint_server: session runtime 1 opened (generation 1)
INFO waypoint_server: session runtime 0 opened (generation 1)
INFO waypoint_server: 279 steps in 10 s: mean step 32.1 ms, busy 89%
INFO waypoint_server: 267 steps in 10 s: mean step 32.0 ms, busy 85%
```

These lines name no session, so read them in the environment's logs, not in
one session's (`--session`).

## Choose the number of sessions

`busy` is the share of time the GPU spent on steps. Deploy this folder, open
one session, and read `busy` in the logs. Divide 100% by it to get the number
of sessions that fit. One Waypoint session on a B200 is about 47% busy, so 2
fit. On a GPU where one session is above about 50% busy, a second session
slows both, so keep one session per instance there and deploy `../waypoint`.

Then check the frame rate each client gets with the script, at the count you
picked. Each session runtime is a process of its own, with its own CPU and
memory, and each parked world holds about 2.2 GiB of GPU memory.

## Size the shared memory

Each session runtime has two shared-memory blocks: one for its request and one
for its result. `model.resources.sessions.shared_memory` sizes them; the
defaults are 1 MiB for the input and 32 MiB for the output. A block has to hold
the largest pickled payload that crosses it:

| Block | Largest payload | Size | Set to |
| --- | --- | --- | --- |
| `input` | the step that carries the seed frame, 1280×720×3 | 2.6 MiB | `4Mi` |
| `output` | four 1280×720 frames | 10.5 MiB | `16Mi` |

The default input block is too small for Waypoint: the first step of every
world carries the seed frame. A payload that does not fit fails its step with
`PayloadTooLarge`, which names its size and the key to raise. The blocks count
toward the instance's memory, once per session, so size them close to the
payload.

## Cost per session

You pay for the instance, not the session. With one session per instance, each
session costs one B200. With two sessions per instance, each costs about half
of one, plus the CPU and memory of its session runtime.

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
| `waypoint_model.py` | model | `WaypointModel` with `load()`, `generate()`, and `reset()`, `WaypointInput` / `WaypointResult`, and `World` with `save_world()` and `load_world()`. No runtime import |
| `waypoint_assets.py` | model | `config.yml` and the weights folder's layout |
| `waypoint_server.py` | model server | `WaypointServer`: one engine, a world for each session |
| `prepare_weights.py` | — | Builds the weights folder |
| `client/open_sessions.py` | — | Opens several sessions and reports each one's frame rate |
| `tests/test_waypoint.py` | — | Tests the halves, the model server, and the weights folder without a GPU |

```sh
PYTHONPATH=. python -m pytest tests/ -q
```

## Learn more

- [Deploy Waypoint](https://docs.reactor.inc/deploy/development/video/waypoint):
  the model, its commands, and the Sandbox.
- [Serve several sessions](https://docs.reactor.inc/deploy/development/reactor-app/concurrent-sessions):
  the model server, failures, and state kept for each session.

The model is Overworld's Waypoint-1.5-1B, under the
[Apache 2.0 license](https://huggingface.co/Overworld/Waypoint-1.5-1B), run
through Overworld's [`world_engine`](https://github.com/Overworldai/world_engine).
