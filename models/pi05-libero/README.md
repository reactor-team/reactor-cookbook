# Pi0.5 LIBERO

Serve Physical Intelligence's [Pi0.5 LIBERO policy][openpi] on Reactor. One
stepped session call sends two camera images, the robot state, and a language
instruction. It returns a chunk of 10 actions for LIBERO's simulated Franka
Panda. The example client requests one chunk from synthetic observations and
prints its shape and first row.

## Prepare the checkpoint

Use Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and the current
[Reactor CLI](https://docs.reactor.inc/deploy/platform/installation).
Allow at least 15 GB of disk for the checkpoint and its tokenizer. Start in
your checkout of the [Reactor Cookbook][cookbook]:

```sh
cd models/pi05-libero
python3 prepare_weights.py
```

The preparation script downloads the public OpenPI LIBERO checkpoint and
tokenizer into `./weights` using pinned Google Cloud Storage object versions.
The image installs the OpenPI source at commit
[`215abfb217dbac7d5f1273282331b9b1866c0479`][openpi]. At startup, the model
reads the mounted weight set, including the normalization statistics and
tokenizer.

## Serve and request an action chunk

### Run on a local GPU

Use a Linux machine with a CUDA-capable GPU, Docker, and NVIDIA Container Toolkit.
The example was smoke-tested on one NVIDIA B200.

```sh
reactor build
reactor run --gpus device=0
```

The runtime serves on port 8080 and uses `./weights` from `reactor.yaml`.
Leave it running and open another terminal in this folder:

```sh
uv run client/smoke.py
```

Use `--url http://localhost:<port>` if you ran the server on another local port.

### Deploy to Reactor

Use a Reactor account with Serve, remote builds, and B200 capacity. In
`reactor.yaml`, set `model.name` to `your-org/pi05-libero` using your account's
slug. Choose a region with B200 capacity for your account. The deploy command
uploads the prepared weight set, builds the image, and waits for rollout.

```sh
reactor auth login
reactor project create your-org/pi05-libero --exists-ok
reactor deploy production --gpu NVIDIA_B200x1 --desired 1 \
  --require-regions us-east --weights ./weights
```

Set `REACTOR_API_KEY` in the shell, then substitute your account's slug:

```sh
uv run client/smoke.py --model your-org/pi05-libero
```

Both smoke runs should print `action_prediction: (10, 7)` and the first row
of floating-point actions. The worker runs one synthetic observation at startup
so JAX finishes compiling before the instance accepts sessions. This warmup
preserves the random key for the first client request.

The policy encodes both supplied camera views in one batched call to its vision
encoder. OpenPI also reserves tokens for
a third camera that LIBERO leaves masked. The worker skips image encoding for
that camera and keeps its token positions and attention mask.

## Observation and action contract

Open a Python SDK session with `generation="stepped"` and publish the
`agentview` and `wrist` tracks once. Each call to `Reactor.step()` supplies
both frames in `media` and both fields in `state`:

| Field | Value |
| --- | --- |
| `agentview` | One H×W×3 RGB `uint8` frame from the third-person camera |
| `wrist` | One H×W×3 RGB `uint8` frame from the wrist camera |
| `prompt` | A non-empty language instruction, up to 500 characters |
| `proprioception` | Eight finite values, ordered as end-effector XYZ, axis-angle orientation, and two gripper joint positions |

For raw LIBERO simulator observations, rotate both images 180° as in
[OpenPI's LIBERO evaluation client][libero-eval]. The policy's transforms
resize and pad the oriented images and normalize the state using the
checkpoint's statistics.

Read `action_prediction` through `on_message`. Its `action` field holds
10 rows of seven values, ordered as six end-effector delta controls and a
gripper command for the LIBERO controller. In a simulator rollout, execute
the first five rows as in OpenPI's reference evaluation, collect a fresh
observation, and request the next chunk. Each call carries its own
observation. Use the synthetic smoke output to verify the connection and
response shape.

[cookbook]: https://github.com/reactor-team/reactor-cookbook
[openpi]: https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479
[libero-eval]: https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py
