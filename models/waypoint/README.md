# Waypoint

[Waypoint 1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B) is Overworld's
world model. A client uploads a seed image, and the model generates a world
from it, four frames per step at 1280×720, steered live by keyboard and mouse
controls. This folder serves one session per instance.

To serve two sessions from one GPU, see
[`../waypoint-sessions`](../waypoint-sessions): the same model converted to a
model server that keeps a world for each session.

## Prerequisites

- The `reactor` CLI, signed in with `reactor auth login`.
- A GPU: an NVIDIA B200, which the measurements in `../waypoint-sessions` use,
  or another GPU your account can deploy.
- An API key of the same account, for a client.
- `uv`, to run `prepare_weights.py`.
- For the optional local run: Docker with the NVIDIA container toolkit, and a
  GPU on your machine.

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

The folder is about 3.7 GB. Running the script again fetches only a file that
is missing or changed.

## Run it locally (optional)

```sh
reactor build
reactor run --gpus all
```

`reactor run` mounts `./weights`, the folder `runtime.weights_path` names.
Connect from the [Reactor Sandbox](https://reactor-sandbox.vercel.app/) with
**Local (Direct)**, and upload an image with `set_image`.

## Deploy

In `reactor.yaml`, set `model.name` to `<your-org>/waypoint`, with your
account's slug (`reactor whoami` prints it). Create the project, then deploy:

```sh
reactor project create your-org/waypoint
reactor deploy production --gpu NVIDIA_B200 --desired 1 --weights ./weights
```

Then open the [Reactor Sandbox](https://reactor-sandbox.vercel.app/), choose
**Production**, paste your API key, choose `your-org/waypoint`, and start a
session. Stop the instance with `reactor scale production --desired 0`.

## Commands and messages

Every public field on `WaypointState` is a `set_<field>` command:
`set_paused`, `set_action`, `set_buttons`, `set_mouse_x`, `set_mouse_y`, and
`set_scroll_wheel`. Every control is held until the client changes it.

- `set_image` takes the seed image (PNG or JPEG, fitted to 1280×720). The next
  step starts a new world from it. It fails with `unsupported_media` or
  `undecodable_image`.
- `reset` starts the world again from the current seed image.

The model sends `waypoint_status`: whether a seed is set, whether it is
paused, and the last step's index. It sends it when a client connects, as the
reply to `set_image` and `reset` (which also broadcast it to every client),
and every 50 steps. Each frame on `main_video` carries `{"step": n}` as
metadata.

## Files

| File | Half | What it does |
| --- | --- | --- |
| `waypoint.py` | application | The `ReactorApp`: the step hooks, `set_image`, `reset`, and the status message |
| `waypoint_types.py` | application | `WaypointState` (the commands), `WaypointOutput` (`main_video`), `WaypointStatus` |
| `waypoint_model.py` | model | `WaypointModel` with `load()`, `generate()`, and `reset()`, and `WaypointInput` / `WaypointResult`. No runtime import |
| `waypoint_assets.py` | model | `config.yml` and the weights folder's layout |
| `prepare_weights.py` | — | Builds the weights folder |
| `tests/test_waypoint.py` | — | Tests both halves and the weights folder without a GPU |

```sh
PYTHONPATH=. python -m pytest tests/ -q
```

The model is Overworld's Waypoint-1.5-1B, under the
[Apache 2.0 license](https://huggingface.co/Overworld/Waypoint-1.5-1B), run
through Overworld's [`world_engine`](https://github.com/Overworldai/world_engine).
