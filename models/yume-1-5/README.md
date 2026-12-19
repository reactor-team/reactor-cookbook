# YUME-1.5 through Reactor Runtime

Generate an interactive video world from text, an image, or a short video with
[YUME-1.5](https://github.com/stdstu12/YUME). Hold movement and camera-view
keys and update the scene description between generated chunks.

## Run

Requires the Reactor CLI, Docker, NVIDIA Container Toolkit and one available
B200 GPU. This workspace builds from `reactor.yaml` and serves on Runtime 3.10.

```sh
cd models/yume-1-5
reactor build
reactor run --gpus device=0
```

`runtime.weights_path` is the pinned weight set
`hf://stdstu123/Yume-5B-720P@b117c778405246a0b932d7ec5873b01a4840da3a`, so
the checkpoint is ready before the container starts and nothing downloads at
runtime (`HF_HUB_OFFLINE=1`). The image build clones the pinned YUME source.
The weight set is the full 35 GB repository, which holds about 0.15 GB more
than the model reads. Use `--weights` to run with another copy and `--port` to
change the HTTP port. Caches and compiled kernels go to `~/.cache/yume`.

To deploy on [Reactor Serve](../README.md#deploy-on-reactor-serve), use the
same pinned weight set from this folder:

```sh
reactor deploy production --gpu NVIDIA_B200x1 --require-regions "$REGION" \
  --weights hf://stdstu123/Yume-5B-720P@b117c778405246a0b932d7ec5873b01a4840da3a
```

## Select a scene

Generation waits for an explicit scene command; no default image is selected.

- `set_image(image, prompt, seed)`: upload an image, up to 25 MiB and
  100 million pixels. It is resized to 1280×704. A blank prompt uses the
  neutral image-continuation description.
- `set_video_scene(video, prompt, seed)`: upload a video up to 500 MiB with
  at least 33 frames and provide a nonempty prompt. The first 33 frames
  initialize the scene.
- `set_text_scene(prompt, seed)`: begin from a nonempty description.

The default session seed is 42. A scene command's seed of -1 retains the
current seed. Selecting a scene replaces the current world and clears controls.

## Interact

- `set_key_state(key, pressed)` holds or releases WASD movement or
  `arrow_left`, `arrow_right`, `arrow_up`, `arrow_down` view controls.
  Compatible directions combine; opposing directions are rejected.
- `release_controls()` releases all keys.
- `set_prompt(prompt)` changes the nonempty description for the next chunk.
- `reset(seed)` restarts the selected scene with controls released.

These commands require a selected scene. A viewer disconnect releases
controls while preserving the shared scene.

Movement and view controls use YUME's first-person text conditioning. This
model has no camera-pose input or geometric third-person orbit control.

## Output and completion

Each successful step delivers 29 new RGB frames on `main_video`. Playback
follows measured generation time. There is no generated audio.

The serving configuration ends each rollout after 10 chunks. This is an
explicit deployment limit, not an upstream maximum. The native visual history
is preserved for every chunk within the rollout. Operators can change
`inference.max_chunks` after validating capacity; longer rollouts require
more memory and computation.

Commands return `scene_queued`, `prompt_changed`, `action_changed` or
`rollout_reset_queued`. Shared `state_update` messages include the selected
scene, controls, completed count and `limit_reached`. Each generated chunk
emits `chunk_completed`; the final one is followed by
`rollout_limit_reached`. Reset or select a new scene to continue.

## Reference numerics

Generation follows the pinned `fastvideo/sample/sample_5b.py` path: the
control caption is followed directly by the scene text, the DiT runs under
single-rank FSDP with float32 compute parameters and TF32 matmuls as in its
`main()`, and frames are rounded to uint8 as its `save_video` does. With the
same image, prompt, controls and seed, the frames match that script exactly.
The script itself never seeds; here the seed drives the first chunk's
`generate(seed=...)` noise and one CUDA generator for later chunks.

## Assets and recording

The build pins the public upstream source, and `yume.yaml` pins the
checkpoint revision. Consult the upstream repository and model card for their
usage terms. The manifest enables recording of `main_video`.

For remote browsers, arrange reachable WebRTC media transport in addition to
HTTP signalling; forwarding only the HTTP port over SSH does not forward UDP.


## Tests

From the repository root, run the CPU contract tests without model weights:

```sh
cd models/yume-1-5
PYTHONPATH=. python -m pytest tests/ -q
```
