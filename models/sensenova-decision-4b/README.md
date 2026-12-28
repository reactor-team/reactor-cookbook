# SenseNova Decision 4B on Reactor Serve

**Send a live camera and get back decisions your code can act on**: which of your answers
fits, or when something happened, each with a score. The model runs in your own private
deployment.

[SenseNova Decision 4B](https://huggingface.co/sensenova/SenseNova-Decision-4B) is a
4B-parameter vision-language model built on Qwen3.5-4B. It scores a fixed set of answers
in one pass instead of writing text. Reach for it when you already know the possible
answers: is the box damaged, what's missing from the kit, which way did it move.

| You want to | Use | It looks at |
| --- | --- | --- |
| Tick items off a list as they come into view | [`set_checklist`](#change-the-checklist-while-streaming) | One frame |
| Inspect a carton, read a signal light, play a game | [`set_task`](#serve-other-visual-tasks) | One frame |
| Ask your own question about the last few seconds | [`set_video_question`](#ask-about-the-last-few-seconds-of-video) | Up to 16 frames |
| Find when something happened | [`set_video_event`](#ask-about-the-last-few-seconds-of-video) | Up to 16 frames |

On Reactor Serve, we've measured the default packing check on a B200 and an RTX PRO 6000,
and carton inspection on a B200. The two video commands have also answered live on a B200,
in short test sessions with drawn pictures. We haven't measured their accuracy or speed there.
[What we've tested](#what-weve-tested) has the details.

To see it working first, open the [demo](../../examples/sensenova-live). It replays the
model's recorded answers and needs no GPU or key. It can also connect your camera to the
deployment you make here.

## Deploy the model

#### GPU time costs money while it is on. The last step turns it off.

Reactor Serve is in early access.
[Request access](https://www.reactor.inc/product/serve#access) or email
[team@reactor.inc](mailto:team@reactor.inc).

You'll need the [Reactor CLI](https://docs.reactor.inc/deploy/platform/installation),
an account with Reactor Serve and remote builds enabled, and a B200 or RTX PRO
6000 in your [GPU allocation](https://docs.reactor.inc/deploy/platform/gpu-capacity).
The build runs on Reactor. You can do the whole deployment from a laptop.

**1. Check your account.** From this model folder, run `reactor whoami`. If you
haven't signed in, run `reactor auth login`. Then check that you're ready: `serve_enabled`
should be 1, and the GPU you want should have at least one remaining.

```sh
reactor quota list
reactor gpu list
```

**2. Name your deployment.** Replace `your-org` below with your account's slug, and set
`model.name` in `reactor.yaml` to that full `owner/name` value. Use a project dedicated
to this example.

```sh
export REACTOR_MODEL=your-org/sensenova-decision-4b
reactor validate
```

**3. Run it locally, if you can.** This is optional. It needs a Linux machine with Docker
and an NVIDIA GPU, and uses the pinned weights from `reactor.yaml`.

```sh
reactor run --gpus all
```

**4. Deploy it with no GPU running.** For an RTX PRO 6000, use `--gpu NVIDIA_RTX6000_PRO`
instead.

```sh
reactor deploy production --gpu NVIDIA_B200 --desired 0 \
  --weights hf://sensenova/SenseNova-Decision-4B@66d5fc1631f7adc3f51c59b71c2ad3a494bfcf77
```

The first deploy creates the project, builds the image remotely, and attaches
the pinned weights. The CLI can download the Hugging Face snapshot locally to calculate
its checksums on first use. The checkpoint is about 9 GB.

If the deploy is refused with 402, 403, 409 or 429, your account is missing access, a quota
or credit. [See what each one means](https://www.reactor.inc/agents/serve/access).

**5. Start one GPU.** Go on when the status shows a ready instance.

```sh
reactor scale production -p "$REACTOR_MODEL" --desired 1
reactor status production -p "$REACTOR_MODEL"
```

For startup problems, run `reactor logs production -p "$REACTOR_MODEL" --since 10m`.

**6. Connect a camera.** The app is in another folder, and you need to install and build it
once. [Its README](../../examples/sensenova-live/README.md#try-it-without-a-gpu) lists the
tools you need. From this model folder:

```sh
cd ../../examples/sensenova-live
pnpm install --frozen-lockfile
pnpm build
```

Then go to [Use your camera](../../examples/sensenova-live/README.md#use-your-camera). You've
done its steps 1 and 2 here, so add your key in step 3 and open the page in step 4.

**7. Turn the GPU off.** The last command waits until it has stopped. If you already did this
in the app's guide, you're finished.

```sh
reactor scale production -p "$REACTOR_MODEL" --desired 0
reactor status production -p "$REACTOR_MODEL" --wait-for stopped
```

## What the model sends

Publish RGB video to the `camera` input track. The model checks the newest
available frame up to four times a second. By default it sends a `packing_check` message.
If inference takes longer, the next check takes the latest frame available.
Individual frames produce independent decisions, so the browser can use the
most recent result as the checklist.

| Field | Meaning |
| --- | --- |
| `choice` | `both`, `mug`, `notebook`, `neither`, or `unclear` |
| `probability` | The model's probability for the selected choice |
| `inference_ms` | Time Reactor measured for the model step, including image preparation |
| `capture_time_us` | The sampled frame timestamp supplied by the client or transport, when available |

The model sends no video track. The example browser displays its own camera
preview alongside results.

### Change the checklist while streaming

Send `set_checklist` with an `items` string containing one to three object
names, one per line. Each name can be up to 32 characters long. For example,
send `{"items":"Mug\nNotebook\nPen"}`. Use distinct object names written with
letters, numbers, spaces, hyphens or apostrophes.

In packing, the command returns `checklist_set` with the accepted `items` array
and its `revision`. It also broadcasts `state_update` with the current task
and checklist. Subsequent frames emit `checklist_result` with `items`, `visible`,
`unclear`, `revision`, `inference_ms`, and `capture_time_us`. An empty `visible`
array with `unclear: false` means the model could check the frame and saw none
of the requested items. Match the result revision to the accepted revision
before displaying it. A new session starts with the mug-and-notebook check.

## Serve other visual tasks

Send `set_task` with a task name, for example `{"task":"circuit"}`. The
command returns `task_set` and broadcasts `state_update`. For each task below,
the model emits `visual_decision` with `task`, `choice`, `probability`,
`inference_ms`, `capture_time_us` and `frame_turn`. Send `{"task":"packing"}`
to return to the default task.

### Play a game or inspect a carton

| Task | What to show | Model choices |
| --- | --- | --- |
| `circuit` | A bright red car in the foreground, white road edges and yellow chevrons showing bends. The model tries to stay centered, ignoring ghost cars. | `left`, `right`, `straight`, `brake`, `boost` |
| `arena` | A glowing orange drone and a fixed white crosshair. The model aims horizontally, fires when aligned and waits if the drone is absent. | `left`, `right`, `fire`, `wait` |
| `inspection` | A photo of a cardboard box on a dark conveyor. The model passes a sealed, intact box, rejects a crushed, torn or open box and asks for review if the view is unclear. | `pass`, `reject`, `review` |
| `platformer` | A cyan robot, a bright beacon, and `MOVE` and `JUMP` arrows pointing to the next two landing spots. | `move`, `jump`, `wait` |

These four tasks require a turn tag so the client can match a decision to the
scene the model saw. For a 448 × 336 frame, reserve the bottom 16 rows.
Starting at the left edge, draw a 16 × 16 magenta square followed by eight
16 × 16 squares encoding a number from 0 to 255, least significant bit first.
Use white for 1 and black for 0. Scale the strip with the frame if you resize it.

The model skips frames with missing or unreadable tags. It returns the number
as `frame_turn`. Apply a decision only if the task and tag still match the
current scene.

### Read a tower signal

Select `signal` and show the tower light. The model reports `go`, `caution`,
`stop` or `unclear`. The turn tag is optional for this task and both soccer tasks.

### Detect passes, shots and saves

Call `set_task` with `{"task":"soccer_events"}`. Send a 512 × 608 RGB image on
the `camera` track. Put the latest 512 × 288 video frame on top and an equally
sized frame from about half a second earlier directly below it. The final 32
rows can carry the optional turn tag. The model compares the two views and
reports whether it sees one of these events.

| Choice | Visible evidence |
| --- | --- |
| `pass` | A player kicks the ball toward a teammate. |
| `shot` | A player sends the ball toward goal in an attempt to score. |
| `save` | The goalkeeper stops or deflects an incoming shot. The attacking kick itself is outside the observed action. |
| `shot_save` | The attacking kick and the goalkeeper stopping or deflecting it are both visible. |
| `none` | The action is clear and none of those events occurs. |
| `unclear` | The ball or action cannot be followed between the two views. |

### Classify the phase of play

Call `set_task` with `{"task":"soccer"}`. Send a 448 × 336 RGB image on the
`camera` track for each sample. Put the larger, latest video frame above a
smaller, earlier frame so the model can compare them. If the client encodes a
turn tag at the bottom, the model echoes it as `frame_turn`. It also echoes the
sample's `capture_time_us` when the transport supplies it.

The model reports `open_play` for visible active play away from the goal area,
`goal_area` for clearly moving or contested play near a visible goal or penalty
area, `stopped` for visible evidence that play is out or players are waiting for
or setting up a restart, and `unclear` when the two views give too little
evidence. These choices describe the sampled view. The model does not call
goals or offside.

## Ask about the last few seconds of video

The tasks above look at one frame at a time. Two commands use the model's native
video input instead, on a rolling window of the `camera` track.

| Command | Fields | Emits |
| --- | --- | --- |
| `set_video_question` | `question`, `options`, `window_seconds` | `video_decision` |
| `set_video_event` | `event`, `window_seconds` | `video_event_result` |

`options` holds two to eight answers, one per line. Each is a label of up to 32
characters, or `label: description`. For example:

```json
{
  "question": "Which way did the mug move?",
  "options": "left\nright\nstill\nunclear: The mug can't be seen",
  "window_seconds": 8
}
```

The model always picks one of your answers, so include one for when it can't
tell. A question and its answers, or an event, can use up to 480 bytes in total.
An answer without a description counts its label twice.

Both commands return the accepted values with a `revision` and broadcast
`state_update` with `task: "video"`. For the question above, every client gets
this:

```json
{
  "task": "video",
  "question": "Which way did the mug move?",
  "options": ["left", "right", "still", "unclear"],
  "option_descriptions": {
    "left": "left",
    "right": "right",
    "still": "still",
    "unclear": "The mug can't be seen"
  },
  "window_seconds": 8,
  "revision": 1,
  "source_id": null,
  "blocked_by": null
}
```

`state_update` is sent again with a `source_id` when the first camera frame is
read. See [Which connection a result came from](#which-connection-a-result-came-from).

Results name the answers by label, so another client can look up each meaning in
`option_descriptions`. Every result carries that `revision`. Drop
results that don't match the one you're showing. A new query, a new
`window_seconds`, `set_task` or a new session empties the window and drops any
answer still being computed. Sending the active query again changes nothing.
`set_task` returns to the single-frame tasks.

If a command is refused, the active query and its `revision` don't change. If a
call times out, the model may still have taken it, so follow the `revision` in
`state_update` and not the call.

### How the window works

- **Length.** `window_seconds` is 4 to 30, and 8 by default.
- **Frames.** The window holds up to 16 frames, one every sixteenth of its
  length. That's every 0.5 seconds for 8 seconds, and every 1.9 seconds for 30.
  An action shorter than the gap can fall between two frames, so use a shorter
  window for quick actions.
- **Size.** Frames are resized to fit 131,072 pixels, the model's own limit for
  video. A 4:3 camera becomes 416 × 288, so small objects lose detail.
- **First answer.** It comes after four frames, 1.5 seconds into an 8-second window.
- **Duration.** `duration_seconds` runs from the first frame to the last. A full
  8-second window reads 7.5, because its 16 frames are 0.5 seconds apart. It is
  shorter while the window fills.
- **Rate.** The model answers again when the window gains a frame, at most four
  times a second. If a step takes longer, the next one uses the newest window.
  Windows never queue. The track keeps its newest 128 frames during a step, so a
  very slow step can leave a gap.
- **Gaps.** `max_gap_seconds` is the longest time between two frames in the window.
  Nothing was seen in that time.
- **One connection.** A window only holds frames from one connection id. When frames
  arrive from another id, the window starts again. The question and its `revision` stay
  the same. One id can still send more than one camera, so
  [start a new session to switch cameras](#start-a-new-session-to-switch-cameras).
- **Unknown sender.** The runtime can pass on a frame without saying which connection
  sent it. Two such connections would look like one, so these frames never enter a window
  and they empty the one in progress. No results come, and `state_update` is sent with
  `blocked_by: "unknown_sender"`. It's sent again with `blocked_by` null when frames
  arrive from a known connection. Camera tracks from LiveKit name their sender in
  Runtime 3.14.1. The single-frame tasks don't have this limit.
- **Restarts.** Late and repeated frames are skipped. If the clock jumps back by more
  than a second, or the picture's shape changes, the window starts again.

### Which connection a result came from

Several clients can join one session, but only one connection holds the `camera`
track at a time. Each result names the connection that sent its frames.

| Message | Field | Meaning |
| --- | --- | --- |
| `connection_info` | `connection_id` | Your own id. Only you get this message, when you connect. |
| `video_question_set`, `video_event_set` | `connection_id` | Your own id again, in the reply to your command. |
| `state_update` | `source_id` | The connection the window's frames come from. Sent before the first result from that connection. |
| `video_decision`, `video_event_result` | `source_id` | The connection that sent every frame in this result's window. |

To leave out results from other connections, compare each result's `source_id` with
your `connection_id`. The id names a connection, not a camera or a published track.

**A result can arrive just after another connection takes over.** The model checks
for a new connection right before it sends a result, and drops the result if it finds
one. Frames keep arriving while it sends, so the new connection's first frame can land
after that check. At most one result from the last connection is then sent. It carries
the last connection's `source_id`, and the next `state_update` names the new one.

Until that `state_update`, a client that only watches can't tell that the result is
out of date. The runtime doesn't give a model or its clients a way to check who
holds the camera track at the moment a message is sent. The model also learns of a
new connection only from its first frame, not when it takes the track.

### Start a new session to switch cameras

A connection can change its camera and keep its id. In Runtime 3.14.1 this happens
when a client:

- unpublishes `camera` and publishes a different one
- reconnects under the same id, then publishes again

The runtime sends the model no event for a republish, or for a reconnect that replaces
the connection in place. The frames carry nothing that marks the change either. One
window can then mix frames from before and after the switch, and a result can describe
both. `source_id` and `revision` stay the same, so clients can't detect it from them.
The window does start again if the picture's shape changes or the clock jumps back,
but don't rely on that.

To switch or replace the camera, end the session, start a new one and ask again. A new
session starts with an empty window. Asking a new question in the same session also
empties the window, but frames from the old camera can still arrive after it.

### Where frame times come from

Each result has a `clock`.

- **`capture`.** The frames carried `capture_time_us`, so times are the sender's.
  `window_start_us` and `window_end_us` give the window on that clock.
- **`approximate`.** The frames carried no capture time. Runtime 3.14.1 passes on
  camera tracks from LiveKit this way, so expect it from a browser. Each frame gets
  the time the model read it from the track, and both window fields are null.

An approximate time is always later than the real capture. The difference includes
network delay, and it changes from frame to frame. Frames that queue up during a
step have no known spacing, so only the newest one is used, at the time it was
read. If the camera froze during the step, that frame can be older than its time by
as much as the step took. Slow steps therefore leave gaps: with a step of
2 seconds, the window gets no frames for those 2 seconds. A step longer than the
window empties it. Use event times on this clock as a rough guide, and send
`capture_time_us` when you need exact ones.

### Read an event result

| Field | Meaning |
| --- | --- |
| `present_probability` | The model's estimate, from 0 to 1, that the event happens in the window. It isn't calibrated. |
| `start_seconds`, `end_seconds` | The predicted interval, in seconds after the window's first frame. It never runs past the last frame. |
| `predicted_iou` | The model's estimate of how well the interval overlaps the true one, from 0 to 1. It isn't the probability that the event happened. |
| `duration_seconds` | Seconds from the window's first frame to its last. |

The model returns an interval even when the event isn't there. That's why it is
also asked whether the event happens, which makes an event cost two model passes
and a question one.

No value of `present_probability` confirms that the event happened. If your app
needs a yes or no, choose a cutoff by testing on your own footage.

The interval describes only this window. The same event moves toward 0 as the
window rolls, and an event that started earlier or is still going is cut at the
edge. When `window_start_us` is set, `window_start_us + start_seconds * 1000000`
gives the start on the sender's clock.

### What we've tested

The tests cover the window, the commands and the requests sent to the model, with
a stand-in for the weights. With the model's tokenizer, 16 frames and a short
question used 1,223 to 1,311 of the 2,048 tokens available, depending on the
picture's shape. The longest text we tried used 1,817.

We also ran the pinned weights offline on a Mac, using its GPU through MPS. The input
was one 16-frame window covering 7.50 seconds of `examples/assets/conveyor.mp4`, a
synthetic clip from the SenseNova repository. Each check ran once:

| Check | Result | Model step |
| --- | --- | --- |
| Which way do the parcels move? | `left_to_right`, 0.994 | 2,371 ms |
| The same question, frames reversed | `right_to_left`, 0.995 | 1,587 ms |
| An event that isn't in the clip: a person picks a parcel up off the belt | `present_probability` 0.000 (rounded), interval 0.02 to 7.08 s, `predicted_iou` 0.55 | 3,101 ms |

The last row shows why you should read `present_probability` first. The model still
returned an interval covering most of the window, with a `predicted_iou` of 0.55, for
an event that never happens.

These are single checks on one recorded clip. They don't measure accuracy, and they
don't show that the probabilities are calibrated. The times are for the model step on
that Mac, not the delay you'd see on Reactor.

On December 28, 2026, both video commands also answered live on one B200 on Reactor Serve,
in [a test session with a synthetic camera](../../examples/sensenova-live/docs/live-camera.md#what-the-test-session-did).
That shows they work there. We haven't measured video accuracy, or video speed on a live
Reactor stream. Test your
own question on your own footage before relying on it.

`check_video.py` runs the real weights on the same clip, forward and reversed. It
needs the dependencies in `requirements.txt`. It plays a file with exact timestamps,
so it doesn't show a live stream's delay or how well answers hold up on an
approximate clock.

```sh
python check_video.py --weights <weights folder> --source <SenseNova-Decision checkout>
```

Add `--device mps` on a Mac.

## Weights and checks

The image fetches [SenseNova's inference code at 6320962](https://github.com/OpenSenseNova/SenseNova-Decision/tree/6320962c3725325120cf174a84d2b77f2eb7ddbe).
The mounted [checkpoint at 66d5fc1](https://huggingface.co/sensenova/SenseNova-Decision-4B/tree/66d5fc1631f7adc3f51c59b71c2ad3a494bfcf77)
supplies the BF16 weights and the processor files. Inference runs with
Hugging Face offline.

The checks need no GPU, weights or account. With [uv](https://docs.astral.sh/uv/), run
them from this folder:

```sh
uv venv --python 3.12
uv pip install reactor-runtime==3.14.1 numpy==2.5.5 pillow==13.0.0 pytest pyyaml
uv run --no-project python -m reactor_runtime.schema --path . --out /tmp/decision-schema.json
PYTHONPATH=. uv run --no-project python -m pytest tests -q
```

The [packing benchmark](../../examples/sensenova-live/benchmark/README.md) has the model
and transport timings for one-frame checks on both GPUs.

## License

This package is under the cookbook's [Apache 2.0 license](../../LICENSE). SenseNova's
inference code and weights are also Apache 2.0. The image downloads the code when it's
built, and the weights come from Hugging Face. Neither is copied into this repository.
