# SenseNova Decision 4B on Reactor Serve: packing benchmark

December 23, 2026

SenseNova Decision 4B can check a camera feed for a mug and a notebook as items
move into and out of view. On Reactor Serve, a B200 caught up within 500 ms on
**189 of 192 scene changes (98.4%)**. An RTX PRO 6000 caught up within 500 ms on
**41 of 192 (21.4%)**. Both caught every change before the 2.5-second scene
ended.

For an app that reacts to a camera, this means the B200 deployment usually had the
right checklist with about two seconds of the scene left. The RTX PRO 6000
deployment got there too, but often later. Its median model step was about the
same, and its slowest steps took much longer.

The two GPUs were tested under different conditions, so this isn't a head-to-head
GPU comparison. The test covers single-frame checks of drawn scenes. It doesn't
cover video questions or accuracy on real footage.

![Cumulative share of all scene changes answered correctly by elapsed time](./results/scene-catch-up.svg)

## How often the checklist was ready in time

| Measurement | B200 | RTX PRO 6000 |
| --- | ---: | ---: |
| Correct within 500 ms | 189/192 (98.4%) | 41/192 (21.4%) |
| Correct within 1 second | 192/192 (100%) | 138/192 (71.9%) |
| Correct by the 2.5-second deadline | 192/192 (100%) | 192/192 (100%) |
| Usable decisions per second | 3.53 | 2.27 |

**What this means.** The clock starts when the first frame of a new scene is sent
and stops when the first correct checklist arrives. Each scene lasts 2.5 seconds, so:

- **Within 500 ms** leaves about two seconds, or 80% of the scene, to act on the
  answer. The B200 missed this on 3 changes and the RTX PRO 6000 on 151. We chose
  500 ms as a reference point. Your app may need more or less.
- **Within 1 second** leaves about a second and a half. The RTX PRO 6000 missed this
  on 54 changes, so more than a quarter of its answers took over a second.
- **By the deadline** means the answer arrived before the scene ended. Both did this
  every time, so the difference is how soon the answer came. If scenes changed
  faster than every 2.5 seconds, late answers could miss a scene completely. We
  didn't test that.

Usable decisions per second is how often the app gets a correct answer about the
scene still in view. At 3.53 that's about one every 0.28 seconds, and at 2.27 about
one every 0.44 seconds, on average.

The B200 rate is exactly 1,692 / 480 = 3.525. The generated table rounds that
midpoint to 3.52 and this one rounds it to 3.53.

A usable decision matches its source frame, is correct, and arrives before the
source scene ends. We sent all 7,200 planned measured frames on each GPU. The
model checks the newest frame up to four times a second, so most camera frames
are never answered.

| Counts after warm-up | B200 | RTX PRO 6000 |
| --- | ---: | ---: |
| Matched decisions | 1,896 | 1,374 |
| Correct decisions on time | 1,692 | 1,089 |
| Late decisions | 202 | 282 |
| Incorrect decisions, all on time | 2 | 3 |
| Camera frames with no matched decision | 5,304 | 5,826 |
| Unmatched decision messages / duplicates | 0 / 0 | 0 / 0 |

**What this means.** A late decision describes a scene that has already changed.
About 11% of B200 decisions and 21% of RTX PRO 6000 decisions were late, so an app
should check which frame an answer is about before acting on it. Frames with no
decision are expected at 15 frames a second. They aren't errors.

Only 5 of the 3,270 decisions were wrong, so wrong answers had little effect on these
timings. That isn't an accuracy score, because the test repeats four simple drawn
scenes.

## Typical latency and the slow tail

| Timing | GPU | N | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| Server model step | B200 | 1,896 | 170.1 ms | 174.1 ms | 175.5 ms |
| Server model step | RTX PRO 6000 | 1,374 | 166.9 ms | 758.3 ms | 811.0 ms |
| Frame sent to decision received | B200 | 1,896 | 285.2 ms | 310.7 ms | 313.7 ms |
| Frame sent to decision received | RTX PRO 6000 | 1,374 | 416.6 ms | 1,022.6 ms | 1,103.9 ms |
| Scene change to first correct decision | B200 | 192 | 387.3 ms | 484.8 ms | 520.9 ms* |
| Scene change to first correct decision | RTX PRO 6000 | 192 | 596.0 ms | 1,522.4 ms | 1,702.5 ms* |

*Scene p99 is exploratory, because there are only 192 changes per GPU. The other
p99s met the protocol's sample rule.*

**What each timing covers.** The server model step is measured inside Reactor. It
includes preparing the image and running the model. Frame sent to decision received
is measured on the client, and adds sending the frame, any waiting and returning the
answer. Scene change to first correct decision is usually longer again, because the
model also has to pick up a frame from the new scene. It checks at most four times
a second.

**What the percentiles mean.** Half of the results were at or below p50, the median,
so it describes a typical check. One in 20 was above p95, and one in 100 above p99.
Those describe the slower checks, which can come in groups. For a live feed, plan
for p95 as well as the median.

**What these numbers show:**

- The B200 model step was steady. Its p95 is 4 ms above its median.
- The RTX PRO 6000 median step was about the same, but its p95 is about 4.5 times
  higher. An app on that deployment would need to allow for some checks taking
  about three quarters of a second or more.
- A typical decision spent 114 ms outside the model step in the B200 test and 252 ms
  in the RTX PRO 6000 test. Client timings include the network, so that gap doesn't
  tell you which GPU is faster.

Two starts per GPU say little about the wider fleet. The
[generated tables](./results/tables.md) give intervals and per-start ranges.

### The slow steps came in groups

There were **158** and **148** steps over 400 ms on the two RTX PRO 6000 starts,
spread across all six sessions. None of the 1,896 measured B200 steps crossed
that line. The server timer records the spikes, so they happen before the result
travels to the client.

**What this means.** The checks are meant to run every 250 ms. A 400 ms step runs
past the next check, so the checklist updates less often until it finishes. On the
RTX PRO 6000 this happened on 306 of 1,374 steps (22.3%), and on both starts, so it
wasn't one bad session.

![Server model-step time across every session, with a dashed 400 ms reference line](./results/session-timeseries.svg)

More detail: [per-session table](./results/tables.md#per-session-results),
[scene catch-up over time](./results/scene-timeseries.svg),
[frame to decision over time](./results/frame-timeseries.svg) and
[server step distribution](./results/model-step-distribution.svg).

### Holding the scene still didn't remove them

The protocol called for one extra session on the second RTX PRO 6000 instance,
with the same mug-and-notebook picture throughout.

| Second RTX PRO 6000 start | Measured steps | Over 400 ms | Model p95 |
| --- | ---: | ---: | ---: |
| Three changing-scene sessions | 688 | 148 (21.5%) | 788 ms |
| One fixed-scene session | 228 | 54 (23.7%) | 724 ms |

Slow steps were about as common with a picture that never changed, so changing the
scene isn't needed to cause them. The test doesn't separate CPU
scheduling, image preparation, CUDA execution and contention on the host or
device. The control ran last, on one instance, so its rate is descriptive.
[Fixed-scene chart](./results/diagnostic.svg)

## How we ran it

A Python client sent 448 × 336 RGB video at 15 fps on the model's camera track
and timed each answer's arrival. Browser paint time isn't included.

Each session has 15 seconds of warm-up, then 32 scenes of 2.5 seconds. The four
states are an empty table, a mug, a notebook, and both, each in eight rotated,
mirrored or brightened variants. Six paired seeds put the same pixels in the same
order on both GPUs. We ran three sessions on each of four fresh instances and
alternated the GPUs. Every start used the same image and weights:

| | Digest |
| --- | --- |
| Image | `sha256:becf50c8f4ecf0b1f3f4273d6d9909e9ed2968c1c1b721f73d70045eba542601` |
| Weights | `sha256:9e2c6f4c8d47f7a0a8759dbc2bccf67748840f234bf0efb27b4e4b15455290fb` |

Scene catch-up runs from the first sent frame of a scene to the first correct
answer about that scene. A later wrong answer can still occur and is counted
separately. The 500 ms, 1 second and full-scene rates count misses.

Server step time is measured inside Reactor around the model call, including
image preparation. Frame-to-decision time adds transport and scheduling.

The [protocol](./PROTOCOL.md) was fixed before the first measured session, and each
capture records its hash. We later took out where each GPU ran, so this copy's own hash
differs from the recorded one.

## What the results do and don't show

They show how quickly this checklist followed scene changes on two Reactor Serve
deployments on one day, and how much its timing varied across six sessions on each.

They don't show:

- **Which GPU is faster.** The test conditions differed, and client timings include
  the network. Even the server step comes from only two starts per GPU.
- **Accuracy on real footage.** There were four drawn tabletop scenes, each in eight
  variants.
- **How far to trust a probability.** We didn't check whether the model's
  probabilities match how often it's right.
- **Video speed.** Each check used one frame. Questions about several seconds of
  video take a different path, and we haven't timed those on Reactor.
- **Speed under load.** Each instance ran one session at a time.

## Check the numbers

From the `sensenova-live` folder, with Python 3.12 or newer:

```sh
python3 benchmark/analyze.py benchmark/captures --no-charts --out /tmp/packing-results
diff /tmp/packing-results/scenes.csv benchmark/results/scenes.csv
```

It writes `tables.md`, `runs.csv`, `scenes.csv` and `metrics.json`, which should
match the files in `results`. To draw the charts too, run it with
[uv](https://docs.astral.sh/uv/) and without `--no-charts`:

```sh
uv run --script benchmark/analyze.py benchmark/captures --out /tmp/packing-results
```

To check the demo's own files against the captures, run
`node scripts/kit-data.mjs --check`.

## What's in this folder

| File | What it holds |
| --- | --- |
| [`captures/`](./captures) | Every frame sent and every answer received, with the choice, probability and step time. `fixed.json` is the fixed-scene session. |
| [`fixtures-rgb.zip`](./fixtures-rgb.zip) | The exact pixels of all 32 pictures, as row-major RGB bytes. |
| [`results/`](./results) | The tables, charts and CSVs from the analysis. |
| [`analyze.py`](./analyze.py) | The analysis. |
| [`PROTOCOL.md`](./PROTOCOL.md) | The plan, fixed before collection. |
| [`replay.html`](./replay.html) | The template for the full benchmark replay. |

### Where it came from

This is a copy of our original packing study, kept here so that this example builds by
itself.
The pictures and charts are exact copies. We took out where each GPU ran from the protocol,
captures, CSVs, `metrics.json` and `analyze.py`. In `analyze.py` and `tables.md` we shortened
one column label. No figures changed.
The replay template plays the same data, with a new layout and wording. This report
is shortened from the study's own, with explanations added.

The captures keep every scene, frame, skipped slot and decision, with their
values unchanged. We left out connection status and timing, session labels, and
the client's software versions. The deployment's start and stop logs aren't here
either. The [verification receipt](./results/verification.json) comes from a
separate check that used those logs, so you can't repeat that one from this
folder. SHA-256 of each capture before we trimmed it:

| Capture | Source SHA-256 |
| --- | --- |
| `start-01-b200/capture.json` | `b633900c6430178cb5ef4f0aabff644c10ec59b07e783f0f48d90dac9ea3ac3d` |
| `start-02-rtx/capture.json` | `4e01ae1ff6f84b3e41565677aae2325f4e2f655a20fcbcf3335dad03e6e5d7c8` |
| `start-03-b200/capture.json` | `c4aaf8183979f73348ac60e9b043cf29acb189f3a9fa2e3bf7ca18895dc7d1a4` |
| `start-04-rtx/capture.json` | `b10fe10df58cd76fdc9318f86aa4d614e15265d8305ff68f4d4f8f36a4e8e3c6` |
| `start-04-rtx/fixed.json` | `63a0891df6a06da7e1eeaccdc738fdfd352f248c8f7163326c51205b8589ee05` |

Everything here is part of the Reactor Cookbook, under the
[Apache 2.0 license](../LICENSE). See the [notice](../NOTICE).
