# Where the recordings come from

Chase, Checklist and Cartons replay answers the model really gave. This page says what we asked, on
what, and how to check it. It also covers four offline video questions that the page no longer shows.
[Back to the README](../README.md).

## Chase

`src/chase-run.json` is one 21-second run on Reactor Serve, from December 29, 2026, on a B200 with model
package 0.7.0. It holds where the ball and the crosshair were in 315 pictures, and all 81 answers. The page
opens on it.

All 81 are correct by [the page's own scoring](live-camera.md#how-chase-is-scored). The scoring favors the
model: for 25 of them, the ball was near a boundary where a second answer would have counted too. The model
took 193 ms per answer at the median and 199 ms at most, without the network.

| Where the ball was when its picture went up | Answers |
| --- | --- |
| On the crosshair | On target 31, Right 5, Left 3 |
| To the right | Right 16 |
| To the left | Left 26 |

It's one short run of one drawn scene, so it doesn't measure accuracy.

The file's own note says that the GPU and version were typed in and the script didn't check them. That's
true of the script. Just before this run, we checked that the deployment still ran on a B200, with the same image as when we
compared both for an earlier run. This one was recorded through the deployed site's line, in a turn of its own and not with the command below.

### Record your own

Start your deployment and set `REACTOR_MODEL` and `REACTOR_API_KEY`. Then give the GPU and
model package version. **The script can't check these two.** It saves what you type, and the page shows
it, so first compare them with the GPU and image of the revision that's running:

```sh
pnpm smoke --record B200 0.7.0
pnpm build
```

It goes through all four demos. In Chase, it moves the ball both ways for 21 seconds. If every demo
worked and Reactor confirmed that the session closed, it saves each picture's position and each answer in
`src/chase-run.json`, right or wrong, in place of the run that's there. Otherwise it saves nothing. The page then plays that run, with its times and its count of
correct answers, and opens on Chase. Each answer keeps the [score it got live](live-camera.md#how-chase-is-scored)
and how far the ball moved while its picture was up, which the score rests on. The page shows that score and
doesn't work it out again. `pnpm test` checks that the two agree. Watch the run before you publish it.

## Video questions

These are evidence that the model answers questions about direction and events. The page doesn't play
them. We drew the two clips for this test. `public/video/make.py` makes both from plain
shapes, with no outside footage, fonts or sound. The second clip has the same drawings in
the opposite order, encoded as its own file. We asked the pinned weights four questions,
once each, offline, on a Mac's GPU:

| Question | Clip | Answer | Time on that Mac |
| --- | --- | --- | ---: |
| Which way does the robot move? | Forwards | Left to right, 0.9995 | 2,305 ms |
| The same | Backwards | Right to left, 0.9993 | 1,550 ms |
| Is the status light red, and when? | Forwards | Present 0.9975, 1.64 to 4.21 s | 2,912 ms |
| Does a person enter, and when? | Forwards | Present 0.0002, 0.01 to 7.20 s | 3,127 ms |

The light is really red from 2.5 to 5.0 seconds, so the model's interval is 0.8 to 0.9
seconds early. The overlap (IoU) works out at 0.51, and the model predicted 0.74. No
person ever enters, but the model still gave an interval and predicted an overlap of 0.61.
Its presence estimate and its interval are separate, uncalibrated outputs. Use both, and
test any cutoff on your own footage.

These are four answers about simple drawings. They don't measure accuracy, and we haven't
timed video questions on Reactor.

Everything behind them is in `public/video`:

- `robot-right-alert.mp4` and `robot-reversed-alert.mp4` are the exact files the model was
  asked about.
- `results.jsonl` is the test's own output, with each question, every probability and the
  SHA-256 of the clip.
- `ground-truth.json` says when each event really happens. `make.py` writes it.
- `inputs.webp` holds the 16 frames sampled from each clip, one every half second from 0 to
  7.5 seconds. `node scripts/video-frames.mjs` rebuilds it by decoding each clip separately.

`pnpm test` checks the clips against the recorded hashes, and all 32 sampled frames
against the positions in `make.py`. Being one frame out fails the test.

`make.py` needs ffmpeg with libx264 and writes into its own folder. Another ffmpeg version
can encode different files, and the recorded answers wouldn't apply to those.

### Ask the model again

This needs the model package, `models/sensenova-decision-4b` in the
[Reactor Cookbook](https://github.com/reactor-team/reactor-cookbook). The page's download
doesn't include it, so clone the cookbook too if you started from the download.

Use a Python 3.12 environment. Run these from the `sensenova-live` folder, with `PACKAGE`
set to where the model package is:

```sh
PACKAGE=../../models/sensenova-decision-4b
python -m pip install -r "$PACKAGE/requirements.txt"
python scripts/capture_video.py --package "$PACKAGE" --weights <weights folder> \
  --source <SenseNova-Decision checkout> --device mps --out results-new.jsonl
```

That path is right in a cookbook checkout. From the download, use the full path instead, such
as `PACKAGE=/path/to/reactor-cookbook/models/sensenova-decision-4b`. The model package's README
names the exact weights and SenseNova-Decision commits to use.

We ran this script once on a Mac, offline, with the pinned weights and the original clips.
All four results matched `results.jsonl` exactly, apart from the time each took. That
checks the script and the recordings on a Mac. It isn't a test on Reactor.

## Cartons

`public/cartons/replies.json` holds all 65 matched replies from one run on December
26, 2026, on a B200 with model package 0.6.0. Each box was in view for
three seconds on a drawn conveyor. 56 answers were right. The 9 wrong ones were all about a crushed
box, which got 11 answers.

The page shows four of the six boxes: sealed, torn, sealed and tall, and open. The crushed one and a
second sealed one aren't on the belt, and **How this works** gives the count for all six. So the
four you see aren't a measure of accuracy. The photos are AI-generated, and six pictures can't tell
you how the model does on real damage.

## Checklist

This replays the B200 sessions from the [packing benchmark](../benchmark/README.md) of
December 23, 2026. The full study has 12 sessions on two GPUs, with 384 scene changes
and 3,270 model replies. The page draws the exact frames the model received and shows
each reply when it reached the client. Each session's warm-up is left out, as it is
in the study.

The study's four drawn tabletop scenes change every 2.5 seconds. The results describe
speed on those scenes. They don't predict accuracy on real footage. The page also
charts the RTX PRO 6000. The two GPUs were tested under different conditions, so the
results aren't directly comparable. The [report](../benchmark/README.md) explains what
each figure means.

`benchmark/` holds the report, the captures, the exact frames, the analysis and where each
file came from. `pnpm build` makes the full replay from it. `node scripts/kit-data.mjs`
rebuilds `public/kit` and checks every frame against the hash in each capture.
