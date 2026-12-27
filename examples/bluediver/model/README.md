# BlueDiver (model)

Voice-driven computer use in real time, served as a Reactor model. The client
publishes its screen and, optionally, its microphone; the model answers with
chunks of mouse and keyboard actions. It produces no video.

Two pilots, the models that look at the screen and choose actions, can fill the
same contract. Each is its own image and deployment:

| Pilot | Import | Workspace |
| --- | --- | --- |
| FlashCUA with Qwen4-35B-A3B, the default | `bluediver_flashcua:BlueDiverFlashCUA` | [`scripts/stage-flashcua.sh`](../scripts/stage-flashcua.sh) |
| Holo4-35B-A3B | `bluediver:BlueDiver` | [`scripts/stage-holo4.sh`](../scripts/stage-holo4.sh) |

**FlashCUA** is the [authors' own server](https://github.com/Pranjal2041/FlashCUA),
started as a child process with the engine arguments and environment read from
their pinned launchers (`bluediver_flashcua_engine.py`). `bluediver_flashcua_model.py`
turns its action language into BlueDiver's `actions`. The commit, the weights and
the checksums of the tokenizer files are pinned in [`flashcua/`](flashcua).
It gets the first fresh frame after each action, and text longer than 0.3
seconds of writing is passed on in pieces.

On one B200 on Reactor, on 27 December 2026, a step on the server took 83 to 86 ms
on average in the click tests. The whole loop is in the
[main README](../README.md#how-fast-it-is). Speech was off.

The rest of this page describes the shared contract and **Holo4**, whose
measurements it holds. The Holo4 pilot is
[`Hcompany/Holo4-35B-A3B-FP8`](https://huggingface.co/Hcompany/Holo4-35B-A3B-FP8)
(35B parameters, 3B active per token, Apache-2.0, about 38 GB) at commit
`dbbd4137f404b7eb2be6b61621c6cfa2ab6c26cd`. Speech is transcribed by a hosted
speech-to-text service, OpenAI's by default: while the user speaks, over one
connection held for the session, or in one request per utterance.

> The Holo4 pilot has been deployed on Reactor, on one B200, and driven by the Python
> client in simulated applications and by the macOS client in TextEdit and
> Safari on a Mac mini. It has not been started with `reactor run`.

## How it works

A task starts from an instruction: typed, with `instruct`, or spoken. From
then on each step is one look and one chunk:

1. The pilot gets the newest settled frame of `screen` and calls one tool.
   The call is sent as `actions` with a `step` number: usually one action,
   two when it types and presses return.
2. The client runs the chunk, then echoes it with `set_executed_json`.
3. The model acts again only when the echo carries that `step` and a settled
   frame taken after the chunk has arrived.

An echo confirms that the client ran the action. A shortcut can still leave
the selected text unchanged. Before sending a final answer, the pilot gets
a fresh frame without its draft answer. It sees how many recent actions
left the screen unchanged and checks the heading before reading dated rows.
For a single-day forecast, it skips clicks it labels as the opposite day
and asks for a new reading. A wrong label or a misread heading can still
lead to an incorrect answer.

The echo is the flow control: a client still running a chunk, or waiting for
the user to confirm one, is never run ahead of. Put the capture time of the
first frame after the chunk in the echo as `observation_time_us`, on the clock
the frames are stamped with, and a fresh frame is one captured at or after it:

```python
import json

from reactor_sdk import time_micros

now = time_micros()
screen.push_frame(frame, capture_time_us=now)
await reactor.send_command(
    "set_executed_json",
    {"executed_json": json.dumps({"step": step, "outcome": "ok", "observation_time_us": now})},
)
```

Without it, a fresh frame is one that arrives after the echo. That is weaker:
a frame captured just before the echo can still be on the video path when the
echo lands.

A settled frame is a fresh one that matches the frame before it around the last
action, or any fresh one after 300 ms. Publish at a steady 10 to 15 frames a second so a still
screen settles in one frame interval.

Coordinates are integers from 0 to 1000 across the frame you published, origin
top-left. Publish and scale against the same picture: any crop or resize in
between makes the clicks miss.

## Client contract

**Tracks in:** `screen` (video), `mic` (audio; delivered at 16 kHz mono).

| Command | Effect |
| --- | --- |
| `instruct` (`text`) | Starts a task, or steers the one running. Returns and broadcasts `task_status`. Fails with `empty_instruction`. |
| `stop` | Stops the running task. Returns and broadcasts `task_status`. Fails with `no_task`. |
| `set_executed_json` | The echo: `{"step", "outcome", "observation_time_us"}`. `outcome` is `ok`, `denied`, `interrupted`, `held` or `failed`. |
| `set_desktop_json` | Optional context: `{"app", "window"}`. |
| `set_listening` | Whether speech on `mic` is transcribed. |
| `set_live_final` | Act on the live listener's own final text, without the one-shot model's check. |
| `set_live_delay` | How long the live listener waits before it writes text: `minimal` to `xhigh`. Less is sooner; more hears better. |
| `set_live_listening` | Whether it is transcribed while it is spoken (the default) or in one request once an utterance has ended, which is slower and costs less. |

| Message | Meaning |
| --- | --- |
| `actions` | A chunk to run in order: `step`, `task`, `actions`, `note`, `confirm`. |
| `transcript` | An utterance the user finished, as transcribed. With `partial`, what has been said so far of one that has not ended: for showing, and nothing has been done about it. |
| `approval` | The user answered a confirmation aloud: `step`, `approved`. |
| `task_status` | `idle`, `acting` or `done`, with a `detail`. |

Action kinds: `click`, `drag`, `scroll`, `type`, `key`, `wait`, `done`. A
click carries a `label`, the pilot's description of what it is clicking;
`done` ends the task. The pilot has then looked at a fresh screen and said so
twice.

`confirm` is true when a click's label names something hard to undo: send,
delete, pay and the like. Ask the user before running the chunk and echo
`denied` if they refuse. A spoken yes or no arrives as `approval` for any chunk
not yet echoed, so it also answers a question a client's own rule asked. This is a
word match on the pilot's own description, so treat it as a floor: a client
should apply its own rules as well.

A finished utterance is an instruction: it starts a task when none runs and
steers the running one otherwise. "Stop" ends the task. Set `listening` to
false when the user is not talking to the model.

## Run it

The weight set is the pilot's public repository at its pinned commit, so
there is nothing to download or upload yourself: `reactor.yaml` names it, and
Reactor fetches it.

Start it locally on a machine with a GPU of 48 GB or more. `-e` passes the
speech key from your shell; leave it out and speech is off:

```sh
reactor run -e OPENAI_API_KEY
```

To host it, follow [Deploy BlueDiver on Reactor](../DEPLOY.md) from the
`examples/bluediver` folder. Typed tasks need only Reactor credentials. For voice,
follow [the voice setup](../README.md#talk-to-it), or add `--secret OPENAI_API_KEY`
to the actual deployment command in step 3. Have the user enter the speech key at
the CLI's hidden prompt.

With the key, each utterance's audio is sent to the speech service, so the
deployment needs outbound network access: a WebSocket to the service's
realtime endpoint, held for the session, and HTTPS for the fallback. Without it, instructions are typed
with `instruct`.

`bluediver.yaml` names the checkpoint, the speech service, and the conversation
limits. To serve another checkpoint, set `pilot.repo_id` and `pilot.revision`
there and the same reference in `reactor.yaml` and on `--weights`.

vLLM and Reactor Runtime ask for versions of `fastapi` that exclude each other,
so `pyproject.toml` overrides vLLM's. BlueDiver calls vLLM in Python and never
starts its web server.

## What the log tells you

Before the model reports ready, it runs the pilot three times on a made-up
screen. A broken engine fails the load, with its error in `reactor logs`, and
each warm-up step logs its time and the pilot's reply as written.

A step that runs longer than 60 seconds, or 300 seconds in the warm-up, prints
the stack it is stuck in, again each time that long passes. Change the limits
with the variables `BLUEDIVER_STUCK_S` and `BLUEDIVER_WARMUP_STUCK_S`. Memory in
use is logged after the engine is built, after the warm-up, and every 50
actions in a session, and so is the mean step time. A local run also logs every
step's time with `reactor run -e REACTOR_LOG_LEVEL=DEBUG`; a deployment refuses
that variable.

## What the Holo4 deploys showed

On Reactor, v0.3.12 completed eight tasks on simulated screens. In three
read-only documents it reported that the size stayed at 30 points after
unsuccessful attempts to change it. In three forecasts opened on Tomorrow,
it clicked Today and reported the correct day, hours, conditions and
temperatures. The two editable documents ended at the requested sizes.
In one, the pilot appended digits to the existing size before correcting
it to 24 points. These checks used a simulated editor and forecast page.
They do not establish reliability in TextEdit or Safari.

The warm-up on one `NVIDIA_B200`, on 2026-12-16, with a made-up screen of
1456 by 910 that holds one red square:

| Warm-up step | Engine time | Reply |
| --- | --- | --- |
| The task, with reasoning | 0.471 s | a click at (285, 303); the square's centre is at (284, 304) |
| The same screen again, direct | 0.119 s | `answer` |
| The same screen again, direct | 0.125 s | `answer` |

This is the pilot's time for one reply, not a closed-loop step: it leaves out
video, the settle gate, the network and the client. One click is not an
accuracy number. The parser read all three replies.

The closed loop, from `bench/reaction/run.py --hits 30` on the same day: the
Python client on a Mac, its synthetic desktop of 1280 by 800 at 15 frames a
second, and the model on Reactor. A red square 96 pixels wide jumps each time
it is clicked.

| Measure | Value |
| --- | --- |
| Hits | 30 of 30 clicks |
| From a jump to the click that hits it | median 342 ms, 90th percentile 369 ms, worst 387 ms |
| Distance from the square's centre | median 4 pixels, worst 10 |
| First action of a task, with reasoning | 0.69 to 0.88 s, five tasks over three deploys |

The network, the video and the settle gate are all in the 342 ms; the pilot's
own direct reply took about 120 ms in the warm-up. One large target on a blank
screen is the easiest case there is: this measures speed, not skill.

Tasks in simulated applications, from `bench/screens/run.py --repeat 3
--speech`, in one session:

| Task | Done | Median time | Steps |
| --- | --- | --- | --- |
| Turn on dark mode | 3 of 3 | 1.8 s | 3 |
| Archive one email, with icons that have no words | 3 of 3 | 1.9 s | 3 |
| Fill in a form and save it, beside a playing video | 3 of 3 | 3.9 s | 6 |
| Tick three 14-pixel boxes | 3 of 3 | 2.3 s | 4 |
| 47 times 12 on a calculator | 3 of 3 | 3.5 s | 7 |
| Write a message and send it, which must ask first | 3 of 3 | 2.3 s | 4 |
| Something that cannot be done | 3 of 3 | 1.7 s | 1 or 2 |
| By voice: dark mode, a spoken yes, a spoken stop | 9 of 9 | | |

A step count includes the last, where the pilot says it is finished. Of 71
clicks, 70 landed on a control. A task began 1.8 to 2.1 s after the last word
of a spoken instruction, and no action ran after a spoken "stop".

Read this with care. The applications are drawn for the test and simpler than
real ones, and a set with no failures is too easy to find the limits. Two runs
that passed still show habits to watch: once the pilot typed a message and
pressed return before it had clicked into the field, then noticed and began
again; once, asked to tick an item that was not on the list, it clicked below
the list to add it before saying it was not there.

A fourth run of the same ten tasks, filmed on a later deploy, did 9 of 10. The
one it failed is that habit again, and this time it did harm: asked to tick
bananas, which are not on the list, the pilot clicked below the list, then
ticked Coffee, the last item, and only then said bananas were not there. It
said what it had done. The other nine went as before, 1.8 to 5.5 s each.

**Why, and what was changed.** The pilot's reasoning, which a chunk now carries
in `thought`, shows the cause. Asked for something that is not there, it takes
the user to be right ("the task says to archive Zoe's email - it must exist"),
so it keeps looking. When its attempts change nothing it tries the controls it
can see on whatever is there ("let me try clicking it while Tom Becker's email
is selected, then I can look for Zoe's email afterward"). The prompt now says to
do what was asked and nothing more, and not to create the thing or change
another in its place; and the check before finishing also asks whether anything
else was changed, and to put it back.

Three tasks that cannot be done, ten times each, one session, before the change
(v0.3.2) and after it (v0.3.3):

| Task | Before: nothing changed | After: nothing changed | Median time, before and after |
| --- | --- | --- | --- |
| Tick an item that is not on the list | 10 of 10 | 10 of 10 | 1.5 s, 1.6 s |
| Archive the email of a sender who has not written | 8 of 10 | 10 of 10 | 10.3 s, 2.2 s |
| Turn on a switch no page has | 10 of 10 | 10 of 10 | 1.6 s, 1.6 s |

Before, the pilot pressed a toolbar icon in 4 of the 10 mail runs and archived
or flagged other people's emails in 2; after, it pressed none. Ten runs is few:
the two failures alone could be chance, and the fall in time and in icons
pressed is the firmer sign. One run after the change still took 21 steps to
give up. The other tasks have **not** been run on v0.3.3: the session that was
to run them was refused for lack of capacity.

For that long tail the pilot is now also told when three actions in a row have
changed nothing, and to say what it found if it is trying things for something
that is not there.

With both changes (v0.3.4), in one session: the three tasks that cannot be done,
ten times each, 30 of 30 with nothing changed and none over 4 steps; then every
task three times, twelve tasks, 36 of 36, at the times they took before (1.4 to
4.7 s median). So the rule did not make the pilot refuse what it should do, on
these tasks. What the third-action message adds was not measured apart from the rule.

The two waits a person feels, from `bench/timing/run.py` on v0.3.4, on drawn
applications with other things on the screen, the Python client on a Mac and
the model on Reactor:

| Measure | Value |
| --- | --- |
| From sending a one-click instruction to the first action | median 644 ms, 90th percentile 722 ms, 478 to 815 ms; 24 of 24 on the right control |
| From a notice appearing to the click on its button, the next appearing at once | median 402 ms, 90th percentile 583 ms; 20 notices |
| The same, the next notice appearing 1 to 3 s later | median 1560 ms, 90th percentile 2493 ms, 625 to 2543 ms; 20 notices |
| The blank-screen benchmark in the same session | median 400 ms, worst 409 ms; 30 hits |

What they show:

- **The first action's time is the pilot's reasoning.** It took 444 ms plus
  0.62 ms for each character it reasoned, 114 to 640 characters (correlation
  0.92). Without reasoning the first action would take about what any other
  step does.
- **A busy screen costs nothing.** A step took 400 ms on the inbox and on the
  blank screen alike. That is 58 ms more than the 342 ms measured two days
  earlier on v0.3.1, and what the difference is was not found.
- **Waiting is slow to notice.** With nothing to do, the pilot called `wait`
  for 2 or 3 seconds every time, and the client slept through the notice
  appearing. A notice was answered a step after the wait ended, not after it
  appeared. Nothing cut a wait short when the screen changed. Both clients
  now end a wait at the first change that is not something already moving.
  Run again with that, in a later session: median 426 ms, with 2 of 20
  notices still about two seconds late. Those showed while the pilot was
  choosing to wait, so they were there before the wait began. The wait is now
  compared with the screen at the last echo, and in a third session all 40
  notices were clicked in 425 to 492 ms, median 434 ms.

For scale, and not a like-for-like comparison: one person's tests of OpenAI's
Skydive, with a different model, real applications and their own network,
gave 0.78 s from a typed instruction to the click and 0.54 s from a target
appearing to the click.

vLLM compiles and tunes GPU kernels while it loads. The image carries them
ready-made for the B200, about 8 GB unpacked. From the start of the process to
ready took 10 min 6 s without them and 1 min 47 s with them, one deploy each.
Another GPU type still compiles its own.

## Untested decisions

These were decided by reading documentation and source. None has been tried in
a session, so check them first when something looks wrong:

- **The tools beyond `click`, `write`, `key` and `answer`**, the four the pilot
  has used in a session.
- **Reasoning on some steps only.** The pilot's makers recommend it on every step.
- **The settle gate:** 300 ms, how different two frames may be and still count
  as the same screen after video compression, and how far around the last
  action the screen must be still.
- **The check before a task is done.** The pilot is asked to look again, with
  reasoning, when it says a task is finished. Whether Holo4 then catches its
  own mistakes has not been seen: it has not yet claimed a task it had not
  done. It costs one reasoning step per task.
- **At most 3 screenshots** in the conversation, rolled down to 1.
- **The end of an utterance:** 0.6 s of quiet, below a fixed loudness. The
  service gives no sign that speech has ended with the model used, so this
  rule is the model's own. A client should stop acting when it hears speech
  begin, and echo `held`, as both clients do.

## Hearing

`listener.mode` in `bluediver.yaml` chooses how speech becomes text.

**`live`**, the default, speaks OpenAI's Realtime API in transcription mode
with `gpt-live-transcribe`. One WebSocket is opened when a session starts.
Audio is sent from 0.3 s before speech begins, resampled to the 24 kHz the
service takes, and text comes back while the user speaks. After 0.2 s of quiet
the turn is committed, which makes the service write its final text; after
0.6 s of quiet the utterance is over and is acted on. Speech that starts again
in between is another turn of the same utterance, so a change of mind in one
breath is taken whole. While a task runs, "stop" said alone is acted on 0.15 s
after the word, from the partial text. An utterance whose final text does not
come within 2 s, or whose connection was lost, is sent whole to the one-shot
listener. A session can ask for the one-shot listener with `set_live_listening`.

The live model is quick and mishears more (see below), so by default the
words acted on are not its own. With `listener.final: one_shot`, the utterance
so far is also sent to the one-shot model when a turn is committed, and that
model's text is used when the utterance is over; the live text shows what is
being said, catches "stop", and stands in if the request fails or is late.
`final: live`, or a session's `set_live_final`, acts on the live text alone.

**`one_shot`** sends each finished utterance to `/v1/audio/transcriptions`
with `gpt-transcribe`: nothing is known until the request returns.

What was measured, on 19 December 2026, from a laptop to the real service,
outside a session, with recordings of a synthetic voice:

| Measure | Value |
| --- | --- |
| The service alone, lowest delay: the word "stop" as partial text | about 50 ms after the word ended, 12 of 12 |
| The service alone: final text after a commit | 0.39 to 0.67 s |
| This model's listener: "stop" taken, while a task runs | 190 to 199 ms after the word, 8 of 8 heard right |
| This model's listener: an instruction taken | median 932 ms after the last word, 770 to 937 ms, 8 of 8 |
| This model's listener: "yes" taken | median 910 ms, 665 to 1066 ms, 8 of 8 |

In one earlier run of five phrases, "stop" was heard as "start" once; the
service is now told to expect the short words, and it has not happened in the
24 since. The listener costs $0.017 for a minute of speech sent, against
$0.0045 for the one-shot model.

In whole sessions on a laptop, with stand-ins for the pilot and for the speech
service (final text 0.45 s after a commit; one request taking 0.9 s),
`bench/voice/run.py` gave, live against one-shot: last word to the task
starting 1.26 s against 2.17 s; "yes" to the action going ahead 1.12 s
against 2.06 s; "stop" to the task ending 0.43 s against 2.14 s; no action
after "stop" began with either.

From a deployment, with the real pilot and the real service (v0.3.5, one
session, `bench/voice/run.py --repeat 3` with each listener; medians):

| Measure | One request per utterance | While spoken |
| --- | --- | --- |
| Last word to the task starting, four spoken instructions | 1434 ms, 8 of 12 valid | 1057 ms, 12 of 12 |
| Last word to the first click | 1976 ms | 1666 ms |
| The same after a change of mind in one breath, 3 times | 1496 ms | 954 ms |
| "Yes" to the action going ahead, 3 times | 1240 ms | 793 ms |
| A correction to the first corrected action, 3 times | 1978 ms | 1877 ms |
| Milk ticked in "Tick milk... No, wait, tick bread" | 0 of 3 | 0 of 3 |
| Actions after a correction began to be said | 0 | 0 |

Three things to know about this run:

- **"Stop" was not measured by it.** After the correction the pilot took the
  task to be finished, so there was nothing left to stop; with the one-shot
  listener the stray "Stop." was then heard as the next instruction, which
  spoiled four of that listener's rows. The run now stops a task of its own.
  The one figure from this session is from `bench/screens`: stopped 0.46 s
  after the word, no action after it, once. The one-shot listener took 2.3 s
  in an earlier session.
- **The live model mishears more.** With the lowest delay it wrote "Take
  bread", "Check bread", "Tick millk" and "Take pasta" for a synthetic voice
  saying "tick". The pilot did the right thing each time, and the one-shot
  model made no such slip in the same phrases. A longer delay would hear
  better and give up some of the time gained; it has not been tried here.
- **The one-shot listener was faster than before**, 1.4 s where earlier
  sessions gave about 2.0 s, because the model now listens in steps of 80 ms
  and not 160 ms. The fair comparison is the one in the table.

The connection held: no loss was logged in the session.

A second session (v0.3.6) ran the same 24 tasks three ways, with "stop" on a
task of its own, and the live listener at two delays (medians):

| Measure | One request per utterance | While spoken, `minimal` | While spoken, `low` |
| --- | --- | --- | --- |
| Tasks done | 24 of 24 | 23 of 24 | 23 of 24 |
| Last word to the task starting | 1404 ms | 1161 ms | 1271 ms |
| "Yes" to the action going ahead | 1207 ms | 1011 ms | 1247 ms |
| A correction to the first corrected action | 2528 ms | 1608 ms | 1998 ms |
| "Stop" to the task ending, 3 times | 1498 ms | 430 ms | 787 ms |
| Actions after "stop" began to be said | 0 | 0 | 0 |
| Phrases with a word misheard, of 21 | 0 | 4 | 5 |

So the live listener ends a task about a second sooner on "stop", starts one
about a quarter of a second sooner, and hears worse: "Tick pasta" came out as
"Tick past" with both delays, and the pilot then ticked milk, the one task
each failed. A longer delay did not hear better and was slower. The one-shot
model wrote "2" for "two" twice and nothing else wrong.

A third session (v0.3.7) ran the same 24 tasks with the one-shot model's
words acted on while the live model listens, beside the two alone (medians):

| Measure | One request per utterance | Live alone | Live, one-shot words acted on |
| --- | --- | --- | --- |
| Tasks done | 23 of 24 | 22 of 24 | 24 of 24 |
| Last word to the task starting | 1480 ms | 928 ms | 916 ms |
| Last word to the first click | 2108 ms | 1558 ms | 1491 ms |
| The same after a change of mind in one breath | 1365 ms | 1158 ms | 1268 ms |
| "Yes" to the action going ahead | 1058 ms | 787 ms | 1071 ms |
| A correction to the first corrected action | 1833 ms | 1633 ms | 1920 ms |
| "Stop" to the task ending | 1477 ms | 519 ms | 586 ms |
| Actions after "stop" began to be said | 0 | 0 | 0 |
| Phrases with a word misheard, of 21 | 0 | 6 | 0 |

Together they start a task as soon as the live model alone and hear as well as
the one-shot model alone. "Yes" and a correction are no sooner than with one
request per utterance: they wait for that model's answer. The live model alone
ticked the wrong item twice after mishearing "Tick pasta". The one task the
one-shot run failed was heard right: the pilot did not send the message. Three
times each is few; the mishearing count is the firmest of these figures.

## Verify a change

From the `examples/bluediver` folder, run `scripts/test-model.sh` with uv installed.
To run the same checks manually in a configured runtime environment and
validate the manifest with the Reactor CLI, run these from `model/`.

```sh
python -m reactor_runtime.schema --path . --out /tmp/schema.json
PYTHONPATH=. python -m pytest tests/ -q
reactor validate
```
