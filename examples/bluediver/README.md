<img src="docs/icon.png" width="112" alt="BlueDiver icon: a diving helmet under water">

# BlueDiver

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](../../LICENSE)

**Your own computer-use agent: privately deployed, fast, cheap to run, and built to
scale massively.** Tell it what to do, typed or out loud. It watches a live video of
the screen, then clicks and types. The model runs in your own deployment on
[Reactor Serve](https://www.reactor.inc/product/serve), so your computer needs no GPU.

![BlueDiver reads a receipt and fills in an expense form in 2.6 seconds](docs/receipt.gif)

*Real time: six fields read from the receipt, typed in and saved in 2.6 seconds, on
one NVIDIA B200. The cursor is drawn from the recorded actions.*

- **Private.** You deploy the model to your own Reactor account, on GPUs reserved for
  you. Your screen goes to that deployment.
- **Fast.** 231 ms per target in the Human Benchmark Aim Trainer, over the
  internet. The published figure for OpenAI's Skydive is 504 ms.
  [How it was measured](#how-fast-it-is).
- **Cheap to run.** The models are open, so there is no fee per action. You pay for GPU
  time by the minute, and nothing for GPUs once you scale to zero.
- **Built to scale.** One command [adds GPUs](#scale-it). Reactor Serve is made for
  thousands of live sessions at once.
- **Open.** Apache-2.0 code, open-weights models, and a choice of two:
  FlashCUA, the default, and Holo4.
- **You stay in charge.** The app on your side asks before it sends, deletes or
  pays, and pauses when you take over.

[Set up Reactor Serve](#set-up-reactor-serve) · [Hand it to your AI agent](#or-ask-your-ai-agent) · [Build from source](BUILDING.md) · [Mac app](clients/macos/README.md) · [Python client](clients/python/README.md) · [What has run](STATUS.md)

> This is an early release. The model can click the wrong thing, or say it
> finished when it did not. Check its work, and start with the simulated screen.

> [!IMPORTANT]
> **Reactor Serve is in early access.** You need it to host the model.
> **[Request access](https://www.reactor.inc/product/serve#access)** or email
> [team@reactor.inc](mailto:team@reactor.inc). We already have hundreds of partners
> trialing it at scale.

## Try it without a GPU

You need [uv](https://docs.astral.sh/uv/). This tests the client with a stand-in
model. It needs no account or key.

```sh
git clone https://github.com/reactor-team/reactor-cookbook.git
cd reactor-cookbook/examples/bluediver
(cd clients/python && uv run --locked --python 3.12 pytest -q tests)
```

## Why Reactor Serve

[Reactor Serve](https://www.reactor.inc/product/serve) is serverless infrastructure
built for real-time AI: world models, live video, avatars, robots, and agents like this
one. Video streams in and actions stream out over one live connection, instead of a new
request for every screenshot, and that is what lets BlueDiver react in a fraction of a
second. One command puts your model on GPUs reserved for you, in regions around the
world, close to the people using it. Start with one GPU and grow to thousands of
sessions with the same code. Pay by the minute, or reserve capacity for steady traffic.
Reactor looks after the GPUs, the connections and the monitoring, so you can work on
your agent. If your model runs in Python on a GPU, it can run on Serve too.

## Set up Reactor Serve

#### GPU time costs money while it is on. Step 7 turns it off.

**1. Ask for early access.** [Request it here](https://www.reactor.inc/product/serve#access),
or email [team@reactor.inc](mailto:team@reactor.inc). Say that you want to run BlueDiver
and need one NVIDIA B200. Someone at Reactor turns on access and the GPU for your
account, so signing in is not enough by itself.

**2. Install the Reactor CLI and sign in.** Send us the account name that `whoami`
prints.

```sh
curl -fsSL https://reactor.inc/install | bash
reactor auth login
reactor whoami
```

**3. Check that you are ready.** `serve_enabled` should be 1, and `NVIDIA_B200` should
have at least one GPU remaining.

```sh
reactor quota list
reactor gpu list
```

**4. Deploy the model.** Use your own account name. This builds the image on
Reactor and leaves it stopped.

```sh
export BLUEDIVER_MODEL=your-org/bluediver-flashcua
reactor project create "$BLUEDIVER_MODEL"
stage=$(scripts/stage-flashcua.sh "$BLUEDIVER_MODEL")
weights=$(awk '/^  weights_path: / {print $2}' "$stage/reactor.yaml")
(cd "$stage" && reactor deploy production -p "$BLUEDIVER_MODEL" \
  --weights "$weights" --gpu NVIDIA_B200 --desired 0)
```

**5. Start one GPU.** Go on when the status says `ready`.

```sh
reactor scale production -p "$BLUEDIVER_MODEL" --desired 1
reactor status production -p "$BLUEDIVER_MODEL"
```

**6. Give it a task.** [Set `REACTOR_API_KEY`](BUILDING.md#first-task) first. The
first command uses a screen drawn in memory. The second opens a browser window of
its own.

```sh
cd clients/python
uv run --locked --python 3.12 python main.py "Click the red square"
uv run --locked --python 3.12 --extra browser python main.py --computer browser \
  --channel chrome --url https://www.openstreetmap.org "Get directions from the Ferry Building to Stanford"
```

**7. Turn the GPU off**, and check that it says `stopped`.

```sh
reactor scale production -p "$BLUEDIVER_MODEL" --desired 0
reactor status production -p "$BLUEDIVER_MODEL"
```

If a deploy is refused with 402, 403, 409 or 429, your account is missing access, a
quota or credit. [See what each one means](https://www.reactor.inc/agents/serve/access),
or email us. The [deployment guide](DEPLOY.md) explains every step. To control your
Mac's own screen, build the [Mac app](BUILDING.md#mac-app).

### Or ask your AI agent

> Read AGENTS.md and set up BlueDiver from scratch on this Mac. Test the
> clients and build the Mac app. Reuse a deployment I authorize or help me
> sign in and deploy BlueDiver on my Reactor account. Ask before starting
> a paid GPU. Verify two hits on the simulated red square. Keep my desktop
> and microphone off. Shut down any GPU you started even if the test fails.
> Report the result and final GPU state. Never ask for a key in chat.

The [agent guide](AGENTS.md) covers permissions, real desktop tasks and how to
check the result.

## Scale it

Your computer only sends its screen and carries out the clicks. The model runs on
Reactor Serve, so more capacity is one command:

```sh
reactor scale production -p "$BLUEDIVER_MODEL" --desired 3
```

Reactor places the GPUs across its regions. Name regions with `--prefer-regions` to
keep them near your users. Reactor
[publishes](https://www.reactor.inc/agents/serve) a range of 0 to 10,000 concurrent
sessions for Serve. How far you can go depends on your account's GPU allowance. We
have measured BlueDiver on one GPU.

## Choose a model

| Model | Best for | Weights |
| --- | --- | --- |
| **FlashCUA** (default) | The fastest steps | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), on the [FlashCUA](https://github.com/Pranjal2041/FlashCUA) authors' serving stack. Apache-2.0, both |
| **Holo4** | Reasoning before it acts, and a simpler image | [`Hcompany/Holo4-35B-A3B-FP8`](https://huggingface.co/Hcompany/Holo4-35B-A3B-FP8). Apache-2.0 |

Each is its own deployment. List them once, then
[switch by name](BUILDING.md#switch-between-models), in the Mac app's menu or with
`--model holo4`.

## Talk to it

Voice is optional and off until you set it up. It needs one more thing than typing
does: **an API key for a speech-to-text service**, OpenAI's by default. The key goes
on your Reactor deployment, not on your computer.

Before you turn it on:

- **Your voice leaves Reactor.** The deployment sends the audio of what you say to
  the speech service, under that service's terms.
- **You pay that service.** With the default settings it costs about 2 cents for each
  minute of speech, on top of the GPU.
- **Everything the microphone hears counts as an instruction**, including other people
  in the room.

**1. Add the key to your deployment.** Do this while the GPU is off, because a new key
restarts a running one. The command asks for the key without showing it.

```sh
reactor environment update production -p "$BLUEDIVER_MODEL" --secret OPENAI_API_KEY
```

**2. Start the GPU**, as in step 5 above.

**3. Turn on the microphone.** It is off by default in both clients.

- **Mac app:** click the microphone button before you press **Start**, and allow
  access when macOS asks. The button is locked while a session is open.
- **Python client:** add `--voice`. This one uses the screen drawn in memory:

  ```sh
  cd clients/python
  uv run --locked --python 3.12 --extra voice python main.py --voice
  ```

**4. Say "Click the red square"** to the Python client, or any small task to the Mac
app. Your words should appear as you speak. Say "stop" to end a task, and "yes" or
"no" when it asks for approval.

**If your words never appear, check the key first.** Without one, neither client warns
you: the microphone still sends audio to your deployment, BlueDiver pauses for about
three seconds whenever it hears a sound, and nothing is understood.

To turn voice off, switch the microphone off. To remove the key as well, run the
command in step 1 with `--unset OPENAI_API_KEY` in place of `--secret OPENAI_API_KEY`.

To use another speech service, change `listener` in the model's `bluediver.yaml` before
you deploy. The [model README](model/README.md#hearing) explains how it works and what
we measured.

## How fast it is

Measured on 27 December 2026 with FlashCUA on one NVIDIA B200 on
Reactor. The client was a Mac driving Chrome over the internet. Times cover the
whole loop, from a target being drawn to the click on it:

| Test | Runs | Result |
| --- | --- | --- |
| [Human Benchmark Aim Trainer](https://humanbenchmark.com/tests/aim), 30 targets | 5 | 231 ms per target on average (209, 243, 258, 231, 216) |
| `bench/browser`, 30 targets | 3 | 193 ms per target on average, none missed |
| `bench/browser`, lit square, 20 s | 4 | 75, 104, 104 and 107 hits |
| `bench/reaction`, 30 clicks, no browser | 2 | median 180 and 167 ms |
| `bench/screens`, nine small tasks | 3 | 27 of 27 done |

For comparison, FlashCUA's authors
[report](https://cmu-l3.github.io/blog/2026/flashcua/) 504 ms per target for
Skydive and 219 ms for their own Qwen4 setup, on a B300, in the same Aim
Trainer. We did not run Skydive.

The grid varies because the pilot sometimes writes a sentence before every
click, which adds about 80 ms each time. Fast is not the same as right: on
OSWorld-50 the authors report 75.8% for this pilot and 87.6% for Skydive's
default mode.

## How it works

BlueDiver treats the desktop as a robot. The screen is the camera; the mouse and
keyboard are the actuators. Reactor already serves that loop for robot policies, so
BlueDiver reuses it unchanged:

```
 client                                   Reactor model (one GPU)
 ──────                                   ───────────────────────
 screen  ── video track, stamped ───────▶ application half: is a step due?
 mic     ── audio track ────────────────▶   ├─ listener: speech → instruction
                                            └─ pilot: frame → chunk of actions
 run the actions  ◀── `actions` message ──┘
 echo the chunk   ── `set_executed_json` ─▶ next chunk only after the echo
                                            and a settled frame taken after it
```

Off-the-shelf parts, no training:

| Role | What | Licence |
| --- | --- | --- |
| Pilot, by default: looks at the screen, chooses actions | [FlashCUA](https://github.com/Pranjal2041/FlashCUA), the authors' serving stack, with [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), on the GPU | Apache-2.0, both |
| Pilot, the other choice | [`Hcompany/Holo4-35B-A3B-FP8`](https://huggingface.co/Hcompany/Holo4-35B-A3B-FP8), on the GPU | Apache-2.0 |
| Listener: turns speech into the instruction | A hosted speech-to-text service, OpenAI's by default: transcribed while you speak, over one connection per session | Their terms |

Each pilot is its own deployment, and a client can
[switch between them](BUILDING.md#switch-between-models). Both have 35B
parameters and run about 3B of them per token.

Speed comes from the system around the pilot, not from a new model:

- **A live video track** instead of a screenshot upload per step.
- **An append-only conversation.** Each step adds one frame and one short
  reply, so the engine's cache covers everything but the new frame.
- **FlashCUA's engine.** BlueDiver runs the authors' server with their settings
  for Qwen4: their patched vLLM, their short action language, and long text
  passed on while it is still being written. FlashCUA gets the first fresh
  frame after each action and decides for itself whether the screen is ready.
- **For Holo4, a settle gate and selective reasoning.** It acts on a frame that
  matches the one before it, and reasons only when there is something to
  reason about.

## You stay in charge

- **Confirmation is enforced by the client**, because the client is what acts.
  A chunk runs only after you agree when it clicks something the pilot
  describes as send, delete, pay or the like, or when it matches a rule in
  [`shared/confirm_rules.json`](shared/confirm_rules.json) (Return and typed
  line breaks, destructive shell commands, delete and quit shortcuts). You can
  answer aloud.
- **Your hand wins.** In the Mac app, a click, a key or a scroll of yours cuts a
  chunk short, and moving the pointer does not. The Python client on a real desktop
  notices only the pointer, so there moving it is what interrupts. The pilot is not
  asked again until you have been still for a moment.
- **Say "stop"**, or send the `stop` command. The client stops acting as soon
  as it hears you speak, and goes on only once it knows what you said. Your
  words are transcribed while you speak, and nothing is done about them until
  you have finished, so "Click A. No, wait, click B" does not click A. "Stop"
  said alone is the exception: it ends the task about half a second after
  the word. A task starts about a second after your last word. A loud noise with no words in it costs
  three seconds. See the model's README for what was measured.
- **Self-hosted pilot.** The screen goes to the configured Reactor deployment.
  Use one you trust. Speech is the exception: with a speech key set, the audio of
  each utterance, from just before you speak until you stop, goes to the
  speech service. Quiet between utterances is not sent. Leave the key out and the
  microphone off, and type instead.

Limits you should know about: the Python client judges a click on
the desktop by the pilot's own description of it, so a send button it calls
"blue arrow icon" is not caught. The macOS app and the browser window also read
the control's real name. Text on the
screen can try to steer the pilot (prompt injection), and confirmation contains
that risk without removing it. Inspect the result of each task before relying on it. Everything said into an open microphone is taken
as an instruction. Turn the microphone off when you are not talking to it.

## Layout

- [`model/`](model) — the Reactor model: a `reactor` CLI workspace, written to
  the Reactor Cookbook's model guidelines. Start with its [README](model/README.md).
- [`clients/python/`](clients/python) — a headless client and a synthetic
  desktop that needs no permissions. It can also drive a browser window of its
  own. Runs on macOS, Linux and Windows.
- [`clients/macos/`](clients/macos) — a menu-bar app for this Mac's own screen,
  microphone, pointer and keyboard, with an overlay. See its
  [README](clients/macos/README.md) for what has run.
- [`shared/`](shared) — the confirmation rules every client applies.
- [`bench/`](bench) — `pilot/measure.py` measures a checkpoint before you
  build on it; `reaction/run.py` measures the whole loop on a blank screen;
  `browser/run.py` does the same in a real browser, timed by the page;
  `voice/run.py` measures the wait after the last spoken word and what
  "stop" lets through; `timing/run.py` measures the two waits a person feels, on drawn
  applications: from asking to the first click, and from something appearing
  to the click on it; `screens/run.py` has
  it do small tasks in simulated applications, by text and by voice, and checks
  that each was really done.

## Contributing and help

Contributions are welcome. The [contributor instructions](AGENTS.md#contributor-instructions)
have the rules and the checks to run, for people and for coding agents.

- **Found a bug, or have an idea?** [Open an issue](https://github.com/reactor-team/reactor-cookbook/issues).
- **Found a security problem?** Email us, as [SECURITY.md](SECURITY.md) explains.
- **Want Serve access or more GPUs?** [Request access](https://www.reactor.inc/product/serve#access)
  or email [team@reactor.inc](mailto:team@reactor.inc).

[STATUS.md](STATUS.md) lists what has and has not run.

## Licence

[Apache-2.0](../../LICENSE), with credits in [NOTICE](NOTICE). The model weights carry their
own licences, linked above.

The FlashCUA image is built from
[FlashCUA](https://github.com/Pranjal2041/FlashCUA) by Pranjal Aggarwal and Sean
Welleck (Carnegie Mellon University), under Apache-2.0, at the commit named in
[`model/flashcua/Dockerfile`](model/flashcua/Dockerfile). Its source is
downloaded when the image is built and is not copied into this repository.

BlueDiver is an independent project, inspired by OpenAI's Skydive. It is not
affiliated with or endorsed by OpenAI.
