# BlueDiver headless client

A reference client for the BlueDiver model, in one file. It publishes the
screen, runs each chunk of actions, and echoes it. Copy
[`bluediver_client.py`](bluediver_client.py) rather than writing the loop
yourself: the model acts only on a frame stamped at or after the echo's
`observation_time_us`, and a client that gets the stamping wrong still runs,
but acts on pictures of the screen from before its own last action.

This client logs notes, marks and the transcript in the terminal. Use the
[native Mac app](../macos/README.md) for an overlay and on-screen approvals.

> Run against a deployed model on the synthetic desktop and in simulated
> applications. `--computer desktop` has never been run.

## Run it

Run the commands below from `clients/python`. For an agent-led setup,
start with the [agent guide](../../AGENTS.md).

You need [uv](https://docs.astral.sh/uv/). The synthetic desktop needs no
permissions and touches nothing:

```sh
uv sync
# Set REACTOR_API_KEY in your environment first.
export BLUEDIVER_MODEL='your-org/bluediver-flashcua'
uv run python main.py "Click the red square"
```

With several deployments, [list them in `BLUEDIVER_MODELS`](../../BUILDING.md#switch-between-models)
and choose one with `--model holo4`.

`--local` connects to a runtime started with `reactor run` on this machine and
needs no key.

## A browser window of its own

`--computer browser` opens a separate browser window with an empty profile and
works only in that. It needs no desktop permission and cannot see your other
windows or your signed-in sites:

```sh
uv run --extra browser python main.py --computer browser --channel chrome \
  --url https://www.openstreetmap.org "Get driving directions from the Ferry Building, San Francisco to Stanford University"
```

`--channel chrome` uses the Chrome you have. Without it, install Playwright's
own browser first with `uv run --extra browser playwright install chromium`.
It never types in a password field. Some sites turn automated browsers away;
Google Flights showed no results when we tried it.

## Experimental desktop control

Use a separate test account with no private documents or credentials open.
The client sends the monitor image to the model, including the terminal if
visible. It does not hide sensitive windows. With `--voice`, audio also goes
to the configured transcription service, and the deployment needs
[a speech key](../../README.md#talk-to-it). Leave voice off unless needed.

```sh
uv run --extra desktop python main.py --computer desktop "Click the red square"
uv run --extra desktop --extra voice python main.py --computer desktop --voice
```

On macOS the terminal needs the Screen Recording and Accessibility permissions
(and Microphone for `--voice`). The client checks macOS Accessibility for a
focused control and refuses known secure fields and common terminal apps.
These checks depend on what apps report. On Linux and Windows the built-in
probe cannot verify focus, so keyboard actions and chunks needing confirmation
are refused. Pointer actions that need no confirmation can still run. This client does not
read the real names of controls: it knows a send button only when the pilot
says so in the click's `label`. FlashCUA rarely does, so prefer the Mac app
for anything that can send, delete or buy. A custom
desktop integration can supply a trusted `LocalComputer(focus=...)` probe.
It must return a `Focus` with a stable control identity and editable status,
or `None` for secure, unknown or unsafe targets.

`--confirm ask` prompts for a one-time code in an interactive terminal.
With voice enabled you can also answer aloud. A change of focus to the
terminal can interrupt an approved action, so use a separate terminal
session or the native app. `--confirm no` denies every flagged chunk,
including spoken approvals. `--confirm yes` automatically approves
flagged chunks and should be used only on an isolated test machine.

## Drive something else

Implement the five methods of `Computer` (`grab`, `act`, `disturbed`,
`context`, `release`) for a virtual machine, a browser, or a remote desktop,
and pass it to `BlueDiverClient`.

## Test

```sh
uv run pytest -q
```
