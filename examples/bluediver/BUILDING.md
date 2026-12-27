# Build BlueDiver from source

If an AI agent is doing the setup, point it to [AGENTS.md](AGENTS.md).

BlueDiver is an experimental Apache-2.0 source release. Choose the Mac app or
the Python client. Both talk to a separate model on Reactor. You can build
and test the clients without a GPU, API key, microphone or desktop permissions.
The first build needs internet access to download dependencies.

Clone the cookbook. Start each section in the `examples/bluediver` folder. Keep `shared/` beside `clients/` so both clients can
load the confirmation rules.

```sh
git clone https://github.com/reactor-team/reactor-cookbook.git
cd reactor-cookbook/examples/bluediver
```

## Mac app

Use macOS 14 or later with Swift 6 or later. Install the Command Line Tools
with `xcode-select --install` if necessary. Full Xcode also works. The Swift
package manager downloads the pinned Reactor SDK and its native framework.

```sh
cd clients/macos
swift --version
scripts/test.sh
BLUEDIVER_SIGN_IDENTITY=- scripts/build.sh
```

The result is `clients/macos/build/BlueDiver.app`. The script signs it locally
and checks the signature. No Apple developer account is required. Quit
BlueDiver before rebuilding. If macOS remembers an older copy, remove that
entry from each permission list and add the new build. With an Apple
Development certificate installed, omit `BLUEDIVER_SIGN_IDENTITY=-` to use it.

## Python client

Install [uv](https://docs.astral.sh/uv/) and use the included lockfile.
This runs the client and simulated desktop tests with Python 3.12.

```sh
cd clients/python
uv run --locked --python 3.12 --extra bench --extra browser pytest -q tests ../../bench/screens/tests ../../bench/timing/tests ../../bench/voice/tests ../../bench/browser/tests
```

## Model checks

With uv installed, run the following from the `examples/bluediver` folder. The script
creates a temporary environment, checks the runtime schema and runs the
model tests without downloading the weights.

```sh
scripts/test-model.sh
```

## First task

Use a running BlueDiver deployment you trust. To host your own, follow the
[Reactor deployment guide](DEPLOY.md). GPU time can incur charges. Speech
is optional and needs [its own key](README.md#talk-to-it). Typed instructions do not.

Both clients need a key for the organization that owns the hosted model.
They don't read the CLI login from macOS Keychain. Use a secret manager
or open a fresh zsh tab in macOS Terminal, replace `your-org/bluediver-flashcua` with
the deployment name and enter the key at the hidden prompt. Never paste
the key into chat.

```zsh
export BLUEDIVER_MODEL=your-org/bluediver-flashcua
read -rs 'REACTOR_API_KEY?Reactor API key: ' && export REACTOR_API_KEY
echo
```

If you have the Reactor CLI, check `reactor whoami` and
`reactor project show "$BLUEDIVER_MODEL"` in that tab. If the account or
project is wrong, [check the credential](DEPLOY.md#1-prepare-the-machine-and-account)
before continuing. Keep this tab for the client and any GPU shutdown.

Try one of these commands in the same shell. Each sends a simulated screen
to the model. Neither controls your computer.

```sh
(cd clients/macos && swift run --disable-keychain BlueDiver --rehearse --hosted "Click the red square")
(cd clients/python && uv run --locked --python 3.12 python main.py "Click the red square")
```

For a local GPU runtime on the same machine, omit the environment setup.
Remove `--hosted` from the Mac rehearsal or add `--local` after `main.py`.
After your last hosted task and any GPU shutdown, run `unset REACTOR_API_KEY`
in the temporary tab.

## Switch between models

With more than one deployment, list them in `BLUEDIVER_MODELS` by a short
name. The first is the default. The list takes the place of `BLUEDIVER_MODEL`.

```sh
export BLUEDIVER_MODELS=flashcua=your-org/bluediver-flashcua,holo4=your-org/bluediver-holo4
```

The Mac panel then shows a menu of the names, and remembers your choice.
Choosing another model ends an open session. The next instruction starts one
with the new model. The Python client takes the short name:

```sh
(cd clients/python && uv run --locked --python 3.12 python main.py --model holo4 "Click the red square")
```

A deployment that is stopped still appears in the menu. Start it first.

## Use the real Mac desktop

Close sensitive windows and use a disposable document. The model receives
the main display while the session is open and can operate the mouse and
keyboard. It can make mistakes and miss actions requiring confirmation.
Leave the microphone button off for a typed task. If enabled, speech may be sent to the
configured transcription service.

```sh
(cd clients/macos && swift scripts/run.swift)
```

On launch the desktop app requests missing Screen Recording access and
checks that macOS can list the main display before enabling **Start**.
This check sends no screen data to Reactor. If macOS already denied access,
use System Settings and click **Check again** or relaunch the app.

Click **Allow…** beside each missing permission, then drag BlueDiver from the
card beside System Settings into the list. Wait for **Ready to connect**
and check the deployment or model name beside the status.
If macOS asks you to restart or you change the model or key, choose
**Quit BlueDiver** from the menu bar. Repeat the launcher command in the
configured tab. Opening the app in Finder won't pass these variables.

Open an empty TextEdit document on the main display. In BlueDiver’s
**What should I do?** field, enter “Type BlueDiver test in the blank TextEdit
document without saving.” Press **Start** or Return. Check the document
yourself. Use **Send** for a follow-up. **Stop** interrupts a task. **End session** stops
sharing the screen. Closing the panel alone does not end a session.

See the [Mac client](clients/macos/README.md) for permission troubleshooting
and the [Python client](clients/python/README.md) for experimental desktop
control. If you started a dedicated GPU, [shut it down and verify the
result](DEPLOY.md#6-restore-capacity-and-report) even if the test failed.
