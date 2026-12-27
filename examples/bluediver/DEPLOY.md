# Deploy BlueDiver on Reactor

Use this guide when the user wants a hosted model. The MacBook runs a
client. Reactor builds the model remotely, fetches the pinned weights and
runs inference on a GPU. No local GPU or Docker installation is needed.
Start with typed instructions. Voice is optional and needs [a speech key of its own](README.md#talk-to-it).

Run the commands in order from the `examples/bluediver` folder in one Bash or zsh
session. If your agent opens a new shell per command, carry forward the
project name, temporary directory and weight reference. Supply secrets
through the user's approved environment, never through chat, command
arguments, logs or the source tree. Stop and resolve any failed step before
using its outputs. Once GPU startup is attempted, always run the cleanup
checks below, including after a timeout, cancellation or failed test.

## 1. Prepare the machine and account

1. Clone the repository or extract the source archive. If access fails,
   ask for access or the archive. Keep the whole directory together.
2. Check for `uv` and `reactor` with `command -v`. Use the user's package
   manager or the official [uv installer](https://docs.astral.sh/uv/getting-started/installation/)
   and [Reactor installer](https://docs.reactor.inc/deploy/platform/installation)
   for missing tools. The macOS and Linux commands below install them.
   Run only the lines needed. Respect local installation policies.
3. Run the [local client checks](AGENTS.md#local-checks) before allocating
   capacity. For a real Mac task, build the app and arrange desktop access
   before starting the GPU.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://reactor.inc/install | bash
export PATH="$HOME/.local/bin:$PATH"
uv --version
reactor version
```

The user needs a [Reactor account with Serve access and GPU allocation](https://docs.reactor.inc/deploy/development/quickstart).
Serve is in early access, and signing in does not grant either. The user can
[request access](https://www.reactor.inc/product/serve#access) or email
team@reactor.inc with the account name from `reactor whoami`, asking for Serve access
and one B200. If a deploy is refused with 402, 403, 409 or 429, stop retrying and
[check what is missing](https://www.reactor.inc/agents/serve/access).

Check `reactor whoami` first. If signed out, run `reactor auth login` or
`reactor auth login --no-browser` over SSH. Have the user complete sign-in
and check the matching code in their browser. Recheck the account slug and
server. Never silently replace a working login.

**Check which account the clients will use.** Browser sign-in can leave
the CLI credential in macOS Keychain. Both BlueDiver clients read
`REACTOR_API_KEY` from their environment. An existing environment key also
overrides the CLI login. If the account looks wrong, compare `reactor whoami`
with `env -u REACTOR_API_KEY reactor whoami`. The second command ignores the
key for that check only. See [Reactor authentication](https://docs.reactor.inc/deploy/platform/authentication).

Have the user supply a key for the intended account through a secret manager
or the [hidden terminal prompt](BUILDING.md#first-task). They can create a key
in the [Reactor dashboard](https://reactor.inc/). Run the checks below in
the same environment as the client. An export in another terminal cannot
update an already running agent.

```sh
reactor whoami
reactor project list
```

If the account is wrong, stop and correct the credential before choosing a
project. Check deployment permission before creating or changing anything.
Reusing a ready deployment requires no extra GPU quota.

## 2. Choose a model and a dedicated project

BlueDiver serves one of two pilots. Each is its own deployment, on one B200,
and both answer the same clients.

| Pilot | Use it for | Stage it with |
| --- | --- | --- |
| **FlashCUA** (the default) | The fastest steps | `scripts/stage-flashcua.sh "$BLUEDIVER_MODEL"` |
| **Holo4** | Reasoning before it acts, and a simpler image | `scripts/stage-holo4.sh "$BLUEDIVER_MODEL"` |

Deploy one, or both in two projects and [switch between them](BUILDING.md#switch-between-models).

Replace `your-org` with the account slug from `reactor whoami`. Use a new
project name if needed. Check that the owner matches the signed-in
account and the name is valid before continuing. Never use the placeholder.
Use the same name throughout.

```sh
export BLUEDIVER_MODEL=your-org/bluediver-flashcua
```

- **Existing project** — Run `reactor project show "$BLUEDIVER_MODEL"` and
  `reactor status production -p "$BLUEDIVER_MODEL"`. If it is the user's
  intended, ready BlueDiver deployment, skip to step 5. If stopped, verify
  the image and GPU with `reactor environment show production -p "$BLUEDIVER_MODEL"`
  before considering step 4. Leave shared or unfamiliar projects unchanged.
  If the expected project is missing, verify the key's organization and
  permissions before creating anything. A network error cannot confirm that
  a name is free.
- **New project** — When the user has authorized creation in this account,
  run the command below once. It creates the production environment too.
  If the name is taken, inspect it or choose another authorized name.

```sh
reactor project create "$BLUEDIVER_MODEL"
```

## 3. Build with zero running instances

For a new project, stage only the runtime files in a private temporary
directory. The script copies them, names the project in the manifest as the
CLI requires, and prints the folder. It leaves the checkout unchanged and
uploads nothing. Check the staged files before uploading. Never copy a local
environment, keys or unrelated files. For Holo4, use `stage-holo4.sh`.

```sh
stage=$(scripts/stage-flashcua.sh "$BLUEDIVER_MODEL") || exit 1
weights=$(awk '/^  weights_path: / {print $2}' "$stage/reactor.yaml")
(cd "$stage" && reactor validate)
(cd "$stage" && reactor deploy production -p "$BLUEDIVER_MODEL" \
  --weights "$weights" --gpu NVIDIA_B200 --desired 0 --dry-run)
```

Verify the project, pinned `hf://` reference, GPU type and zero requested
instances against the command and plan. The plan may omit unchanged fields.
A dry run does not build anything. With permission to upload
and build the source, run the actual deployment. Do not promise a free
build or free storage. Allow time for the remote build, even if logs pause.

```sh
(cd "$stage" && reactor deploy production -p "$BLUEDIVER_MODEL" \
  --weights "$weights" --gpu NVIDIA_B200 --desired 0)
reactor status production -p "$BLUEDIVER_MODEL"
```

Record the revision and image. Expect `stopped` with the new image.
If interrupted, check status before retrying. For an explicitly requested
voice deployment, follow [the voice setup](README.md#talk-to-it) before
starting the GPU. Never use the speech provider key as a Reactor credential.

## 4. Start one GPU only with authorization

Check available B200 capacity and quota before starting a stopped model.

```sh
reactor gpu list
reactor quota list
```

If capacity or quota is missing, explain the blocker and how to resolve
it. Don't silently change accounts or GPU types.

Tell the user which project will use one NVIDIA B200, that GPU time can
incur charges, and how long you plan to keep it running. Agree on the
test and shutdown point before starting. If they requested approval
immediately before spending, ask now. Avoid starting capacity while
waiting for a key or desktop permission.

Record the initial stopped state. Submit the scale request and record the
new revision before waiting. Monitor the agreed time limit separately.
Shorten the wait to fit that limit. A CLI timeout does not turn the GPU off.

```sh
reactor scale production -p "$BLUEDIVER_MODEL" --desired 1 --no-wait
reactor status production -p "$BLUEDIVER_MODEL" --wait-for ready --timeout 15m
```

Check the actual output for the expected revision, image, **ready** status
and one ready instance. A stopped deployment also satisfies the CLI's
`--wait-for ready`. For slow or failed starts, inspect
`reactor environment instances production -p "$BLUEDIVER_MODEL"` and
`reactor logs production -p "$BLUEDIVER_MODEL" --since 15m` privately.
If startup fails, proceed to cleanup before troubleshooting further.

## 5. Test the client

In the client shell, check the exported project and key without printing
the key. Use the [hosted simulated screen test](AGENTS.md#simulated-screen).
Require two recorded hits. A successful build or a model saying it clicked
is insufficient. For failed authentication check the key, account, server
and access to the project. For zero hits check the session and client logs.
Do not escalate a failed test to a real desktop.

For a requested desktop task follow the [screen sharing precautions](AGENTS.md#before-using-a-real-screen)
and [Mac panel instructions](AGENTS.md#mac-panel). End the session even on
failure. Otherwise proceed directly to shutdown.

## 6. Restore capacity and report

Always inspect status after a scale request, even if the request timed out.
For dedicated capacity you started from zero, confirm the revision is yours
and no other user has taken it over. If ownership changed, alert the user
immediately with the current state. Do not stop a shared deployment or one
that was already running.

```sh
reactor status production -p "$BLUEDIVER_MODEL"
```

When the dedicated test is over or its approved limit is reached, run the following commands.

```sh
reactor scale production -p "$BLUEDIVER_MODEL" --desired 0 --no-wait
reactor status production -p "$BLUEDIVER_MODEL" --wait-for stopped --timeout 10m
reactor environment instances production -p "$BLUEDIVER_MODEL"
```

Verify `stopped` and no remaining instances, including superseded revisions.
If shutdown cannot be verified, warn that charges may continue and give the
exact project and recovery command. Keep the project for reuse. Remove only
your own temporary staging files. Clear any temporary key after the final
CLI check so shutdown uses the same identity. Report the project, revision,
test result, desktop actions if any, and final GPU state. Never report the key.
