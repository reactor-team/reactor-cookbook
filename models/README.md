# Models

Models you serve on Reactor. Every folder here is a `reactor` workspace: a
`reactor.yaml` naming the model, its resources, and its image build; plus an
adapter built on the
[Reactor Runtime](https://github.com/reactor-team/reactor-runtime).
`reactor build` and `reactor run` serve any of them on your own machine, and
[Build your own model](https://docs.reactor.inc/deploy/overview) explains the
workspace shape they follow.

## Deploy on Reactor Serve

From the model folder, set `model.name` in `reactor.yaml` to your
account-qualified name, such as `your-org/my-model`. Sign in with
`reactor auth login` and confirm the account with `reactor whoami`.
Select a supported GPU and a region where your account has capacity.

```sh
export REACTOR_PROJECTS_ENABLED=1
reactor deploy production --desired 1 --gpu NVIDIA_B200x1 --require-regions "$REGION" \
  --weights "$WEIGHTS"
```

Set `REGION` to your allocated region and use the GPU configuration in the
model README. Set `WEIGHTS` to the model's pinned `hf://` reference or the
folder produced by its `prepare_weights.py`. Deploy builds the image on
Reactor and attaches the weight set before starting the model.

When `reactor status production` reports a ready instance, open the
[Reactor Sandbox](https://reactor-sandbox.vercel.app/) on **Production**.
Use an API key for your account, select the same model name, and send the
starting commands from the model README. To release the GPU after the
test, run `reactor scale production --desired 0`.
See [Deploy & Update](https://docs.reactor.inc/deploy/platform/deploy).

## Layout

An example folder is self-contained. Whatever it needs stays inside it —
configuration, pinned upstream revisions, and any client written to demonstrate
it — so the model and the code that exercises it are read, changed, and copied
together.

Name a folder for the model it serves, and give it a README covering:

- What it does and when you'd reach for it
- Prerequisites (versions, credentials, GPU, environment)
- How to run it
- Notes on anything surprising in the code

Nothing lives directly in this folder besides this file — every model gets its
own subfolder. Complete applications and demos using hosted models belong in
[`examples/`](../examples); robotics integrations belong in
[`robotics/`](../robotics).
