# Pi0.5 LIBERO port

The source is the public [OpenPI inference policy][policy] at
`215abfb217dbac7d5f1273282331b9b1866c0479`, with the official
`pi05_libero` JAX checkpoint. The port calls `create_trained_policy()` and
`infer()` from that revision, preserving OpenPI's image resize and padding,
normalization, sampling, and output transforms.

- `pi05_libero.py` collects a complete LIBERO observation per Reactor step.
  It drains both camera tracks and consumes the per-step prompt and
  proprioception. Incomplete observations never reach inference.
- `pi05_libero_model.py` owns the plain input and result types and starts
  the OpenPI worker. The application emits the returned action chunk.
- `upstream_backend.py` and `worker.py` bridge two Python environments using
  a private socket. The Runtime uses NumPy 2 on Python 3.12. OpenPI runs on
  Python 3.11 with its locked NumPy 1 and JAX dependencies.
- The prepared weight set holds the complete Orbax checkpoint, LIBERO
  normalization statistics, and PaliGemma tokenizer. Startup copies the
  tokenizer to OpenPI's writable cache and uses the mounted checkpoint
  directly. The assets are resolved without network access.
- The client sends the simulator's two RGB views in policy orientation.
  Outputs are ten seven-value LIBERO action rows. The port keeps no prior
  observation or control context.

Run the offline model contract and weight preparation tests without the
checkpoint or a GPU:

```sh
python -m reactor_runtime.schema --path . --out /tmp/pi05-libero-schema.json
PYTHONPATH=. python -m pytest tests/ -q
```

A Linux x86-64 B200 smoke run reused the pinned OpenPI checkout and its
installed environment. The Python SDK sent a synthetic observation through
Reactor Runtime 3.11.10 and received a finite `(10, 7)` action chunk from
the official checkpoint.

[policy]: https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy_config.py
