# Examples

Complete applications and demos built on hosted Reactor models. Every example
is a top-level, self-contained project with its own setup, controls, and
customization guide.

Looking for the one reference frontend per API model — the templates
`npx create-reactor-app` scaffolds from? Those live beside that CLI, in
[reactor-team/create-reactor-app](https://github.com/reactor-team/create-reactor-app/tree/main/examples).

- [`bluediver`](./bluediver): your own computer-use agent. It watches a live video
  of the screen, then clicks and types to do what you ask, typed or out loud. The
  model, which you deploy on Reactor Serve, a Python client, a Mac app and the
  benchmarks are in one folder.
- [`sensenova-live`](./sensenova-live): ask a video a question and get back one of
  your own answers. Replays what SenseNova Decision 4B said, with no GPU or key, and
  connects your camera to your own private deployment of it.
- [`world-model-arcade`](./world-model-arcade): a navigable 3D arcade that turns
  LingBot World 2 into seven controller-first games with shared input and HUD
  systems.
- [`fast-h3-streaming-app`](./fast-h3-streaming-app): an endlessly directed
  FastH3 cooking show with native audio, clip-ID continuity, live prompt
  steering, and persistent text-driven props.
- [`storyboard-previs`](./storyboard-previs): a storyboard that generates
  itself with FastH3 Omni — reference-pinned cast, lip-synced dialogue, a whole
  sequence through the model's playout queue, and "what happens next"
  continuation from the last frame.
- [`wikitv`](./wikitv): browse Wikipedia, press Watch, and the page
  folds into a TV that plays the article as a live Pika H3 Flex episode. A
  Cloudflare Worker proxies the real Wikipedia pages; an LLM plans the chapters
  while the first ones are already on air. See the
  [Pika H3 Flex prompt guide](https://docs.reactor.inc/model-api-reference/pika-h3-flex/prompt-guide)
  for how to write dialogue and continue a scene across clips.
- [`talking-avatar`](./talking-avatar): a voice agent with a face. A LiveKit voice agent on
  OpenAI Realtime speaks through AURA, a real-time talking avatar on one B200, with
  LiveAvatar as an alternative model, and the agent, the page and a setup skill in
  one folder.
