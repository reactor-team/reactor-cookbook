# Wikivideo

Browse Wikipedia. Press **▶ Watch**. The page folds itself into a TV, and the
article plays as a live TV episode that is made while you watch it.

The video is generated in real time by [Pika H3 Flex](https://reactor.inc) on
[Reactor](https://reactor.inc). A cheap LLM reads the article and plans it as a
short show. The app sends the first chapter to the model at once, and the model
films the later chapters while the first ones play.

![An episode about the octopus, with the chapter guide on the right](./public/screenshot.jpg)

## What it does

- **It is Wikipedia.** The app opens the real Wikipedia page, with Wikipedia's
  own layout and styles, on your domain. `/wiki/Octopus` here is
  `/wiki/Octopus` on Wikipedia, so you can swap the domain on any article URL.
  Links, search, Special:Random and other languages (`?lang=fr`) stay in the
  app. Phones get Wikipedia's mobile layout.
- **Press Watch.** A highlighter beam reads down the page. Then the page shrinks
  into a TV screen and the episode starts. The guide on the right shows each
  chapter as it is written, filmed and aired.
- **Read along.** The TV moves to a corner, and the page scrolls to the section
  that is on air.
- **Turn it off.** The TV switches off like an old CRT, and the page grows back
  to the section you were watching.
- **Show styles.** Nature documentary, breaking news, 3am infomercial, kids' TV,
  movie trailer or history reenactment. Serious topics (wars, disasters, victims,
  illness) are always made as a respectful documentary, whatever style you pick.
- **First visit.** A short welcome points at the Watch button. The **?** button
  shows it again.
- **Remix.** A small button in the bar copies a prompt for your coding agent,
  deploys your own copy to Cloudflare, or opens the code.

![The Octopus article with the Wikivideo bar on top](./public/screenshot-page.jpg)

## Make your own

Wikivideo is made to be copied. Turn it into a news channel for your docs, a
cooking show for recipes, or a trailer for every movie page.

- **With a coding agent** (Claude Code, Cursor, Codex…): give it this, then say
  what you want to change.

  ```text
  Copy https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikivideo
  with `npx degit reactor-team/reactor-cookbook/examples/wikivideo my-wikivideo`,
  then follow the "Fork and deploy" playbook in its AGENTS.md. Ask me before deploying.
  ```

  The app's **Remix** button copies the same prompt. [AGENTS.md](./AGENTS.md) has
  the step-by-step playbook, and [docs/EPISODES.md](./docs/EPISODES.md) explains
  how the AI prepares each episode.

- **In one click:** [![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikivideo)
  copies the code into your GitHub and deploys it to your Cloudflare account. It
  asks for your Reactor API key.

- **By hand:**

  ```bash
  npx degit reactor-team/reactor-cookbook/examples/wikivideo my-wikivideo
  ```

  Then follow [Start the app](#start-the-app). The settings a fork changes first
  (name, links, pacing) are in [`src/shared/config.ts`](./src/shared/config.ts).

## Before you start

You need:

- Node.js 22 or later. With [mise](https://mise.jdx.dev), `mise install` gets the
  right version.
- A browser with WebRTC. Current Chrome, Edge, Firefox and Safari work.
- A Reactor API key. Make one on [reactor.inc](https://reactor.inc), under
  **API Keys**.
- A Cloudflare account. Local development calls Workers AI on it, so log in
  once with `npx wrangler login`.
- For a fast start: AI Gateway credits on your Cloudflare account, or a Google AI
  Studio key stored in AI Gateway. The planner and the director call Gemini 2.5
  Flash Lite through [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/),
  over the Worker's AI binding, so the app holds no LLM key. Without credits or a
  stored key, the app falls back to Workers AI: it still works, but planning
  takes 20 to 30 seconds instead of 3 to 5. See [Change the LLM](#change-the-llm).

## Start the app

1. Go to the example folder.

   ```bash
   cd examples/wikivideo
   ```

2. Make the local secrets file and put your keys in it.

   ```bash
   cp .dev.vars.example .dev.vars
   ```

3. Install the packages and start the app.

   ```bash
   npm install
   npm run dev
   ```

   With mise: `mise run install` and `mise run dev`.

4. Open <http://localhost:5173>. The app opens on Wikipedia's Main Page. Press
   **Watch today's featured article**, or open any article and press **Watch
   this article**.

5. Optional: check everything without a browser. In another terminal:

   ```bash
   npm run smoke
   ```

   It checks the proxy, the session token, the planner and the director, and
   tells you if the planner is on the slow fallback.

The app runs as a Cloudflare Worker. `npm run dev` runs the Worker in workerd,
Cloudflare's runtime, on your machine, so local behavior matches production.

## Deploy to Cloudflare

1. Log in to Cloudflare, or set `CLOUDFLARE_API_TOKEN`. If your login has more
   than one account, set `CLOUDFLARE_ACCOUNT_ID` to the one to deploy to.

   ```bash
   npx wrangler login
   ```

2. Add the two keys as Worker secrets.

   ```bash
   npx wrangler secret put REACTOR_API_KEY
   ```

   For Gemini, load AI Gateway credits in the Cloudflare dashboard (AI → AI
   Gateway), or add a Google AI Studio key to the gateway as a stored provider
   key. Neither needs a redeploy.

3. Build and deploy, then check the deployed app.

   ```bash
   npm run deploy
   npm run smoke -- https://wikivideo.<your-subdomain>.workers.dev
   ```

Wrangler prints the address of the Worker, on `workers.dev`. To use your own
domain, add a route or custom domain in `wrangler.jsonc`.

Before you deploy for other people, set `APP.userAgent` in
`src/shared/config.ts` so that it names your site. Wikimedia asks every client to
identify itself. Set `APP.sourceUrl` to your fork, so the app's **Remix** button
points to your code.

### Test on your phone

`npm run tailnet` builds the app and serves it to your own devices over
[Tailscale](https://tailscale.com) (your tailnet only, not the public internet),
at `https://<machine>.<tailnet>.ts.net:8450`. `npm run tailnet:stop` stops it.

## Environment variables

| Name | Where | What it does |
| --- | --- | --- |
| `REACTOR_API_KEY` | secret | Exchanged in the Worker for a 30-minute token that can open one Pika H3 Flex session. It never goes to the browser. |
| `PLAN_MODEL` | `wrangler.jsonc` | The planner's model. Default `google/gemini-2.5-flash-lite`, through Cloudflare AI Gateway. A model that starts with `@cf/` runs on Workers AI. |
| `DIRECTOR_MODEL` | `wrangler.jsonc` | The director's model. Same default and rule. |
| `AI` | `wrangler.jsonc` | The AI binding: Cloudflare AI Gateway, Workers AI, and the fallback. |
| `AI_GATEWAY_ID` | var | Optional. A named gateway; default is the account's `default` gateway. |
| `AI_GATEWAY_API_KEY` | secret | Optional. Sends the same model ids through Vercel AI Gateway instead. |
| `TOKEN_LIMIT` | `wrangler.jsonc` | A rate limit: 6 session tokens per IP address per minute. |

Locally, secrets come from `.dev.vars`. In production, they are Worker secrets.

## How the app works

This is the overview. [docs/EPISODES.md](./docs/EPISODES.md) has every step of
the episode in detail: the data, the prompts, the timing, and how to adapt it.

### The page

`src/worker/wiki.ts` fetches the Wikipedia page and streams it through
Cloudflare's `HTMLRewriter`:

- It keeps Wikipedia's HTML and stylesheets. Phones get the mobile skin
  (`useskin=minerva`). The footer link **Desktop view** or **Mobile view**
  changes this and is remembered in a cookie.
- `/wiki/` links stay relative, so they come back to the app. Pictures,
  stylesheets, and the edit and history links point to Wikipedia.
- It removes MediaWiki's JavaScript, so nothing on the page fights with the app.
- It replaces Wikipedia's logo, account menu, donate links and footer logos.
  Wikipedia's name and marks belong to the Wikimedia Foundation.
- It adds the client (`src/client/`) and a small JSON block that tells the client
  which article this is and whether it can be watched.

### The plan

`/api/plan` (in `src/worker/api.ts`) fetches the article text by section and the
article's pictures with their captions. Then:

1. A short LLM call, with a keyword check before it, decides if the topic is
   serious. If it is, the show style is ignored, and the planner's prompt has
   no comedy instructions at all.
2. The planner writes 6 to 9 chapters: a show name, a host with a fixed look
   and voice (the "bible"), and for each chapter one visual beat, one true fact
   to say out loud, an article photo to use (or none), and whether the chapter
   starts with a hard cut.

The prompts are in `src/shared/show.ts`.

### The clips

`/api/director` turns one chapter into fields (subject, shot, delivery,
soundscape, music). `assemblePrompt()` in `src/shared/show.ts` builds the model's
prompt from them, in the format of the
[Pika H3 Flex prompt guide](https://github.com/Pika-Labs/Pika-H3-Flex/blob/main/docs/prompt-guidance.md),
and puts the plan's spoken line in word for word, so the facts do not change.

`src/client/Episode.tsx` runs the episode:

- It connects to `reactor/pika-h3-flex` with a token from `/api/token`, turns
  on autoplay, and keeps the last frame on screen between clips.
- It keeps two clips queued ahead of the one on air. It writes the next
  chapter's prompt while earlier clips are built.
- A chapter with a hard cut starts a new clip. If the chapter has a photo, the
  photo goes in as a reference picture (through `/api/image`, which only fetches
  from Wikimedia). A chapter that continues the same shot uses a latent
  continuation of the previous clip, so motion and sound carry across.
- The model plays the clips one after the other over WebRTC. The app does not
  splice video in the browser.

Each 10-second clip takes about 7 to 8 seconds to build, so the episode plays
without gaps. The first picture comes 11 to 14 seconds after you press Watch.

### The transition

`src/client/transitions.ts` animates the real page. While the episode is
planned, a highlighter beam reads down the page. Then the page is frozen and
shrunk into the TV's screen rectangle with the Web Animations API
(`transform` and `clip-path`), and flashes out like a channel change. Closing
the TV does the same in reverse.

## Files

| Path | What it is |
| --- | --- |
| `src/shared/config.ts` | The settings a fork changes first: name, links, pacing. |
| `docs/EPISODES.md` | How the AI prepares an episode, step by step. |
| `AGENTS.md` | The playbook for coding agents: fork, deploy, where to change what. |
| `scripts/smoke.mjs` | `npm run smoke`: checks a running copy end to end. |
| `public/llms.txt` | Tells agents that visit the site what it is and how to fork it. |
| `src/worker/index.ts` | The Worker's routes. |
| `src/worker/wiki.ts` | The Wikipedia proxy and page rewrites. |
| `src/worker/api.ts` | Token, plan, director and image routes. |
| `src/worker/article.ts` | Fetches the article text and pictures for the planner. |
| `src/worker/llm.ts` | Picks the LLM. |
| `src/shared/show.ts` | Show styles, the planner and director prompts, the prompt assembly. |
| `src/client/App.tsx` | The bar, the Watch button and the flow between modes. |
| `src/client/Episode.tsx` | The episode loop, the TV and the guide. |
| `src/client/transitions.ts` | The page-to-TV animations and the section highlight. |
| `src/client/Intro.tsx` | The first-visit welcome. |
| `src/client/Remix.tsx` | The Remix button and panel: agent prompt, deploy, code. |
| `src/client/client.css` | All styles of the client. They are prefixed `wv-`. |
| `tonight.html`, `src/landing/` | A small listings page at `/tonight`. |
| `wrangler.jsonc` | The Worker's configuration. |

## Change the app

### Change the show styles

The styles are `VIBES` in `src/shared/show.ts`. Each one is a label, an emoji,
and a sentence that tells the planner what kind of show to make.

### Change the LLM

`src/worker/llm.ts` returns the model for the planner and the director:

- A model id that starts with `@cf/` runs on Workers AI, for example
  `@cf/openai/gpt-oss-20b`. Set it as `PLAN_MODEL` or `DIRECTOR_MODEL` in
  `wrangler.jsonc`.
- A `google/…` id, such as the default `google/gemini-2.5-flash-lite`, goes
  through Cloudflare AI Gateway over the AI binding. It is paid with the
  account's AI Gateway credits, or with a Google key stored in the gateway.
  Other providers need their plugin added in `llm()`.
- With `AI_GATEWAY_API_KEY` set, the same ids go through Vercel AI Gateway.
- If a gateway call fails (for example "Payment Required" with no credits), that
  call is retried on `WORKERS_AI_FALLBACK` (`@cf/openai/gpt-oss-20b`). The Worker
  log shows a line that starts with `llm:` each time.

To compare models locally, send `"model"` in the body of `/api/plan` or
`/api/director`. This works only in `npm run dev`.

To use a provider directly, return that provider's model from the
[AI SDK](https://ai-sdk.dev) instead, for example
`createOpenAI({ apiKey })("gpt-5-mini")`, and add its key as a secret.

What we measured for the planner: Gemini 2.5 Flash Lite through Cloudflare AI
Gateway 3 to 9 s; gpt-oss-20b on Workers AI 17 to 39 s; Llama 4 Scout 26 s; GLM
4.7 Flash and Gemma 4 37 to 66 s, and they did not always return a valid plan.
See [docs/EPISODES.md](./docs/EPISODES.md#timing) for every step.

### Change the pacing

`EPISODE.clipsAhead` (default 2) and `EPISODE.clipSeconds` (default 10) are in
`src/shared/config.ts`. If your clips take longer to build than they play, queue
more clips ahead.

## Problems

- **The page loads but Watch fails at once.** Check that `REACTOR_API_KEY` is
  set. The bar shows the reason.
- **Watch fails after "Pitching the episode".** The planner could not reach any
  LLM. Check that Workers AI is available on your Cloudflare account.
- **The first picture takes a minute.** The app is on the Workers AI fallback.
  `npx wrangler tail` shows `llm: … failed` with the reason. "Payment Required"
  means AI Gateway has no credits: load credits, or store a Google key in the
  gateway.
- **No sound on iPhone.** Sound starts with your tap on Watch. If the episode
  started on its own (from a link with `?watch=1`), press **Tap for sound**.
- **The picture freezes between chapters.** The next clip is still being built.
  The TV shows "Rolling the next reel…" until it is ready.
- **Some Wikipedia features do not work.** Search suggestions, link previews and
  the collapsible contents need MediaWiki's JavaScript, which the app removes.

## Credits

Wikivideo is an example of the [Reactor Cookbook](../../README.md). The video
model is [Pika H3 Flex](https://github.com/Pika-Labs/Pika-H3-Flex) by Pika
Labs, served on Reactor. The continuity rules of the director are adapted from
[DreamVerse Harness](https://github.com/fastvideo-project/dreamverse-harness)
(MIT, see [NOTICE](./NOTICE)).

Article text and pictures come from Wikipedia at run time and are available
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
screenshots show Wikipedia's [Octopus](https://en.wikipedia.org/wiki/Octopus)
article (CC BY-SA 4.0); the video frames in them are generated.
Wikivideo is not affiliated with the Wikimedia Foundation.
