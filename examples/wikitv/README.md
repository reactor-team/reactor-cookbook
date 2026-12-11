# WikiTV

Browse Wikipedia. Press **▶ Watch**. The page folds into a TV and the article
plays as a short TV episode, generated live while you watch.

Two quick AI steps prepare the episode. A **planner** reads the article and
splits it into chapters, each with one true fact to say out loud. A **director**
then describes each chapter as a shot. [Pika H3 Flex](https://github.com/Pika-Labs/Pika-H3-Flex),
a real-time video model running on [Reactor](https://reactor.inc), films each
shot with sound. The first chapter plays about 12 seconds after you press Watch,
and the later chapters are filmed while the earlier ones play.

**Try it at [television.wiki](https://television.wiki).**

![An episode about the octopus, with the chapter guide on the right](./public/screenshot.jpg)

## What it does

- **It is Wikipedia.** The app shows the real Wikipedia page, with Wikipedia's
  own layout, on your domain. `/wiki/Octopus` here is `/wiki/Octopus` on
  Wikipedia, so you can swap the domain in any article link. Links, search and
  other languages (`?lang=fr`) stay in the app, and an article in another
  language gets an episode spoken in that language. Phones get Wikipedia's mobile
  layout.
- **Press Watch.** While the episode is planned, the page turns into an old TV
  tuning in a weak channel: light snow and wavering rows that clear as the
  tuner homes in, until it locks on. Then the page shrinks into a TV and the episode
  starts. A row of instant prints along the bottom shows the chapters as they
  are written, filmed and shown. Open a chapter to read the exact prompt its clip
  was filmed from in the control room. The control room starts closed; its
  "i" key swaps the chapters for the script, the log and the credits.
- **Upright on a phone.** A phone held upright asks the model for a 9:16
  picture (`setCanvas`), so the episode fills the screen, with the chapter
  prints three or so at a time in a row above the keys. Everything else gets
  16:9.
- **Read along.** The TV moves to a corner and the page follows the section on
  air.
- **Turn it off.** The TV switches off like an old CRT, and the page comes back
  at the section you were watching.
- **Download it.** When the episode ends, ⬇ saves it as a video file with a
  small WikiTV mark in the corner. The browser records it while it plays, so
  it is ready at once; nothing is uploaded.
- **What to watch next.** The end card lays out five prints, picked at random
  from a list of a hundred curious topics. Each starts that article's episode.
- **Share it.** The end card shows the link to the episode: whoever opens it
  gets the article filmed again for them. On a computer, 🔗 Copy link copies it.
  On a phone or tablet, 📤 Share opens the device's own share sheet (Messages,
  Instagram, TikTok, WhatsApp…), with the video attached where the browser can
  share files. Nothing is uploaded.
- **Show styles.** Nature documentary, breaking news, 3am infomercial, kids' TV,
  movie trailer, history reenactment, West Coast rap, Austrian bodybuilder, 80s
  glam rock, cooking show, sports commentary, film noir, telenovela or bedtime
  story. The TV shows the style and lets you switch it while you watch: the
  episode starts over in the new one. Serious topics (wars,
  disasters, victims, illness) always get a respectful documentary, whatever
  style you pick.
- **Remix.** A small button in the bar helps visitors make their own copy.

![The Octopus article with the WikiTV bar on top](./public/screenshot-page.jpg)

## Make your own

WikiTV is made to be copied: a news channel for your docs, a cooking show for
recipes, a trailer for every movie page.

- **With a coding agent** (Claude Code, Cursor, Codex…). Give it this prompt,
  then say what you want to change. The app's **Remix** button copies a similar
  one.

  ```text
  Copy https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikitv
  with `npx degit reactor-team/reactor-cookbook/examples/wikitv my-wikitv`,
  then follow the "Fork and deploy" steps in its AGENTS.md. Ask me before deploying.
  ```

- **In one click.** [![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikitv)
  copies the code into your GitHub account and deploys it to your Cloudflare
  account. It asks for your Reactor API key.

- **By hand.** Copy the folder, then follow [Run it](#run-it).

  ```bash
  npx degit reactor-team/reactor-cookbook/examples/wikitv my-wikitv
  ```

Start with [`src/shared/config.ts`](./src/shared/config.ts): it has the name,
the links and the pacing. [AGENTS.md](./AGENTS.md) lists where to change
everything else, and [docs/EPISODES.md](./docs/EPISODES.md) explains how an
episode is prepared.

## What you need

- Node.js 22 or later. With [mise](https://mise.jdx.dev), `mise install` sets it
  up.
- A Reactor API key. Make one on [reactor.inc](https://reactor.inc), under
  **API Keys**.
- A Cloudflare account. The app runs as a Cloudflare Worker, and every language
  model runs on your account through its AI binding, so the app needs no LLM
  key. The planner and the script editor use DeepSeek V4.1 Flash on Workers AI,
  and an episode is planned in about 23 to 32 seconds.
- AI Gateway credits on that account, for the director and the picture checks.
  With credits, they use Gemini through
  [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/); a
  Google AI Studio key stored in the gateway works instead. Without either,
  they use a model on Workers AI: it still works, but the shots are plainer and
  a chapter sometimes has to be improvised.

## Run it

```bash
cp .dev.vars.example .dev.vars   # then put your Reactor API key in .dev.vars
npm install
npx wrangler login               # once; local runs use your account's AI
npm run dev
```

Open <http://localhost:5173>. The app starts on Wikipedia's Main Page: press
**Watch today's featured article**, or open any article and press **Watch this
article**.

`npm run dev` runs the Worker in workerd, Cloudflare's runtime, so it behaves
locally as it does once deployed.

To check everything without a browser, run `npm run smoke` in another terminal.
It checks the page proxy, the session token, the planner and the director, and
says which model answered.

## Deploy

```bash
npx wrangler secret put REACTOR_API_KEY
npm run deploy
npm run smoke -- https://wikitv.<your-subdomain>.workers.dev
```

If your Cloudflare login has more than one account, set `CLOUDFLARE_ACCOUNT_ID`
first. To add AI Gateway credits, open the Cloudflare dashboard, then
**AI → AI Gateway**. They take effect without a redeploy.

To use your own domain, add it to your Cloudflare account, then attach it to
the Worker in the dashboard: **Workers & Pages → wikitv → Settings → Domains &
Routes → Add → Custom domain**. Keep it out of `wrangler.jsonc`, so copies of
your code still deploy on accounts that don't own the domain. To send visitors
from the workers.dev address to your domain, run
`npx wrangler secret put CANONICAL_HOST` and enter the domain.

To see how people use your copy, add a PostHog project's key:
`npx wrangler secret put POSTHOG_KEY` and enter the `phc_…` key (for PostHog's
EU cloud, also set `POSTHOG_HOST` to `https://eu.i.posthog.com`). Without a key
the app loads no analytics code and sends nothing. `src/client/analytics.ts`
lists the events it sends.

Before you share your copy, set `APP.userAgent` in `src/shared/config.ts` to
name your site (Wikimedia asks every client to identify itself), and
`APP.sourceUrl` to your code, so the Remix button points to it.

## Settings

| Name | Where | What it does |
| --- | --- | --- |
| `REACTOR_API_KEY` | secret | Exchanged in the Worker for a 30-minute token that can open one video session. It never reaches the browser. |
| `PLAN_MODEL` | `wrangler.jsonc` | The planner's model, and the check for serious topics. Default `@cf/deepseek-ai/deepseek-v4.1-flash-1017`. |
| `SCRIPT_MODEL` | `wrangler.jsonc` | The script editor's model. Same default. |
| `DIRECTOR_MODEL` | `wrangler.jsonc` | The director's model, called once per chapter. Default `google/gemini-3.5-flash-lite`. |
| `VISION_MODEL` | `wrangler.jsonc` | Finds the host's face in the video. Default `google/gemini-3.5-flash`. |
| `AI` | `wrangler.jsonc` | The binding to Cloudflare AI Gateway and Workers AI. |
| `EPISODES` | `wrangler.jsonc` | A Workers KV store that keeps each planned episode for a day (its plan, script edit and shots), so the next viewer of the same article and show style starts without a language-model call. `npm run deploy` creates it the first time. |
| `TOKEN_LIMIT` | `wrangler.jsonc` | Allows 6 session tokens per visitor per minute. |
| `API_LIMIT` | `wrangler.jsonc` | Allows 90 calls per visitor per minute to the routes that run a language model (plan, script, director, face). An episode makes about 25. |
| `AI_GATEWAY_ID` | optional var | A named gateway. Default: the account's `default` gateway. |
| `CANONICAL_HOST` | optional secret | Your own domain. Page visits on any other host (workers.dev, `www.`) are redirected there. |
| `POSTHOG_KEY` | optional secret | A PostHog project key (`phc_…`). Turns on usage analytics: pageviews and episode events, sent through `/ingest` on your domain. Off without it. |
| `POSTHOG_HOST` | optional secret | PostHog's ingestion host. Default `https://us.i.posthog.com`; `https://eu.i.posthog.com` for the EU cloud. |

Locally, secrets come from `.dev.vars`. Once deployed, they are Worker secrets.

## How it works

`src/worker/wiki.ts` fetches each Wikipedia page and rewrites it as it streams
through, with Cloudflare's `HTMLRewriter`. It keeps Wikipedia's HTML and styles,
keeps `/wiki/` links inside the app, removes Wikipedia's scripts and logos, and
adds the app's own script. Phones get Wikipedia's mobile layout; the **Desktop
view** and **Mobile view** links in the footer switch it.

When you press Watch:

1. **Plan** (`/api/plan`). The Worker fetches the article's text and pictures.
   A quick check decides if the topic is serious. Then the planner returns the
   episode: a show name, a host who stays the same in every chapter, and 5 or 6
   chapters (60 to 90 seconds), and when the article holds more than one story, the
   other stories as further parts that tell one story from the article, each with what we see, the line the host says, and an article
   picture to use, if any.
2. **Direct** (`/api/director`). For each chapter, the director describes the
   shot: who is on screen, the action, the camera, the sounds, the music. The
   app turns that into Pika H3 Flex's prompt format and adds the planner's line
   word for word, so the facts can't drift.
3. **Film** (`src/client/Episode.tsx`). The browser opens a session on
   `reactor/pika-h3-flex` with a token from `/api/token` and queues each chapter
   as a clip of 8 to 15 seconds (as long as its line takes to say), two ahead of the one playing. A new scene starts a fresh
   clip, with the article picture as a reference. A continuing scene extends the
   previous clip, so motion and sound carry across. The model streams picture
   and sound over WebRTC and plays the clips back to back.
4. **Keep the host** (`src/client/host.ts`, `/api/face`). While the first clip
   plays, the app finds the host's face in the video and sends it with later
   clips, so the host looks the same all episode.

[docs/EPISODES.md](./docs/EPISODES.md) has the details: the data at each step,
the prompts, the timings, and how to use another source than Wikipedia.

## Files

| Path | What it is |
| --- | --- |
| `src/shared/config.ts` | Name, links and pacing: what a copy changes first. |
| `src/shared/mark.ts` | The station mark, for the bar, the header logo and the recording. |
| `src/shared/show.ts` | Show styles, the planner and director prompts, and the prompt assembly. |
| `src/shared/schemas.ts` | The formats the language models answer in (zod). Only the Worker imports it. |
| `src/worker/index.ts` | The Worker's routes. |
| `src/worker/wiki.ts` | The Wikipedia proxy. |
| `src/worker/api.ts` | The token, plan, director, picture and face routes. |
| `src/worker/article.ts` | Fetches an article's text and pictures for the planner. |
| `src/worker/llm.ts` | Chooses the language model. |
| `src/worker/analytics.ts` | Optional PostHog analytics: the browser's settings and the `/ingest` proxy. |
| `src/client/App.tsx` | The bar and the Watch flow. It is the script every Wikipedia page loads. |
| `src/client/Episode.tsx` | The episode: the clip queue, the TV and the control room. Loaded on its own, with the Pika H3 Flex SDK, shortly after the page. |
| `src/client/Player.tsx` | The chapter prints, the narration followed word by word, and the programme clock. |
| `src/client/icons.tsx` | The symbols on the player's keys. |
| `src/client/host.ts` | Catches the host's face from the video, to keep it the same. |
| `src/client/recorder.ts` | Records the episode with the WikiTV mark on it, for Download. |
| `src/client/timeshift.ts` | Pause: the model has no pause, so the rest of the clip on air is recorded while the viewer is paused, and Play shows it from where the picture stopped. |
| `src/client/Topics.tsx` | The end card's prints: a hundred topics people are curious about, five of them offered as what to watch next. |
| `src/client/Share.tsx` | The end card's link to the episode, with Copy link on a computer and the device's share sheet on a phone. |
| `src/client/signoff.ts` | Tells when the last clip has really finished playing, so the end card doesn't cut it off. |
| `src/client/transitions.ts` | The page-to-TV animations and the on-air highlight. |
| `src/client/Static.tsx` | The snow on the TV's screen while it tunes in, signs off or fails: one picture of noise drawn once, and a CSS animation that jumps it about 25 times a second, so the compositor does it all. |
| `src/client/Intro.tsx` | The welcome shown on a first visit. |
| `src/client/Remix.tsx` | The Remix button and panel. |
| `src/client/analytics.ts` | Loads PostHog when the Worker has a key, and the list of events. |
| `src/client/client.css` | All the app's styles, prefixed `wtv-` so they don't clash with Wikipedia's. |
| `tonight.html`, `src/landing/` | A small page of suggested episodes, at `/tonight`. |
| `docs/EPISODES.md` | How an episode is prepared, step by step. |
| `AGENTS.md` | Instructions for coding agents. |
| `scripts/smoke.mjs` | `npm run smoke`. |
| `public/llms.txt` | A short description of the app for AI agents that visit it. |

## Change it

- **Show styles:** `VIBES` in `src/shared/show.ts`. Each style is a label, an
  emoji, a `hint` (the format, its host and its moves: how it opens, turns and
  signs off), a `frame` (how the format recasts the true story: a telenovela's
  love story, a noir's case), the `broll` its crew shoots, and the host's
  `delivery`.
- **Pacing:** `EPISODE` in `src/shared/config.ts`. If clips take longer to film
  than to play, queue more ahead.
- **Language model:** `PLAN_MODEL` and `DIRECTOR_MODEL` in `wrangler.jsonc`. An
  id that starts with `@cf/` runs on Workers AI; a `google/…`, `openai/…`,
  `anthropic/…` or `meta/…` id runs through Cloudflare AI Gateway. If the
  planner's model fails, Claude Haiku 5.5 steps in (`GATEWAY_FALLBACK` in
  `src/worker/llm.ts`), and gpt-oss-20b on Workers AI after that. To use
  another provider, change `src/worker/llm.ts`.
  While `npm run dev` runs, you can try a model on one request by sending
  `"model"` in the body of `/api/plan` or `/api/director`.
- **Another source than Wikipedia:** see [docs/EPISODES.md](./docs/EPISODES.md#ideas-for-copies).

## Problems

- **Watch fails at once.** `REACTOR_API_KEY` is missing or wrong. The bar shows
  the reason.
- **The first picture takes a minute.** The article is planned when its page
  opens; Watch pressed at once still waits for the plan. If it is slow even after
  the page has been open a while, the app is using the Workers AI
  fallback. `npx wrangler tail` shows a line starting `llm:` with the reason;
  "Payment Required" means AI Gateway has no credits.
- **No sound on iPhone.** Sound starts when you tap Watch. If an episode started
  by itself (a link with `?watch=1`), tap **Tap for sound**.
- **The picture pauses between chapters.** The next clip isn't ready yet; the TV
  shows "Rolling the next reel…" until it is.
- **Search suggestions and link previews don't appear.** They need Wikipedia's
  scripts, which the app removes.

## Credits

Made by [Alberto Taiuti](https://github.com/snowzurfer) and
[Tom Krcha](https://github.com/tomkrcha0).

Part of the [Reactor Cookbook](../../README.md). Pika H3 Flex is by Pika Labs.
The director's continuity rules are adapted from
[DreamVerse Harness](https://github.com/fastvideo-project/dreamverse-harness)
(MIT, see [NOTICE](./NOTICE)).

Article text and pictures come from Wikipedia while the app runs and are
available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The screenshots show Wikipedia's [Octopus](https://en.wikipedia.org/wiki/Octopus)
article; the video frames in them are generated. WikiTV is not affiliated with
the Wikimedia Foundation.
