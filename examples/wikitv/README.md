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

- **Every Wikipedia article is here.** The app shows the real Wikipedia page, with Wikipedia's
  own layout, on your domain. `/wiki/Octopus` here is `/wiki/Octopus` on
  Wikipedia, so you can swap the domain in any article link. Links, search and
  other languages (`?lang=fr`) stay in the app, and an article in another
  language gets an episode spoken in that language. Phones get Wikipedia's mobile
  layout.
- **It looks like Wikipedia made it.** Everything the app adds is drawn in
  Codex, Wikimedia's design system: white and light grey panels with grey
  borders, headings in Wikipedia's serif with a rule under them, links and the
  main action in Wikipedia's blue, and no web fonts. The home page, in the same
  dress, shows an article with its Watch button becoming a TV show. On desktop the TV is a light grey set on the white page, its
  screen's corners rounded like an old CRT's, and the article's name sits over
  the picture the way Wikipedia heads an article: "From Wikipedia, the free
  encyclopedia". The narration runs along the bottom as subtitles.
- **Press Watch.** While the episode is planned, the page turns into an old TV
  tuning in a weak channel: light snow and wavering rows that clear as the
  tuner homes in, until it locks on. Then the page shrinks into a TV and the episode
  starts. On desktop the player's white panel sits under the picture. The
  chapters are a row of thumbnails framed as Wikipedia frames a picture, one per
  chapter, each with a picture from the article or one drawn for it once the
  episode is on air (nothing waits for those; until then a chapter shows the
  start of what it will say). Each thumbnail fills in with colour from left to
  right as its chapter airs, so the row shows how far the episode has come.
  Upright on a phone or tablet, a tap on the picture puts the thumbnails away and
  a second tap brings them back. Pause and the volume sit at the panel's left;
  the ☰ key at its right has the rest: read
  along, captions, download, full screen, the show style and the language.
  The thumbnails only show how far the episode has got: chapters air in order,
  so they take no taps, and only the last note, the next part, is a button.
- **The control room, for development.** Under `npm run dev`, the ☰ key also
  opens the control room: every chapter with the exact prompt its clip was
  filmed from, and an "i" key that swaps them for the script, the log and the
  credits. A deployed build leaves it out, and the TV has the whole stage.
- **Parts, and a question between them.** An article with more than one story
  is told in parts. At the end of each part the TV stops and asks: **Continue**
  (or, after the article's last part, **Watch next** with a related article),
  **Download** the part just watched, **Back to the article**, or another
  article to watch. The next part is planned, and its first chapter scripted,
  while the part before it plays, and the video session stays open, so
  Continue only has to send that chapter's prompt. Nobody answering in 30
  seconds closes the session, so its GPU is free for the next viewer; Continue
  then starts the part afresh.
- **Every screen.** In narrow windows and on phones, the picture fills the
  player from the top bar to the bottom edge. A dark gradient keeps the
  controls readable over the video. Tap the scenario icon or the globe beside
  search to change the show style or language. A phone or tablet
  held upright asks the model for a 9:16 picture (`setCanvas`) that fills the
  screen; a computer, or a tablet or phone held sideways, gets 16:9 edge to
  edge. On a computer or a tablet the thumbnails sit between the panel's keys;
  on a phone they are a row of their own above the keys. Upright, a tap on the picture opens them or makes them small
  again (the TV says so once).
- **Read along.** The TV moves to a corner and the page follows the section on
  air.
- **Turn it off.** The TV switches off like an old CRT, and the page comes back
  at the section you were watching.
- **Download it.** When the episode ends, ⬇ saves it as a video file with a
  small WikiTV mark in the corner. The browser records it while it plays, so
  it is ready at once; nothing is uploaded.
- **What to watch next.** The end card lays out five thumbnails, picked at random
  from a list of about 140 curious and funny topics. Each starts that article's episode.
- **Share it.** The end card shows the link to the episode: whoever opens it
  gets the article filmed again for them. On a computer, Copy link copies it.
  On a phone or tablet, Share opens the device's own share sheet (Messages,
  Instagram, TikTok, WhatsApp…), with the video attached where the browser can
  share files. Nothing is uploaded.
- **Show styles.** Pick **Surprise me** or choose a show. Try a bee's flight
  through a giant flower in **Animated**, a survey crew's first encounter with
  an octopus in **Sci-fi**, or a pair of rivals reaching for the same slice of
  pizza in **Romantic Comedy**. Other choices include nature documentary, adventure,
  fantasy, thriller, horror, mockumentary, stop motion, breaking news, 3am
  infomercial, movie trailer, history reenactment, West Coast rap, Austrian
  bodybuilder, 80s glam rock, cooking show, sports commentary, film noir,
  telenovela and bedtime story. Switching styles starts a new episode.
  Serious topics always get a respectful documentary. The children's styles
  (**Animated** and **Bedtime story**) only tell topics fit for children:
  anything else, such as a drug or a weapon, becomes a plain documentary.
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
  model but one runs on your account through its AI binding.
- Optional, for speed: an [OpenRouter](https://openrouter.ai/keys) key, as
  `OPENROUTER_API_KEY`. The planner, the script editor and the director then run
  DeepSeek V4.1 Flash on Modal's fast tier through OpenRouter: an episode is
  planned in 3 to 4 seconds and each shot written in about 1, for under a cent
  an episode. Without it they run DeepSeek on Workers AI, with no key: a plan
  takes 17 to 26 seconds.
- AI Gateway credits on that account, for the face finder and the picture
  checks. With credits, they use Gemini through
  [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/); a
  Google AI Studio key stored in the gateway works instead. Without either,
  they use a model on Workers AI, which finds faces less accurately.

## Run it

```bash
cp .dev.vars.example .dev.vars   # then put your Reactor API key in .dev.vars
npm install
npx wrangler login               # once; local runs use your account's AI
npm run dev
```

Open <http://localhost:5173>. The app starts on its home page: a search for
any article, a picture of an article becoming an episode, the three steps, ten
articles that change on every refresh (each a link that starts its episode, and
one to read it), and the show styles, each starting an article in that style.
On an article, press **Watch this article**.

`npm run dev` runs the Worker in workerd, Cloudflare's runtime, so it behaves
locally as it does once deployed.

To check everything without a browser, run `npm run smoke` in another terminal.
It checks the page proxy (links kept in the app, Wikipedia's scripts removed,
other languages, phones, the redirects to Wikipedia), that the client script
loads, the image proxy, the API's answers to bad requests, the session token and
what it allows, and one episode's stream (the plan, the script editor, a shot
for every chapter, and that all of it is kept),
and says which model answered. Add `-- --no-models` to skip the token and the
model calls: those checks cost nothing.

`npm test` runs the production line (`src/client/broadcast.ts`: which chapter is
sent when, the script editor's order, the break between parts) against a
stand-in for the TV and the video model. It needs no server, no keys and no GPU,
and Node 22.18 or later.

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
| `PLAN_MODEL` | `wrangler.jsonc` | The planner's model, and the check for serious topics. Default `openrouter/deepseek/deepseek-v4.1-flash-1214+modal/fast`. |
| `SCRIPT_MODEL` | `wrangler.jsonc` | The script editor's model. Same default. |
| `DIRECTOR_MODEL` | `wrangler.jsonc` | The director's model, called once per chapter. Same default. |
| `VISION_MODEL` | `wrangler.jsonc` | Finds the host's face in the video. Default `google/gemini-3.5-flash`. |
| `AI` | `wrangler.jsonc` | The binding to Cloudflare AI Gateway and Workers AI. |
| `EPISODES` | `wrangler.jsonc` | A Workers KV store that keeps each planned episode for a week (its plan, script edit and shots), so the next viewer of the same article and show style starts without a language-model call. `npm run deploy` creates it the first time. |
| `TOKEN_LIMIT` | `wrangler.jsonc` | Allows 6 session tokens per visitor per minute. |
| `ACCESS` | `src/shared/config.ts` | Free episodes a visitor gets a day on your Reactor account (5), an address gets (100) and signing in with Reactor adds (10), how the TV waits when no GPU is free, how long pages say the site is busy, and the longest a free video session may stay open (10 minutes, or 60 for a signed-in visitor). See [Busy GPUs and free episodes](#busy-gpus-and-free-episodes). |
| `FREE_EPISODES` | optional var | Overrides `ACCESS.freeEpisodes`: `0` for no limit. Local dev has no limit unless `.dev.vars` sets it. |
| `API_LIMIT` | `wrangler.jsonc` | Allows 90 calls per visitor per minute to the routes that run a language model (plan, script, director, face). An episode makes about 25. |
| `AI_GATEWAY_ID` | optional var | A named gateway. Default: the account's `default` gateway. |
| `CANONICAL_HOST` | optional secret | Your own domain. Page visits on any other host (workers.dev, `www.`) are redirected there. |
| `SIGN_IN_CLIENT_ID`, `SIGN_IN_CLIENT_SECRET` | optional secrets | The OAuth application Reactor registers for your site on its sign-in. Turn on signing in with Reactor for more free episodes. See [Busy GPUs and free episodes](#busy-gpus-and-free-episodes). |
| `POSTHOG_KEY` | optional secret | A PostHog project key (`phc_…`). Turns on usage analytics: pageviews and episode events, sent through `/ingest` on your domain. Off without it. |
| `POSTHOG_HOST` | optional secret | PostHog's ingestion host. Default `https://us.i.posthog.com`; `https://eu.i.posthog.com` for the EU cloud. |

Locally, secrets come from `.dev.vars`. Once deployed, they are Worker secrets.

## How it works

`src/worker/wiki.ts` fetches each Wikipedia page and rewrites it as it streams
through, with Cloudflare's `HTMLRewriter`. It keeps Wikipedia's HTML and styles,
keeps `/wiki/` links inside the app, removes Wikipedia's scripts and logos, and
adds the app's own script. Phones get Wikipedia's mobile layout; the **Desktop
view** and **Mobile view** links in the footer switch it.

The language models' part is one request, `POST /api/episode`, which the page
sends when an article lands, before Watch is pressed. The Worker answers with a
stream: the plan, the script editor's pass and each chapter's shot, each sent
the moment it is written, and all of it kept for the next viewer.

1. **Plan.** The Worker fetches the article's text and pictures.
   A quick check decides if the topic is serious. Then the planner returns the
   episode: a show name, a host who stays the same in every chapter, and 5 or 6
   chapters (60 to 90 seconds), and when the article holds more than one story, the
   other stories as further parts that tell one story from the article, each with what we see, the line the host says, and an article
   picture to use, if any.
2. **Direct.** A script editor reads the plan's voiceover as one piece, and for
   each chapter the director describes the action, performances and sound along
   the camera path planned for that scene. The app adds the episode's visual
   style and the exact spoken line to each Pika H3 Flex prompt.
3. **Film** (`src/client/broadcast.ts`). When you press Watch, the browser opens a session on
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

## Busy GPUs and free episodes

Every episode is filmed on a GPU, on your Reactor account, so a busy day costs
money and can run out of GPUs. These are two separate things, in two files, with
the numbers in `ACCESS` in `src/shared/config.ts`. `src/worker/access.ts` decides
who is allowed to start an episode. `src/worker/capacity.ts` is about what
happens next: a viewer who is allowed in asks Reactor for a session, and there
either is a GPU free or there is not. Neither changes the other: a busy hour
does not give an episode back, and the count says nothing about the GPUs.

**How long a free session lasts.** Reactor closes a video session on your account
after 10 minutes (`ACCESS.freeSessionMinutes`), or after 60
(`ACCESS.signedInSessionMinutes`) for a visitor who is signed in with Reactor, even
if the page is still open. Without this limit, a tab left on Pause would keep its
GPUs, at your cost, for hours. A viewer who is still watching loses the signal and
can start again from the article. A visitor on their own key pays for their
sessions, so the app sets no limit on them.

**When no GPU is free.** Reactor answers a new session with `429` when the
model has no capacity, or when your account is at its limit of sessions at once
(5 by default) or per minute (10). The TV then says that every camera is busy,
waits 10 and then 20 seconds and asks again with the same token, and after that
shows a card with a **Try again** key. It also says so when a GPU takes more than
20 seconds to come, and gives up after 90. Each time, the browser tells the
Worker (`POST /api/report`), which notes it in the `EPISODES` store for three
minutes: the home page and the bar on every article then say "Busy right now"
before anyone presses Watch. To raise your account's limits, write to Reactor
support.

**Free episodes.** A visitor (a browser, counted for a day in a cookie) can start 5
episodes on your account, and an address (an IPv4 address or an IPv6 network,
counted for a day in the `EPISODES` store) can start 100. After that the TV asks them to sign in with
Reactor for 10 more a day (see **Signing in** below), and after those, to add the API key of a Reactor
account (`POST /api/key`): their episodes are then filmed and billed on their account, with no limit. The key is checked with Reactor, kept in
a cookie that the page's scripts cannot read (`HttpOnly`, `SameSite=Strict`),
and sent only to this site's `/api/` routes, where the Worker swaps it for a
session token as it does your own. The Worker stores no key: it is a cookie in
the visitor's browser. Set `ACCESS.freeEpisodes` to `0`, or the `FREE_EPISODES`
variable, for no limit.

**Signing in** (`src/worker/signin.ts`) gives a visitor `ACCESS.signedInEpisodes`
(10) more free episodes a day, on your account, after the free ones. It only says
who they are: their episodes still run on your key, and the count of the extra
ones is kept in this app's `EPISODES` store under the person, not at Reactor, so
clearing cookies or changing networks doesn't give them more. **Sign in with
Reactor** takes them to Reactor's own sign-in, where they sign in or make an
account (Google, GitHub or email), and back to their episode. The first time,
Reactor asks them to share their email address with the site. The Worker asks
Reactor who they are, drops the token, and keeps only a keyed hash of their
Reactor user ID: in a signed cookie in the visitor's browser (30 days,
`HttpOnly`) and in the count's key in the store. It keeps no token, no email and
no name.

Signing in needs an OAuth application that Reactor registers on its sign-in
(Clerk) for your site, with the return address `https://<your site>/api/signin/back`.
It gives a client ID and secret, the Worker's `SIGN_IN_CLIENT_ID` and
`SIGN_IN_CLIENT_SECRET`. Without them signing in is off, and the TV asks for a
key straight after the free episodes. Reactor sends a visitor back only to the
registered address, so a real sign-in works on the deployed site, not locally.
Set `ACCESS.signedInEpisodes` to `0` to turn signing in off as well.

A visitor's own count is a cookie too, and alone it is a nudge, not a lock:
clearing cookies, a private window or a script that sends none starts it again.
The address's count is the lock. The Worker keeps it under a hash of the
address, so the store holds no address, and drops it after two days. Several
people can share an address (a home, an office, a phone network), which is why
it gets more episodes than one visitor: set `ACCESS.freeEpisodesPerAddress` to
the same number as `freeEpisodes` for a strict limit. A try that found no GPU
free keeps its token, so trying again does not count twice. `TOKEN_LIMIT` is the
limit on how fast anyone can ask.

## Files

| Path | What it is |
| --- | --- |
| `src/shared/config.ts` | Name, links and pacing: what a copy changes first. |
| `src/shared/mark.ts` | The station mark, for the bar, the header logo and the recording. |
| `src/shared/show.ts` | Show styles, the planner and director prompts, and the prompt assembly. |
| `src/shared/topics.ts` | About 140 articles worth watching, wonders and funny curiosities, for the home page and the end card. |
| `src/shared/schemas.ts` | The formats the language models answer in (zod). Only the Worker imports it. |
| `src/worker/index.ts` | The Worker's routes. |
| `src/worker/wiki.ts` | The Wikipedia proxy. |
| `src/worker/home.ts` | The home page: the hero (search, and an article becoming an episode), the steps, ten articles from `src/shared/topics.ts` (other ones on every visit) and the show styles. |
| `src/worker/api.ts` | `/api/episode` (the planner, the script editor and the director, as one stream), and the picture, print and face routes. |
| `src/worker/access.ts` | The session token, each visitor's free episodes, and their own Reactor key. |
| `src/worker/signin.ts` | Signing in with Reactor, for more free episodes: the way to Reactor's sign-in and back, and the signed cookie. |
| `src/worker/capacity.ts` | The note that Reactor has no GPU free, which pages show before Watch is pressed. |
| `src/worker/article.ts` | Fetches an article's text and pictures for the planner. |
| `src/worker/llm.ts` | Chooses the language model. |
| `src/worker/analytics.ts` | Optional PostHog analytics: the browser's settings and the `/ingest` proxy. |
| `src/client/App.tsx` | The bar and the Watch flow. It is the script every Wikipedia page loads. |
| `src/client/Episode.tsx` | The TV: the video session, the picture, the player's panel, the end card and the control room (development only, `CONTROL_ROOM`). Loaded on its own, with the Pika H3 Flex SDK, shortly after the page. |
| `src/client/broadcast.ts` | The production line: which chapter is scripted, sent, building and on air, when the next part joins on, the break and the end. Plain code with no React in it, so `npm test` runs it without a GPU. |
| `src/client/feed.ts` | The browser's side of `/api/episode`: asks when an article lands, and keeps what has come for the TV. |
| `tests/` | `npm test`: the production line, driven by a stand-in for the TV and the video model. |
| `src/client/Player.tsx` | The chapters' thumbnails, the narration followed word by word, and the programme clock. |
| `src/client/icons.tsx` | The symbols on the player's keys. |
| `src/client/host.ts` | Catches the host's face from the video, to keep it the same. |
| `src/client/recorder.ts` | Records the episode with the WikiTV mark on it, for Download. |
| `src/client/timeshift.ts` | Pause: the model has no pause, so the rest of the clip on air is recorded while the viewer is paused, and Play shows it from where the picture stopped. |
| `src/client/Topics.tsx` | The end card's gallery: five topics from `src/shared/topics.ts`, offered as what to watch next. |
| `src/client/Share.tsx` | The end card's link to the episode, with Copy link on a computer and the device's share sheet on a phone. |
| `src/client/signoff.ts` | Tells when the last clip has really finished playing, so the end card doesn't cut it off. |
| `src/client/transitions.ts` | The page-to-TV animations and the on-air highlight. |
| `src/client/Static.tsx` | The snow on the TV's screen while it tunes in, signs off or fails: one picture of noise drawn once, and a CSS animation that jumps it about 25 times a second, so the compositor does it all. |
| `src/client/Intro.tsx` | The welcome shown on a first visit, with a frame from a real episode (`public/intro-preview.jpg`). |
| `src/client/Remix.tsx` | The Remix button and panel. |
| `src/client/analytics.ts` | Loads PostHog when the Worker has a key, and the list of events. |
| `src/client/client.css` | All the app's styles, prefixed `wtv-` so they don't clash with Wikipedia's. A stylesheet of its own (`/assets/wtv-client.css`), linked from the head of every page the Worker writes. |
| `src/client/home.ts` | The home page's only script: it counts the visit, and is added only when analytics are on. |
| `public/robots.txt` | Asks crawlers to stay on the home page: a page under `/wiki/` plans an episode when it loads, and a `?watch=` link starts a video session. Link previews may fetch a shared page and its picture. |
| `docs/EPISODES.md` | How an episode is prepared, step by step. |
| `AGENTS.md` | Instructions for coding agents. |
| `scripts/smoke.mjs` | `npm run smoke`. |
| `public/llms.txt` | A short description of the app for AI agents that visit it. |

## Change it

- **Show styles:** `VIBES` in `src/shared/show.ts`. Each style is a label, an
  emoji, a `hint` (the format, its host and its moves: how it opens, turns and
  signs off), a `frame` (how the format recasts the true story: a telenovela's
  love story, a noir's case), the `broll` its crew shoots, and the host's
  `delivery`. A link picks a style by its label in lower case:
  `?vibe=animated`, `?vibe=nature+doc`.
- **Pacing:** `EPISODE` in `src/shared/config.ts`. If clips take longer to film
  than to play, queue more ahead.
- **Language model:** `PLAN_MODEL`, `SCRIPT_MODEL` and `DIRECTOR_MODEL` in
  `wrangler.jsonc`. An id that starts with `@cf/` runs on Workers AI; an
  `openrouter/…` id runs on OpenRouter (`+modal/fast` to ask for named hosts
  first, `:nitro` for its fastest host, `@ultrafast` for a service tier); a `google/…`, `openai/…`, `anthropic/…` or
  `meta/…` id runs through Cloudflare AI Gateway. If an OpenRouter model fails,
  DeepSeek on Workers AI steps in; if the planner's model fails, Claude Haiku 5.5
  (`GATEWAY_FALLBACK` in `src/worker/llm.ts`), and gpt-oss-20b on Workers AI
  after that. To use
  another provider, change `src/worker/llm.ts`.
  While `npm run dev` runs, you can try a model on one request by sending
  `"models": {"plan": "…", "script": "…", "director": "…"}` in the body of
  `/api/episode`.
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
An episode is adapted from its article by AI, and is shared under the same
license: its end card and the corner of a downloaded file credit the article.
Only pictures from Wikimedia Commons, which holds free files alone, go to the
video model. The screenshots show Wikipedia's
[Octopus](https://en.wikipedia.org/wiki/Octopus) article; the video frames in
them are generated. "Wikipedia" is a trademark of the Wikimedia Foundation.
WikiTV is independent, and not affiliated with or endorsed by Wikipedia or the
Wikimedia Foundation.
