# Instructions for coding agents

WikiTV turns Wikipedia articles into live TV episodes, filmed in real time
by Pika H3 Flex on Reactor. It has two parts: a Cloudflare Worker
(`src/worker/`) that serves Wikipedia's pages on its own domain, and a browser
script (`src/client/`) that the Worker adds to each page. People often ask an
agent like you to copy and change it. This file tells you how.

## Fork and deploy

Do these in order. Ask the user before step 6 (it deploys to their account).

1. **Copy the example out of the cookbook** (skip if you are already in a copy):

   ```bash
   npx degit reactor-team/reactor-cookbook/examples/wikitv my-wikitv
   cd my-wikitv
   ```

2. **Install.** Node.js 22 or later (`mise install` reads `mise.toml`).

   ```bash
   npm install
   ```

   Recent npm versions ask before running install scripts. `package.json`
   already allows the two that are needed (`workerd` and `esbuild`).

3. **Secrets.** Ask the user for their Reactor API key (`rk_…`, from the
   [Reactor dashboard](https://reactor.inc/dashboard)). Write it to
   `.dev.vars`, never to a tracked file:

   ```bash
   cp .dev.vars.example .dev.vars   # then set REACTOR_API_KEY=rk_…
   ```

   One language-model key is optional: with `OPENROUTER_API_KEY` (from
   https://openrouter.ai/keys) the planner and the script editor run on
   OpenRouter's fastest DeepSeek host, and an episode is planned in 3-4 s
   instead of 17-26 s; without it they run the same model on Workers AI. Every
   other model runs on the user's Cloudflare account. The director
   and the picture checks need AI Gateway credits (Cloudflare dashboard,
   AI → AI Gateway); without them the app still works, with plainer shots.

4. **Cloudflare login.** Local dev calls Workers AI and AI Gateway on the user's
   account, so the user must be logged in:

   ```bash
   npx wrangler login     # the user approves in their browser
   npx wrangler whoami    # if it lists several accounts, export CLOUDFLARE_ACCOUNT_ID
   ```

5. **Run and verify locally.**

   ```bash
   npm run dev            # http://localhost:5173
   npm run smoke          # in another terminal; every line must say ok
   npm test               # the production line, without a GPU (Node 22.18 or later)
   ```

   `npm run smoke` checks the proxy (links, scripts, languages, phones, the
   redirects to Wikipedia), the client script and the stylesheet, the image proxy, the site's status, the token's
   scope, and one episode's stream (the planner, the script editor, the director's shots, and that all of it is kept), without
   opening a video session. `npm run smoke -- --no-models` skips the token and
   the model calls. Then open http://localhost:5173 and press
   **Watch** on an article: the first picture should come within about 15 s (or
   about a minute on the Workers AI fallback).

6. **Deploy** (after the user agrees):

   ```bash
   npx wrangler secret put REACTOR_API_KEY
   npm run deploy
   npm run smoke -- https://<worker>.<subdomain>.workers.dev
   ```

   The app uses `reactor/pika-h3-flex` sessions on the user's Reactor
   account. A session can cover more than one episode. To inspect sessions
   and usage, connect [Reactor MCP](https://docs.reactor.inc/resources/mcp-server);
   read-only access is enough. Use the model's pricing and reported usage to
   estimate Reactor costs.

7. **Make it theirs.** Set `APP.name`, `APP.station`, `APP.sourceUrl`,
   `APP.degitPath` and `APP.userAgent` in `src/shared/config.ts` (Wikimedia
   requires a User-Agent that names the site), and change the Worker `name` in
   `wrangler.jsonc`. `APP.station` is the name spelled out beside the mark in the
   bar, the header and the recording; the mark is drawn in `src/shared/mark.ts`.

## Where to change things

| The user wants | Change |
| --- | --- |
| A different name, links, pacing | `src/shared/config.ts` |
| A different mark (the logo in the bar, the header and the recording) | `MARK_LINES` in `src/shared/mark.ts`, and `public/favicon.svg` |
| New show styles | `VIBES` in `src/shared/show.ts` (each has a `hint` with the format's moves, a `frame` that recasts the true story in the format's terms, the `broll` its crew shoots, and the host's `delivery`) |
| Different planning or tone | `PLAN_INTRO`, `PLAN_FUNNY`, `PLAN_SERIOUS`, `PLAN_RULES` in `src/shared/show.ts`; `PlanSchema` in `src/shared/schemas.ts` |
| How the voiceover flows from chapter to chapter | `SCRIPT_SYSTEM`, `scriptMessage()`, `checkScript()` in `src/shared/show.ts`; `ScriptSchema` in `src/shared/schemas.ts` |
| Different shots | `DIRECTOR_SYSTEM`, `assemblePrompt()` in `src/shared/show.ts`; `ShotSchema` in `src/shared/schemas.ts` |
| More or fewer acted scenes, and how the actors are directed | the "Film it like a movie" rule in `PLAN_RULES` and the "Direct the people" rule in `DIRECTOR_SYSTEM` in `src/shared/show.ts` |
| Different B-roll (maps, flyovers, archive film) | the B-roll rules in `PLAN_RULES` and each style's `broll` in `src/shared/show.ts` |
| Richer or plainer pictures (depth, light, weather, crowds, set pieces) | the rich-picture rule in `PLAN_RULES` and the cinematographer rule in `DIRECTOR_SYSTEM` in `src/shared/show.ts` |
| What the host does on screen, and what is behind them | the host-chapter rule in `PLAN_RULES`, the host rule in `DIRECTOR_SYSTEM`, and the reminders at the end of `planMessage()` and `directorMessage()` |
| What switching the show style on the TV does | `changeVibe()` and `restart()` in `src/client/App.tsx`; the `.wtv-vibe` picker in the TV's top row (`.wtv-style` beside the volume below 1001 px). See "Switching the style" in `docs/EPISODES.md`. |
| Which language an episode is spoken in | `languageName()`, `inLanguage()` and `spokenLine()` in `src/shared/show.ts` |
| Another content source (news, recipes, docs) | `fetchArticle()` and `digest()` in `src/worker/article.ts`; keep the `Article` shape. See `docs/EPISODES.md`. |
| How long planned episodes are reused, or what they are keyed on | `CACHE_SECONDS`, `cached()` and the key in `planPart()` in `src/worker/api.ts`; the `EPISODES` store in `wrangler.jsonc`. See "The cache" in `docs/EPISODES.md`. |
| Another LLM or provider | `src/worker/llm.ts`, and `PLAN_MODEL` / `DIRECTOR_MODEL` / `VISION_MODEL` in `wrangler.jsonc` |
| How the host's face is kept the same | `src/client/host.ts`, `face()` in `src/worker/api.ts`, `FaceSchema` in `src/shared/schemas.ts` |
| The page-to-TV animation | `src/client/transitions.ts` |
| What is prepared before Watch is pressed, or preparing only at Watch | `episodeFeed()` in `src/client/feed.ts` and the two effects that call it in `src/client/App.tsx`; what the Worker writes for it, and in what order, in `episode()` and `produce()` in `src/worker/api.ts`; the events it streams are `EpisodeEvent` in `src/shared/show.ts`. See "Starting before Watch" in `docs/EPISODES.md`. |
| The snow on the TV's screen while the episode is planned | `src/client/Static.tsx`, `wtv-snow` in `src/client/client.css` |
| The downloaded file or its watermark | `src/client/recorder.ts` (`drawBug()` draws the mark) |
| Pause and Play | `src/client/timeshift.ts`, and `pause()` / `play()` in `src/client/Episode.tsx` |
| When chapters are sent, how many ahead, and how each is filmed | `produce()`, `prepare()` and `send()` in `src/client/broadcast.ts` (the production line, with no React in it); `EPISODE.clipsAhead` in `src/shared/config.ts`. `tests/broadcast.test.mjs` runs it without a GPU: add a test there for a change to it. |
| The topics offered on the home page and the end card | `TOPICS` in `src/shared/topics.ts`: exact titles of English articles that have a lead picture |
| The picture a shared link shows | The home page: `public/og.jpg`. An article: its own picture under `public/og-frame.png`, laid over it by `card()` in `src/worker/api.ts` with Cloudflare Images (the `IMAGES` binding in `wrangler.jsonc`); the tags are set in `src/worker/wiki.ts` and `src/worker/home.ts` |
| The home page (the hero that shows an article becoming an episode, the steps, the line-up and the show styles) | `src/worker/home.ts` (the page, `DEMO` and `TRY` for the hero, and how each visit's ten articles are picked); "The home page" in `src/client/client.css` |
| How the episode is shared, or the words sent with the link | `src/client/Share.tsx` (`ShareLink`, `POST`) |
| The look of the bar, TV, chapter thumbnails and control room | `src/client/client.css` (all classes start with `wtv-`). It follows Codex, Wikimedia's design system: keep to the colour, type and control rules at its top so the app still looks like Wikipedia made it. |
| The keys in the player's panel, and what is in its ☰ menu | the `.wtv-transport` block and `TvMenu` in `src/client/Episode.tsx`; "The player's panel" and "The menu" in `src/client/client.css` |
| The pictures on the chapter thumbnails (classes named `print`) | `developStills()` and `printStill()` in `src/client/Episode.tsx`; `still()` in `src/worker/api.ts`; `stillPrompt()` in `src/shared/show.ts`; `STILL_MODEL` in `src/worker/llm.ts` |
| How the next part is prepared, and the break that asks to go on | `joinNext()`, `gate()`, `takeBreak()` and `goOn()` in `src/client/broadcast.ts`; `BREAK_WAIT_MS` there is how long the session is held. See "parts" in `docs/EPISODES.md`. |
| What plays after an article's last part | `relatedArticle()` in `src/client/upnext.ts`; `joinNext()` in `src/client/broadcast.ts`. See "parts" in `docs/EPISODES.md`. |
| How the TV fits a screen: 9:16 or 16:9, and the computer, tablet, phone and sideways layouts | `UPRIGHT` in `src/client/Episode.tsx`; "Tablets: the computer's TV, smaller" and the sideways-phone block at the end of `src/client/client.css` |
| The welcome card on a first visit | `src/client/Intro.tsx`; its preview frame is `public/intro-preview.jpg` |
| Which Wikipedia parts are kept or replaced | the `HTMLRewriter` handlers in `src/worker/wiki.ts` |
| How many free episodes a visitor gets, or no limit | `ACCESS.freeEpisodes` in `src/shared/config.ts` (or the `FREE_EPISODES` variable) for one visitor, `ACCESS.freeEpisodesPerAddress` for one address; the counts are `tally()` and `addressCount()` in `src/worker/access.ts`. See "Busy GPUs and free episodes" in `README.md`. |
| How many more free episodes signing in gives, or no signing in | `ACCESS.signedInEpisodes` in `src/shared/config.ts` (0 turns it off) and the `SIGN_IN_CLIENT_ID` / `SIGN_IN_CLIENT_SECRET` secrets (none turns it off); the count is `extraCount()` in `src/worker/access.ts`, and the way to Reactor's sign-in and back is `src/worker/signin.ts`. See "Signing in" in `README.md`. |
| What the TV asks for after the free episodes, and what it says when every GPU is busy | `SignInCard`, `KeyCard` and `BusyCard` in `src/client/Gate.tsx`; `refuse()` in `src/client/Episode.tsx` picks the card |
| How long the TV waits for a GPU, and how often it asks again | `ACCESS.retrySeconds`, `slowSeconds` and `giveUpSeconds` in `src/shared/config.ts`; `openSession()` in `src/client/Episode.tsx` |
| The "Busy right now" notice before Watch is pressed | `markBusy()` and `report()` in `src/worker/capacity.ts`; the bar's tag in `src/client/App.tsx`; `.wtv-home-busy` in `src/worker/home.ts` |
| Usage analytics (PostHog): turn on, add events, or remove | `POSTHOG_KEY` secret; `track()` and the event list in `src/client/analytics.ts`; the `/ingest` proxy in `src/worker/analytics.ts` |

Read `docs/EPISODES.md` before changing the planner, the director or the
episode loop: it explains the data at every step and why it is shaped that way.

## Rules

Keep these when you change the app. Each one has a reason.

- **Keys stay on the server.** `REACTOR_API_KEY` is a Worker secret (`.dev.vars` locally) and only code in `src/worker/` reads it. Never send it to the browser or commit `.dev.vars`.
- **One way to get a video session.** `token()` in `src/worker/access.ts` swaps a key for a short-lived token that allows one `reactor/pika-h3-flex` session, limited by `TOKEN_LIMIT` and by the free episodes for the day: the visitor's (a cookie) and their address's (kept in the `EPISODES` store, which is what stops a script that sends no cookies), and for a signed-in visitor, their extra ones (kept per person in the same store). Don't add another path, and keep the address's count: without it anyone can take sessions on the owner's account.
- **A visitor's own Reactor key stays out of the page.** After the free episodes, a visitor may add their own key (`saveKey()` in `src/worker/access.ts`). It lives in an `HttpOnly`, `SameSite=Strict` cookie for `/api/` only, and the Worker uses it for nothing but `token()`. Never store it on the server, log it, put it in `localStorage`, or send it in an analytics event.
- **Signing in names the visitor, and nothing more.** Signing in with Reactor (`src/worker/signin.ts`) is Reactor's own sign-in acting for the site, through the OAuth application Reactor registers for it (`SIGN_IN_CLIENT_ID`, `SIGN_IN_CLIENT_SECRET`). It gives more free episodes on the owner's key; it never puts a visitor's episodes on their own account (that is their own key, above), and it asks Reactor for no access to the visitor's account. The Worker asks Reactor who the visitor is once, drops the token, and keeps only a keyed hash of their Reactor user ID, in a signed cookie and in the key of the count in the `EPISODES` store. Never store a token, the email or the user ID, never send the hash to analytics, and keep the count in this app's store, not at Reactor. Keep the `state`, PKCE, `iss` and `safeReturn()` checks: they are what stop a made-up sign-in and a way back to another site, and `tests/signin.test.mjs` and `npm run smoke` check them.
- **No GPU free is not an error.** Reactor answers `429` when it has no capacity. The TV waits and asks again a few times (`openSession()` in `src/client/Episode.tsx`), then shows the busy card (`src/client/Gate.tsx`). It is separate from the free episodes (`src/worker/access.ts`): `src/worker/capacity.ts` only moves the "Busy right now" notice, and must never change a visitor's count. Keep the waits long and the attempts few: each one counts against the account's sessions per minute.
- **Language-model routes are guarded.** Every `POST /api/…` route passes `guard()` in `src/worker/api.ts` first: it answers this site's own pages only and is limited by `API_LIMIT`. These routes spend the account's AI credits, so a new one goes behind the same check (`src/worker/index.ts`).
- **One request makes an episode.** The page asks `POST /api/episode` once, and the Worker plans, edits and directs the whole part, streaming each piece as it is ready. Don't add a route the browser calls per chapter, and don't have the browser build a model's request: a kept answer is found by the text of its request, which only the Worker writes.
- **The production line stays out of React.** `src/client/broadcast.ts` imports nothing from React, the page or the video SDK; what it needs comes through `Stage`. Keep it that way, so `npm test` can run it.
- **Crawlers stay on the home page.** `public/robots.txt` keeps them off `/wiki/` and `/api/`: an article page plans an episode when it loads, and a `?watch=` link starts a video session. Keep it when you copy the app.
- **One place picks the language model:** `src/worker/llm.ts`. Route every text call through `llmCall()`, every call that looks at a picture through `visionCall()`, and the chapter thumbnails' pictures through `stillCall()`. The first two fall back (a Workers AI model to `GATEWAY_FALLBACK` first, everything to Workers AI in the end) if the provider fails, so the app keeps working; a thumbnail whose picture can't be drawn keeps showing the chapter's text.
- **The facts come from the planner.** The script editor (`edit()` in `src/worker/api.ts`) may reorder chapters and reword their lines once, before filming, but keeps each chapter's facts; after that, the director only fills in shot fields and `assemblePrompt()` adds the line as written. Don't let any other model rewrite a line, and don't make chapter 1 wait for the editor.
- **No pictures of people go to the video model.** It copies faces. `checkPictures()` in `src/worker/api.ts` checks every article picture, in parallel with planning so it adds no time; the only face sent is the host's own, caught from an earlier clip.
- **Serious topics are decided first.** `judge()` runs before planning, and a serious topic gets planner instructions with no comedy in them. Don't merge this into one prompt: small models ignore "be funny, except when…". The same call decides whether the topic is fit for children: a style marked `forChildren` in `VIBES` (Animated, Bedtime story) plays any other topic as a plain documentary (`PLAN_PLAIN`). Mark a new children's style the same way.
- **Respect Wikipedia.** `src/worker/wiki.ts` keeps `/wiki/` links in the app, sends everything else to wikipedia.org, and keeps Wikimedia's logos off the page. `src/shared/credit.ts` holds what the app owes Wikipedia; keep all of it:
  - **Credit every episode.** The text is CC BY-SA 4.0, and an episode is an adaptation of it. The end card links the article, its history (its authors) and the license, and says the episode is changed and shared under the same license. A downloaded file carries `creditLine()` in its corner. Keep the attribution in the footers and the README too.
  - **Never claim to be Wikipedia.** "Wikipedia" is the Wikimedia Foundation's trademark. Name it to say where the text comes from ("from the Wikipedia article"), never as the app's name, tag line or headline ("This is Wikipedia" is out), and keep the hatnote above every page and the `INDEPENDENT` line.
  - **Only Commons pictures.** `isCommons()` keeps files kept on one edition (often non-free posters, logos and covers) away from the video model and `/api/image`.
  - **Go easy on Wikipedia's servers.** Keep the proxy's hour-long edge cache and a `User-Agent` that names the site and a way to reach its owner (`APP.userAgent`).
- **Keep the credits.** Keep the "powered by Reactor" credit (`src/client/PoweredBy.tsx` and the footer in `src/worker/wiki.ts`) and the Remix panel (`src/client/Remix.tsx`) unless the user asks you to remove them. Add the user's names to `APP.credits` in `src/shared/config.ts` if they want; keep the original ones. Keep `NOTICE`.
- **Analytics are the owner's, and off by default.** PostHog loads only when the Worker has a `POSTHOG_KEY` secret. Never put a key in a tracked file: a copy of the code would send its visitors' events to someone else's project. Send events with `track()`, list each one at the top of `src/client/analytics.ts`, and never put an API key, a session token or anything a visitor typed in an event.
- **Schemas stay out of the page's script.** The zod schemas are in `src/shared/schemas.ts`, and only code in `src/worker/` imports it. The browser imports `src/shared/show.ts`: a schema written there sends zod and every field's instructions to each visitor (about 95 kB of script).
- **Check before you finish.** Run `npm run check`, `npm test` and `npm run smoke`.
