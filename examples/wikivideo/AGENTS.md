# Instructions for coding agents

Wikivideo turns Wikipedia articles into live TV episodes made in real time by
Pika H3 Flex on Reactor. It is one Cloudflare Worker (`src/worker/`) plus a
browser client (`src/client/`) that the Worker injects into proxied Wikipedia
pages. People fork it, often by asking an agent like you to do it. This file is
the playbook.

## Fork and deploy

Do these in order. Ask the user before step 6 (it deploys to their account).

1. **Copy the example out of the cookbook** (skip if you are already in a copy):

   ```bash
   npx degit reactor-team/reactor-cookbook/examples/wikivideo my-wikivideo
   cd my-wikivideo
   ```

2. **Install.** Node.js 22 or later (`mise install` reads `mise.toml`).

   ```bash
   npm install
   ```

   npm may ask to approve install scripts; `package.json` already allows
   `workerd` and `esbuild` (`allowScripts`), which Wrangler and Vite need.

3. **Secrets.** Ask the user for their Reactor API key (`rk_…`, from
   https://reactor.inc under API Keys). Write it to `.dev.vars`, never to a
   tracked file:

   ```bash
   cp .dev.vars.example .dev.vars   # then set REACTOR_API_KEY=rk_…
   ```

   No LLM key is needed: the planner uses the Cloudflare account through the
   `AI` binding (see "The LLM" below).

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
   ```

   `npm run smoke` checks the proxy, the token, the planner and the director
   without opening a video session. Then open http://localhost:5173 and press
   **Watch** on an article: the first picture should come within about 15 s (or
   about a minute on the Workers AI fallback).

6. **Deploy** (after the user agrees):

   ```bash
   npx wrangler secret put REACTOR_API_KEY
   npm run deploy
   npm run smoke -- https://<worker>.<subdomain>.workers.dev
   ```

7. **Make it theirs.** Set `APP.name`, `APP.sourceUrl`, `APP.degitPath` and
   `APP.userAgent` in `src/shared/config.ts` (Wikimedia requires a User-Agent that
   names the site), and change the Worker `name` in `wrangler.jsonc`.

## Where to change things

| The user wants | Change |
| --- | --- |
| A different name, links, pacing | `src/shared/config.ts` |
| New show styles | `VIBES` in `src/shared/show.ts` |
| Different planning or tone | `PLAN_INTRO`, `PLAN_FUNNY`, `PLAN_SERIOUS`, `PLAN_RULES`, `PlanSchema` in `src/shared/show.ts` |
| Different shots | `DIRECTOR_SYSTEM`, `ShotSchema`, `assemblePrompt()` in `src/shared/show.ts` |
| Another content source (news, recipes, docs) | `fetchArticle()` and `digest()` in `src/worker/article.ts`; keep the `Article` shape. See `docs/EPISODES.md`. |
| Another LLM or provider | `src/worker/llm.ts`, and `PLAN_MODEL` / `DIRECTOR_MODEL` in `wrangler.jsonc` |
| The page-to-TV animation | `src/client/transitions.ts` |
| The look of the bar, TV and guide | `src/client/client.css` (all classes start with `wv-`) |
| Which Wikipedia parts are kept or replaced | the `HTMLRewriter` handlers in `src/worker/wiki.ts` |

Read `docs/EPISODES.md` before changing the planner, the director or the
episode loop: it explains the data at every step and why it is shaped that way.

## Rules

- `REACTOR_API_KEY` is a Worker secret (`.dev.vars` locally); only `src/worker/` reads it. Never send it to the browser, never commit `.dev.vars`.
- Session tokens are minted only in `token()` in `src/worker/api.ts`, scoped to `reactor/pika-h3-flex` and one session, and rate limited by the `TOKEN_LIMIT` binding. Keep that the only auth path.
- `src/worker/llm.ts` is the one place that picks the LLM. `@cf/` models run on Workers AI; `google/…` ids go through Cloudflare AI Gateway over the `AI` binding (unified billing or a stored provider key); the optional `AI_GATEWAY_API_KEY` switches those ids to Vercel AI Gateway. Every call goes through `llmCall()`, which retries once on Workers AI if the gateway fails.
- The planner returns structured chapters; the director returns structured shot fields, and `assemblePrompt()` builds the Pika H3 Flex prompt with the plan's spoken line inserted verbatim. Do not let an LLM rewrite the facts.
- Seriousness is decided before planning (`isSerious()`: a keyword check, then a classifier). A serious topic overrides the show style and uses a prompt with no comedy instructions. Do not move that rule back into a single prompt: small models ignore it.
- The episode loop is in `src/client/Episode.tsx`: autoplay on, `set_flush_on_clip_end` off, `EPISODE.clipsAhead` clips queued ahead. A cut starts a fresh clip (Ref2VA with the article photo, or T2VA); a continuing shot sends `continue_from_clip_id` with `continue_mode: "latent"` and waits for that clip to be built.
- `src/worker/wiki.ts` keeps `/wiki/` links relative, points every other Wikipedia path at wikipedia.org, drops MediaWiki's scripts, and keeps Wikimedia's logos and marks out of the page. Wikipedia text is CC BY-SA: keep the attribution in the footer and the README.
- Keep the "powered by Reactor" credit (`src/client/PoweredBy.tsx`, the footer credit in `src/worker/wiki.ts`) and the Remix panel (`src/client/Remix.tsx`) unless the user asks to remove them. Keep `NOTICE` (Apache-2.0, and the MIT notice for the adapted DreamVerse Harness rules).
- Before you finish, run `npm run check` and `npm run smoke`.
