# Workspace instructions

- The app is one Cloudflare Worker (`src/worker/`) plus a client (`src/client/`) that the Worker injects into Wikipedia pages. `npm run dev` runs both in workerd; `npm run check` type-checks the Worker and the client separately (`tsconfig.worker.json`, `tsconfig.client.json`).
- `REACTOR_API_KEY` and `AI_GATEWAY_API_KEY` are Worker secrets (`.dev.vars` locally). Only `src/worker/api.ts` reads them. Never send a raw key to the browser or commit `.dev.vars`.
- Session tokens are minted in `token()` in `src/worker/api.ts`, scoped to `reactor/pika-h3-flex` and one session, and rate limited by the `TOKEN_LIMIT` binding. Keep that the only auth path.
- `src/worker/wiki.ts` proxies Wikipedia through `HTMLRewriter`. Keep `/wiki/` links relative, point every other Wikipedia path at wikipedia.org, drop MediaWiki's scripts, and keep Wikimedia's logos and marks out of the page. Set a `User-Agent` that names the deployment (`src/worker/article.ts`).
- Prompts live in `src/shared/show.ts`. The planner returns structured chapters; the director returns structured shot fields, and `assemblePrompt()` builds the Pika H3 Flex prompt with the plan's spoken line inserted verbatim. Do not let an LLM rewrite the facts.
- Seriousness is decided before planning (`isSerious()` in `src/worker/api.ts`: a keyword check, then a classifier). A serious topic overrides the show style and uses a prompt with no comedy instructions. Do not move that rule back into a single prompt: small models ignore it.
- The episode loop is in `src/client/Episode.tsx`: autoplay on, `set_flush_on_clip_end` off, two clips queued ahead. A cut starts a fresh clip (Ref2VA with the article photo, or T2VA); a continuing shot sends `continue_from_clip_id` with `continue_mode: "latent"` and waits for that clip to be built.
- The page-to-TV animations are in `src/client/transitions.ts` and animate the real page (`#wv-page`) with the Web Animations API. All client CSS is prefixed `wv-` so it does not collide with Wikipedia's styles.
- Keep the "powered by Reactor" credit (`src/client/PoweredBy.tsx`, the footer credit in `src/worker/wiki.ts`) linking to reactor.inc.
