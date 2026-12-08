# How an episode is made

This is the pipeline that turns a Wikipedia article into a live episode. Most of
it is not about Wikipedia: swap the source and keep the rest to make a show out of
news, recipes, docs, product pages or anything else with text and pictures.

```
article ──► digest ──► seriousness ──► plan ──► for each chapter:
(article.ts)            (api.ts)       (api.ts)    choose format ──► director ──► assemble prompt ──► enqueue ──► plays
                                                   (Episode.tsx)     (api.ts)     (show.ts)            (Episode.tsx)
```

Two LLM steps (plan, director) prepare the episode; one real-time video model
(Pika H3 Flex on Reactor) films it. The LLM steps are cheap and fast on purpose:
they run while the viewer is already watching.

## 1. The source: article and digest

`fetchArticle()` in `src/worker/article.ts` gets:

- the plain text, split into sections (`Section`: index, level, heading, text);
- the pictures, with their captions and the section each one sits in (`Picture`).

`digest()` cuts that down to what the planner reads (about 9,000 characters: the
lead, then the start of each section, each labelled `[section N]`). The pictures
are listed as `[picture N] section S: caption`.

**To use another source**, write a function that returns the same `Article` shape
(title, description, sections, pictures with `src` URLs the browser can fetch) and
call it from `plan()` in `src/worker/api.ts`. Nothing after this step knows the
content came from Wikipedia, except the `heading` used to highlight the section
on the page.

## 2. Seriousness, before planning

`isSerious()` in `src/worker/api.ts` decides whether the topic may be funny:

1. `looksSerious()` (a keyword check in `src/shared/show.ts`) catches the obvious
   cases: genocide, massacres, war crimes, victims, and so on.
2. Otherwise a short classifier call (`SENSITIVITY_SYSTEM`, `SensitivitySchema`)
   answers `{ serious, why }`. On any error it answers serious.

A serious topic ignores the chosen show style, and `planSystem(true)` leaves the
comedy instructions out of the planner's prompt entirely. Keep this as its own
step: in testing, a small model given one prompt with "be funny, except for
serious topics" made a comedy about a Holocaust victim.

## 3. The plan

One structured call: `PLAN_SYSTEM` (`planSystem()`), `planMessage()`, and
`PlanSchema` in `src/shared/show.ts`. The model returns:

| Field | What it is |
| --- | --- |
| `show` | A made-up show name for this episode. |
| `format` | The TV format, e.g. "nature documentary". |
| `bible` | The fixed look and sound, repeated into every clip: the host (name, looks, wardrobe, voice), the set, the visual style, the music. The video model remembers nothing between clips, so this is how the host stays the same person. |
| `chapters[]` | 6 to 9 chapters, in order. |

Each chapter (`ChapterSchema`):

| Field | What it is |
| --- | --- |
| `section` | Which article section it explains (0 = the introduction). |
| `title` | The on-screen chapter title. |
| `beat` | What we see: one visual action that fits in one clip. |
| `line` | The one thing the host says: a true fact from that section. It is spoken word for word and shown as captions. |
| `picture` | An article picture to use as a reference, or `null`. |
| `cut` | `true` for a new scene, `false` to continue the previous shot. |

The planner gets the show style (`VIBES[vibe].hint`) as one sentence. To add a
style, add an entry to `VIBES`.

## 4. Choosing each clip's format

`prepare()` in `src/client/Episode.tsx` picks how each chapter is filmed:

| Chapter | Pika H3 Flex mode | What is sent |
| --- | --- | --- |
| A cut, with a picture | Ref2VA, fresh | the picture as `reference_images[0]` (`<Picture 1>`) |
| A cut, no picture | T2VA (text only) | the prompt |
| Continues the previous shot | Ref2VA, latent continuation | `continue_from_clip_id` + `continue_mode: "latent"` (the previous clip becomes `<Video 1>`), plus the picture if any |

A continuation must wait until the clip it continues has been built; a cut does
not. The `ClipFormat` type carries this choice to the director.

## 5. The director

`/api/director` runs one structured call per chapter (`DIRECTOR_SYSTEM`,
`directorMessage()`, `ShotSchema`). The model does **not** write the video prompt
directly. It returns fields:

| Field | What it is |
| --- | --- |
| `subject` | What the reference picture shows and what to keep (only with a picture). |
| `summary` | One sentence. |
| `shot` | The shot: who and what, where, light, one action, one camera move. No spoken words. |
| `delivery` | Who says the line and how ("the narrator says off-screen in a hushed voice"). |
| `soundscape` | Ambience and sounds. |
| `music` | The bible's theme, described the same way each time. |

`assemblePrompt()` in `src/shared/show.ts` builds Pika H3 Flex's exact prompt
format from those fields, and inserts the plan's `line` itself, as
`(S1), <d>[English] …</d>`. This is deliberate:

- small models write fields reliably, and mangle long formatted prompts;
- the facts come from the plan, so the director cannot change them.

The director also sees the last few prompts (`EPISODE.recentPrompts`) so
continuing shots stay consistent.

If the director fails, `fallbackPrompt()` in `Episode.tsx` builds a plain prompt
from the chapter and the bible, so the episode never stops.

## 6. Filming and playback

`send()` in `src/client/Episode.tsx` uploads the picture once per session
(through `/api/image`, which only fetches from Wikimedia) and calls `enqueue` on
`reactor/pika-h3-flex`. The session runs with autoplay on and
`set_flush_on_clip_end` off, so built clips play one after the other and the last
frame holds if the next clip is late. The model streams picture and sound over
WebRTC; the app never splices video.

The loop keeps `EPISODE.clipsAhead` clips queued ahead of the one on air, and
writes the next chapter's prompt while earlier clips are built.

## Timing

Measured on the deployed Worker:

| Step | Gemini 2.5 Flash Lite (Cloudflare AI Gateway) | Workers AI fallback (gpt-oss-20b) |
| --- | --- | --- |
| Seriousness + plan | 3-9 s | 17-39 s |
| Director, per chapter | 1.3-1.6 s | 3 s typically, up to 48 s; a retry covers bad output |
| Pika H3 Flex, 10 s clip | 7-8 s to build | same |
| First picture after Watch | 11-14 s | 30-60 s |

A 10-second clip builds in 7 to 8 seconds, so two clips ahead are enough for
playback without gaps. If you lengthen clips or use a slower model, raise
`EPISODE.clipsAhead`.

## Models

`src/worker/llm.ts` picks the LLM from the model id (`PLAN_MODEL`,
`DIRECTOR_MODEL` in `wrangler.jsonc`):

- `@cf/…`: Workers AI.
- `google/…`: Gemini through Cloudflare AI Gateway, on the same AI binding. It is
  paid with AI Gateway credits or a Google key stored in the gateway.
- With `AI_GATEWAY_API_KEY`: the same ids through Vercel AI Gateway.

Every call goes through `llmCall()`, which retries once on Workers AI if the
gateway fails. In `npm run dev`, send `"model"` in the body of `/api/plan` or
`/api/director` to try another model without changing the configuration.

## Ideas for forks

- **Another source.** Replace `fetchArticle()`: a news feed, a recipe site, your
  product docs, a GitHub README. Keep the `Article` shape.
- **Another show.** Change `VIBES`, the planner's rules in `PLAN_INTRO` and
  `PLAN_RULES`, or the host in the bible.
- **Your own pictures.** Anything with a public image URL can be a reference
  picture; change the allow-list in `image()` in `src/worker/api.ts`.
- **Longer episodes.** Ask for more chapters in `PlanSchema` and the planner's
  rules; raise `EPISODE.clipsAhead` if clips take longer to build than to play.
