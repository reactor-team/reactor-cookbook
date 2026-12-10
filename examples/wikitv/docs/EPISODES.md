# How an episode is made

These are the steps from a Wikipedia article to a live episode. Only the first
step knows about Wikipedia. Replace it, and the same steps make a show out of
news, recipes, product docs, or anything else with text and pictures.

```
article ─► summary ─► serious? ─► plan ─► script edit ─► for each chapter: shot type ─► director ─► prompt ─► film ─► play
article.ts            api.ts      api.ts   api.ts                         Episode.tsx  api.ts      show.ts   Episode.tsx
```

Three quick language-model calls prepare the episode: the **planner** (once),
the **script editor** (once, while chapter 1 is filmed) and the **director**
(once per chapter). Pika H3 Flex, a real-time video model on
Reactor, films it. The language-model calls are small and fast on purpose,
because most of them run while the viewer is already watching.

## 1. The article

`fetchArticle()` in `src/worker/article.ts` returns an `Article`:

- the text, split into sections (`Section`: number, level, heading, text);
- the pictures, with their captions and the section each one is in (`Picture`).

`digest()` shortens it to what the planner reads: about 9,000 characters, made of
the introduction and the start of each section, each marked `[section N]`.
Pictures are listed as `[picture N] section S: caption`.

**To use another source,** write a function that returns the same `Article`
shape (title, description, sections, and pictures with public image URLs), and
call it in `plan()` in `src/worker/api.ts`. The later steps don't know where the
content came from.

## 2. Is the topic serious?

`isSerious()` in `src/worker/api.ts` decides whether the episode may be funny:

1. `looksSerious()` in `src/shared/show.ts` looks for clear words such as
   "genocide", "massacre" or "war crimes".
2. If none are found, a short model call (`SENSITIVITY_SYSTEM`,
   `SensitivitySchema`) answers `{ serious, why }`. If the call fails, the topic
   counts as serious.

For a serious topic, the show style the viewer picked is ignored, and
`planSystem(true)` gives the planner instructions with no comedy in them at all.
This is a separate step for a reason: a small model given a single prompt that
says "be funny, except for serious topics" still made jokes about a real victim.

## 3. The plan

The planner is one call with a fixed answer format (a schema): `planSystem()`
and `planMessage()` in `src/shared/show.ts`, and `PlanSchema` in
`src/shared/schemas.ts`. It returns:

| Field | What it is |
| --- | --- |
| `show` | A made-up name for this episode's show. |
| `format` | The kind of show, for example "nature documentary". |
| `bible` | The look and sound that stay the same all episode: the host's name, looks, clothes and voice, the set, the style, the music. The video model remembers nothing between clips, so every clip repeats it. |
| `voice` | The host's voice as one phrase: who speaks (gender, age), their role in the show ("a West Coast rapper"), pitch, timbre, pace, accent, and the delivery: how they perform every line ("rapping every line in a laid-back, rhythmic flow that rides the beat"). Each show style in `VIBES` has its own `delivery`, which the planner ends the voice with; a serious episode always gets a calm, measured one. The app puts the voice in every clip word for word, so neither the voice nor the performance drifts. |
| `hook` | The most surprising true thing in the article, and the question it raises. Written first: chapter 1 opens on it, the episode is its answer, and the close lands it. The app doesn't use this field itself. |
| `facts` | The facts the episode teaches, one per chapter, as plain statements with no style, written before any narration. The first says what the subject is, where and when. Each line then tells its fact in the host's voice, so a style can change how a fact is said but not drop it. The script editor checks each rewritten line against its chapter's fact, so `/api/plan` keeps the list only when it has exactly one fact per chapter. |
| `story` | The episode's through-line in a sentence or two: the hook, how it builds, the payoff. Written before the chapters so the lines read as one story, not a list. |
| `narration` | The whole voiceover as one paragraph, one passage per chapter, written before the chapters. Each chapter's `line` is its passage copied: a small model writing one line per chapter makes separate soundbites, but a paragraph written in one go flows as a story. The app doesn't use this field itself. |
| `chapters` | The chapters, in order. |

Each chapter (`ChapterSchema`):

| Field | What it is |
| --- | --- |
| `section` | The article section it covers (0 is the introduction). |
| `dark` | `true` for a war, a dictatorship, a disaster, deaths and the like. Those chapters get a plain title and no jokes, even in a funny episode. |
| `title` | The chapter title shown on screen. |
| `beat` | What we see: the thing the line explains, as one action that fits in one clip. When the host is off screen it is B-roll, and it starts with the kind of shot: a drone flyover, an unlabeled map with a push in, a macro close-up, a time-lapse, archive-style film, a reenactment. |
| `line` | What the host says: this chapter's passage of the narration. It picks up from the previous line, tells one true fact from that section, and ends by rounding off its scene (what the fact meant or led to). The last chapter rounds off the episode: it answers the cold open and ends on the host's own goodbye. It is spoken as written and shown as captions. `fitLine()` shortens a line over 34 words at a clause end, since the Workers AI fallback often writes 30 or more, and makes sure it ends with `.`, `?` or `!`. |
| `picture` | An article picture to use, or `null`. Never a picture of a person. |
| `host` | `true` if the host is on screen in this chapter (the first, and about a third of the rest); `false` if we only hear them over the subject. |
| `cut` | `true` starts a new scene; `false` continues the previous one. |
| `music` | How music is used in the clip: `theme` (the theme in full, for the opening and the close), `under` (the theme's instruments playing steadily under the voice, most chapters), `build` (rising toward a reveal), `in-scene` (music played on screen, like a band, with no score), or `none` (the scene's own sounds, at most one or two quiet moments an episode). `musicCue()` turns a theme or a build on a dark chapter into a restrained `under`, and picks a cue for plans made before the field existed. |

The episode's length follows the article. `episodeLength()` in
`src/worker/article.ts` allows about three chapters per four sections with real
text (400 characters or more), between `EPISODE.minChapters` and
`EPISODE.maxChapters` (9 and 15). The planner is asked for a range ending at
that number, reads more of a longer article (`digestBudget()`), and a plan
that runs over is cut before its sign-off. A stub makes a two-minute episode
(nine 12-second clips); a long article, three minutes. The cap is on purpose:
asked for 20 or 30 chapters, the planner stops telling a story and tours the
article's sections, transport and twin towns included.

The planner is told to think like someone who makes short videos for a living:
find the hook, open on it, tell the article as a story with a set-up, a build,
a turn and a payoff, skip what is dry however much room the article gives it,
and close on the one thing a viewer would tell a friend.

The show style reaches the planner as three parts of `VIBES[vibe]`: the `hint`
(the format, its host, and its moves: how it opens, hands over, reveals and
signs off), the `broll` (the footage that format's crew shoots) and the
`delivery`. The moves give the episode its shape, each used once and each
carrying a real fact; a move in every line stops being one. The style
shapes the host and the staging, never the content: every episode's job is to
explain the subject. The planner is told to teach one concrete thing per line
(a mechanism, a cause, a number, a comparison), to avoid hype words and filler,
and to keep the irreverence in how a fact is put, with three example lines.
Small models follow examples and the schema's field descriptions more closely
than rules, so the most important instructions are in both places.

While the planner works, `checkPictures()` in `src/worker/api.ts` shows every
article picture to Gemini Flash Lite and asks what kind of picture it is
(`PICTURE_KINDS` in `show.ts`). Only photos of places, objects and animals, and
artwork without people, are used; pictures of people, maps, flags, charts and
logos are dropped. The checks run in parallel with planning, so they add no
time: a picture that isn't checked when the plan is ready is skipped. A
portrait is the worst case: the video model copies the face, and a dictator's
photo in a history chapter can turn the host into the dictator.

### B-roll

Every chapter without the host on screen is B-roll, and `PLAN_RULES` gives the
planner an editor's kit for it: where it is (an unlabeled map or globe, a view
from orbit), the place itself (a drone flyover, a top-down aerial), time
passing (a time-lapse), the detail (a macro close-up), the past (a
reenactment, archive-style film), how it works (a demonstration, a scale
model) and the scale. An episode uses at least five kinds, never the same one
twice in a row, plus the kinds its show style lists. The director then writes
each kind by its craft: an aerial's height and flight path, a film stock, a
macro's sliver of focus.

Maps are filmed as real things with no lettering on them, because the video
model garbles text. Charts, diagrams, overlays and tickers are still out, and
so are map *pictures* from the article as references. The one screen allowed
is a studio's wall behind the host, below.

### The host on screen

A chapter with the host on screen is never a talking head. Its beat says two
things, and the director's rules ask for the same two:

- **What is behind the host is what the line is about.** On location it is the
  real place, on the spot. In a studio format it is the set's wall: a
  wall-sized map or weather map with no lettering, or a video wall playing
  footage of the place or a fly-through of it, pictures only. The bible says
  the wall is there; each chapter says what it shows, so it changes from clip
  to clip while the rest of the set stays the same.
- **The host does something with it.** One action through the 12 seconds:
  walking through the scene while the camera moves with them, picking the
  thing up, stepping across to the map and pointing into it. They keep their
  face to the camera while they speak.

`planMessage()` and `directorMessage()` repeat this at the end of the request,
because a rule in the middle of the system prompt was not enough for the
Workers AI fallback: it kept parking the host at the desk. In a dark chapter
the host stands or walks slowly and handles nothing for effect.

### Language

An article from another Wikipedia (`?lang=cs`) gets an episode in its own
language. `languageName()` turns the edition's code into the language's English
name. The planner and the script editor write everything that is said or shown
as text (show name, titles, lines) in that language, and keep `format`,
`bible`, `voice` and every `beat` in English, because those are instructions
for the video model. The director writes its fields in English too, and
`spokenLine()` tags the line with the language, `<d>[Czech] …</d>`, which is
how MiniMax H3 is told what to speak. Its model card lists Arabic, Chinese,
English, French, German, Italian, Japanese, Korean, Portuguese, Russian and
Spanish as stable and other languages as supported "to varying degrees".
`spokenWords()` measures a line in a language written without spaces.

## 3b. The script editor

The planner writes the facts, the shots and a first voiceover in one call, and
a small model doing all that at once strings the facts together in the article's
order, with links that aren't true ("Which brings us to...", "Long before
that...") and teaser fragments to fill the word count ("Which led directly to
the streets of Naples."). Read one after another, the lines sound like a list.

So once the plan is ready, the client sends it to `/api/script`: `SCRIPT_SYSTEM`
and `scriptMessage()` in `src/shared/show.ts`, and `ScriptSchema` in
`src/shared/schemas.ts`. The editor works
like a head writer reading the script aloud with the shots in front of them:

- It gets each chapter's fact and shot, not its draft line: with the drafts in
  front of it, Flash-Lite copied them almost word for word.
- It sets the running order as a few segments (where it came from, how it
  works, how it lives, what people made of it), with time moving forward, and
  picks the chapter that makes the best close.
- It writes the voiceover again as one continuous piece, with a `[N]` marker
  before each chapter's passage, rather than one line at a time, so every
  passage follows from the one before for a true reason: the next moment, the
  next place, a consequence, a contrast, a callback, or a presenter's question
  when the episode turns to a new thread.

`checkScript()` splits the voiceover at its markers and keeps a chapter's draft
if its passage came back too short or too long; it rejects an order that misses
a chapter. `applyScript()` in `Episode.tsx`'s `takeEditedScript()` reorders the
chapters and puts in the new lines: a chapter that was to continue the shot
before it starts a new scene if another chapter now comes first, and the theme
music follows whichever chapter closes.

Chapter 1 is being filmed while the editor works, so it keeps its place and its
line. Chapter 2 waits for the edit, which takes 2-4 s on Gemini 3.5 Flash-Lite,
well inside the time chapter 1 takes to film and play; after `SCRIPT_WAIT_MS`
(12 s), or on any error, the episode keeps the planner's script.

The facts still come from the planner: the editor is told to keep each
chapter's names, numbers and dates and add none. The director never rewrites a
line.

## 4. The shot type

`prepare()` in `src/client/Episode.tsx` decides how each chapter is filmed.
Pika H3 Flex has two ways to make a clip: from text alone (it calls this
**T2VA**), or from text plus reference pictures or video (**Ref2VA**).

| Chapter | How it is filmed |
| --- | --- |
| New scene with a picture | Ref2VA, with the picture as `<Picture 1>` |
| Host on screen, face already caught | Ref2VA, with the host's face as `<Picture 1>` and any article picture as `<Picture 2>` |
| New scene without a picture | T2VA, text only |
| Continues the previous scene | Ref2VA that extends the previous clip (`continue_from_clip_id`, `continue_mode: "latent"`), so motion and sound carry on. The previous clip is `<Video 1>`. |

A continuing scene has to wait until the clip before it is ready; a new scene
doesn't. The `ClipFormat` type passes this choice to the director.

## 5. The director

The director (`/api/director`) is one call per chapter: `DIRECTOR_SYSTEM`,
`directorMessage()` and `ShotSchema`. It does not write the video prompt itself.
It fills in fields:

| Field | What it is |
| --- | --- |
| `subject` | What the reference picture shows, and what must look the same (only with a picture). |
| `summary` | One sentence about the clip. |
| `shot` | Who and what is on screen, where, the light, one action, one camera move. No spoken words. |
| `manner` | How the line is performed in this clip, within the voice's delivery: "to camera, deadpan", "rapping on the beat with a cool nod". The director sees the voice so its manner never works against it. `spokenLine()` drops camera directions from an off-screen line. |
| `soundscape` | Ambience, physical sounds and non-verbal human sounds. No speech or music. |
| `music` | Background music for the clip's music cue, the way MiniMax H3 expects it: the bible's theme instruments by name, the part each plays, the tempo and rhythm, and how the volume changes, no mood words, and `N/A` for no music. It plays from the first second to the last. Music played on screen goes in the shot instead. |

`assemblePrompt()` in `src/shared/show.ts` turns these fields into Pika H3
Flex's prompt format and adds the planner's `line` and `voice` itself. Two reasons:

- small models fill in short fields reliably, but make mistakes in long,
  strictly formatted prompts;
- the facts come from the planner, so the director can't change them.

The spoken part is written by `spokenLine()`, following the speech rules of
MiniMax H3, the model Pika H3 Flex is built on (the `docs/` prompt guides at
huggingface.co/MiniMaxAI/MiniMax-H3):

- The speaker has one ID, `(S1)`, and the voice is described in full every
  clip, since each clip is generated on its own.
- Inside `<d>[English] …</d>` go only the exact words. Who speaks, the voice and
  the manner go outside it.
- When the host is on screen in a Ref2VA clip with their face as `<Picture 1>`,
  the speaker is `<Subject 1> (S1)`, which ties the voice to that face.
- When the host is only heard, the line uses the exact phrase "says in an
  off-screen voiceover" and is followed by "while anyone on screen keeps their
  lips completely closed". Without it, actors in the shot mouth the narration.

The delivery matters as much as the voice. MiniMax H3 reads the speaker's
role and delivery from the words outside `<d>`, and before the voice carried
them, every host came out as a plain narrator "at a natural pace". In a test
clip with the same seed, the rapper written as a rapper "rapping every line in
a laid-back, rhythmic flow that rides the beat" also kept the beat playing
under the whole verse, where the plain narrator silenced it.

Music follows the same guides' rule for `non_diegetic_music`: name the
instruments, tempo, rhythm and volume changes, never a mood. Two things matter
most, because every clip is speech from start to finish:

- Music under a line must play from the first second to the last. A score
  written as "low and sparse" or "dipping while the line is spoken" comes out
  as no score at all, since the line fills the whole clip.
- The video model doesn't know "the show's theme": each clip names the
  bible's instruments again, so the bible describes the theme as two or three
  instruments, their parts and a tempo.
- Pika H3 Flex drops `non_diegetic_music` almost entirely while someone
  speaks, whatever that field says. Test clips with the same seed measured the
  quiet moments between words at about -65 dB with no music, -66 dB with a
  score in `non_diegetic_music` only, and -39 dB for the same score with no
  speech. So `musicBed()` says the score again inside the shot, just before
  the spoken line ("Throughout the shot, background music plays
  continuously…"), which kept it audible under an off-screen narration. It
  helped much less for a host speaking on camera.

The director also sees the last few prompts (`EPISODE.recentPrompts`), so a
continuing scene stays consistent. If the director fails, `fallbackPrompt()` in
`Episode.tsx` writes a simple prompt from the chapter and the bible, and the
episode carries on.

## Keeping the host the same

Clips made from text alone drift: the host's face changes a little in every
chapter. So the app catches the host's face from the first clip and sends it
with the later ones. `HostCatcher` in `src/client/host.ts`:

1. While a chapter with `host: true` plays, grabs a frame from the video about
   every 0.7 seconds.
2. Sends it to `/api/face`, where a vision model finds the host's head (a box)
   and rates how clear the face is, from 0 (hidden) to 3 (sharp and facing the
   camera).
3. Skips heads that are too small, crops a square around the head, and checks
   the crop again, to catch a confident but wrong box.
4. Keeps the clearest crop and stops at 3.

`keepHost()` in `Episode.tsx` uploads the crop, shows it next to the show name
in the guide, and every later chapter with the host on screen uses it. Box
accuracy matters: Gemini 3.5 Flash found heads well in tests; Flash Lite often
missed.

## 6. Filming and playing

`send()` in `src/client/Episode.tsx` uploads the picture once per session
(through `/api/image`, which only fetches Wikimedia images) and adds the clip to
the model's queue with `enqueue`. The session has autoplay on, so each finished
clip plays as soon as the one before it ends, and the last frame stays on screen
if the next clip is late. The model sends picture and sound to the browser over
WebRTC; the app doesn't edit video.

The app keeps `EPISODE.clipsAhead` clips in the queue ahead of the one playing,
and has the director write the next chapter while earlier clips are filmed.

A clip can also fail to build (`clip_failed`), and the viewer can skip one
(Skip is the model's `stop`, which answers `clip_stopped`, not
`clip_finished`). A chapter that was scripted to continue a failed clip is
scripted again, because its prompt names that clip's tail.

The episode is over when every chapter has been sent, or given up on, and no
clip is left to build or play: `wrapUp()` asks this each time a clip ends,
fails or can't be sent. It doesn't wait for the last chapter's clip to finish,
because that clip may be the one that failed.

The end is then timed by what plays, not by the model's messages.
`clip_finished` means a clip has been *sent*, and the network can still hold a
second or two of it. So `signOff()` waits, through `untilStill()` in
`src/client/signoff.ts`, until the picture has stopped changing and the sound
has gone quiet for half a second (at most 4 s). Only then does the TV go to
snow and show the end card, and the session disconnects after that. A late
reel is handled the same way: "Rolling the next reel…" comes up, and the
recording is held, only once the picture has stopped.

## Timing

Measured on the deployed app:

| Step | Gemini via Cloudflare AI Gateway | Workers AI fallback (gpt-oss-20b) |
| --- | --- | --- |
| Seriousness check (Gemini 3.5 Flash-Lite) and plan (Gemini 4 Hydrogen) | 7-16 s, up to 25 s for a long article, when the planner was 3.5 Flash-Lite (measured locally); not yet re-measured | 17-39 s |
| Script editor (Gemini 3.5 Flash-Lite) | 2-4 s, while chapter 1 films | 14-38 s (then the plan's script is kept) |
| Director, each chapter (Gemini 2.5 Flash Lite) | about 1.5 s | about 3 s, sometimes much longer |
| Filming a 10 s clip | 7-8 s | 7-8 s |
| First picture after Watch | 11-14 s when the planner was 2.5 Flash Lite; not yet re-measured | 30-60 s |

A 10-second clip takes 7 to 8 seconds to film, so keeping two clips ahead is
enough for smooth playback. Clips are now 12 seconds, which hasn't been timed
yet; filming should still take less than a clip plays. With longer clips or a slower model, raise
`EPISODE.clipsAhead`.

## The language model

`src/worker/llm.ts` chooses the model from `PLAN_MODEL`, `SCRIPT_MODEL` and
`DIRECTOR_MODEL` in `wrangler.jsonc`:

- an id that starts with `@cf/` runs on Workers AI;
- a `google/…` id runs on Gemini through Cloudflare AI Gateway, paid with the
  account's AI Gateway credits or a Google key stored in the gateway.

Every call goes through `llmCall()`. If the gateway fails, it tries again on
Workers AI, and once more if the answer can't be read. While `npm run dev` runs,
send `"model"` in the body of `/api/plan`, `/api/script` or `/api/director` to
try a model on one request.

The planner runs on Gemini 4 Hydrogen: it is one call that decides the whole
story, so it gets the strongest of the three models. Hydrogen always thinks
before it answers, and its thinking counts against the output limit, so the call
asks for the lowest thinking level and leaves room for it. The switch has not
been measured yet, neither the planning time nor the plans; to go back, set
`PLAN_MODEL` to `google/gemini-3.5-flash-lite`, the planner before it. In tests
on the same prompt, 2.5 Flash Lite planned faster than 3.5 Flash-Lite but wrote
vaguer lines with more filler.

The director only fills in shot fields, once per chapter, so it keeps the
fastest model, Gemini 2.5 Flash Lite. The script editor and the check for
serious topics run on 3.5 Flash-Lite: Gemini 3.5 Flash thinks for thousands of
tokens first, runs out of output before the script is finished, and is too slow
for the time chapter 1 gives it.

## Ideas for copies

- **Another source.** Replace `fetchArticle()` with a news feed, a recipe site,
  your product docs or a GitHub README, and keep the `Article` shape.
- **Another kind of show.** Change `VIBES`, or the planner's instructions in
  `PLAN_INTRO`, `PLAN_FUNNY` and `PLAN_RULES` in `src/shared/show.ts`.
- **Your own pictures.** Any public image URL can be a reference picture. Allow
  its host in `image()` in `src/worker/api.ts`.
- **Longer episodes.** Raise `EPISODE.maxChapters` in `src/shared/config.ts`.
  The planner reads more of the article as the length grows, up to 24,000
  characters; raise that in `digestBudget()` too for very long episodes.
