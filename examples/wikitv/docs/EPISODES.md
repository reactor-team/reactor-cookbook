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
(once per chapter). The planner and chapter 1's director are asked for when
the article page lands, before anyone presses Watch (see "Starting before
Watch" below). Pika H3 Flex, a real-time video model on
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
| `beat` | What we see: the thing the line explains, as one action that fits in one clip. Most chapters are a scene with actors playing the fact out; the rest are B-roll. Either way it starts with the kind of shot: a close-up on a face, a two-shot, a tracking shot; or a drone flyover, an unlabeled map with a push in, a macro close-up, a time-lapse, archive-style film. |
| `line` | What the host says: this chapter's passage of the narration. It picks up from the previous line, tells one true fact from that section, and ends by rounding off its scene (what the fact meant or led to). The last chapter rounds off the episode: it answers the cold open and ends on the host's own goodbye. It is spoken as written and shown as captions. `fitLine()` shortens a line over 34 words at a clause end, since the Workers AI fallback often writes 30 or more, and makes sure it ends with `.`, `?` or `!`. |
| `picture` | An article picture to use, or `null`. Never a picture of a person. |
| `host` | `true` if the host is on screen in this chapter (the first, and about a third of the rest); `false` if we only hear them over the subject. |
| `cut` | `true` starts a new scene; `false` continues the previous one. |
| `music` | How music is used in the clip: `theme` (the theme in full, for the opening and the close), `under` (the theme's instruments playing steadily under the voice, most chapters), `build` (rising toward a reveal), `in-scene` (music played on screen, like a band, with no score), or `none` (the scene's own sounds, at most one or two quiet moments an episode). `musicCue()` turns a theme or a build on a dark chapter into a restrained `under`, and picks a cue for plans made before the field existed. |

An episode is short: five or six chapters, 60 to 90 seconds
(`EPISODE.minChapters` and `EPISODE.maxChapters`). That is on purpose. With room for
12 or 15 chapters the planner told one fact per section in the article's own
order; with five or six it has to pick one story: the hook, two or three
steps toward its answer, and the answer, and each chapter has to be rich:
the step of the story plus the detail that makes it stick. The plan is also quicker to write
(about 15-20 s instead of 25). The planner still reads far into the article
(`digestBudget()`), because that one story may start anywhere in it, and a plan
that runs over is cut before its sign-off.

A clip is as long as its line takes to say: `clipSeconds()` in
`src/shared/show.ts` gives each chapter 8 to 15 seconds from its word count:
2.3 words a second plus a second and a half, measured on live clips. The
clip prompt puts the spoken line first and says it starts at once; with the
action first, H3 waits four to six seconds before speaking, and with several
seconds to spare it says the line twice. Lines are 20 to 26 words (28 at most,
`MAX_LINE_WORDS`): a longer one would not fit the longest clip. So a short line does
not leave its clip running on in silence, and a long one is not cut off when
the clip ends. An episode runs 60 to 90 seconds.

An article usually holds more than one story. Part 1's planner lists them
(`parts` in the plan, at most `EPISODE.maxParts`), and tells the first. When
there is another, it starts by itself the moment the episode ends, inside
the TV, and a last note on the film strip skips to it sooner (a link can
also open one, `?part=2`). With two chapters to go, the page asks for the
next part's plan and script edit, so they are in the cache when it starts.
The parts play as one programme: a part that has another after it ends on
its answer with no goodbye, and a later part starts on its hook with no
welcome, no "part 2" and not the format's opening line (`planMessage()`;
the script editor is told the same through `joins`).
It is an episode of its own, with a new plan and a new video
session. `/api/plan` plans a later part from part 1's list: it is told the
story to tell, and what the earlier parts told, so it repeats none of it.

The planner is told to think like someone who makes short videos for a living:
find the hook, open on it, tell the article as a story with a set-up, a build,
a turn and a payoff, skip what is dry however much room the article gives it,
and close on the one thing a viewer would tell a friend.

The show style reaches the planner as four parts of `VIBES[vibe]`: the `hint`
(the format, its host, and its moves: how it opens, hands over, reveals and
signs off), the `frame`, the `broll` (the footage that format's crew shoots)
and the `delivery`. The moves give the episode its shape, each used once and
each carrying a real fact; a move in every line stops being one.

The `frame` is what keeps two styles from giving the same episode in two
voices. It says how the format recasts the article's true story: a telenovela
tells it as a love story, a noir as a case, sports coverage as a match, a
cooking show as a recipe. The planner uses it three ways:

- **The story.** It casts the article in the frame's roles, each played by a
  real person, place or thing from the article, and says so in `story`. A role
  with no true fact to fill it is left out.
- **The words.** Every line and title speaks the frame's language and states
  its true fact inside it, with the real names, dates and numbers. The script
  editor is told the frame too, so it does not flatten the lines back into
  documentary narration.
- **The pictures.** Most chapters are filmed in the format's own world, with a
  recurring cast named in the bible (two or three original characters besides
  the host). The general B-roll is cut in where that format would use it, and
  the director stages each fact as a scene of that kind.

The cast are players in the pictures only. No line or fact names them or says
what they did, because a small model given a cast invents a plot for it: in a
test the Workers AI fallback had a made-up chef arrive in Naples to claim a
title. The frame changes how a fact is told, never the fact: every episode's
job is still to explain the subject. The planner is told to teach one concrete thing per line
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
picture's kind is kept for a month with the article's others, so another show
style or part of the same article looks at none of them again. A
portrait is the worst case: the video model copies the face, and a dictator's
photo in a history chapter can turn the host into the dictator.

### Scenes and B-roll

An episode is filmed like a movie, not as narrated footage. `PLAN_RULES` asks
for at least two chapters in three to be scenes: the format's cast, or actors
in the dress of the time, playing the fact out. A scene's beat says who is in
it, what each wants, the one thing that happens between them and the look on a
face when it lands. The actors don't speak: the only voice is the host's, over
the scene. `DIRECTOR_SYSTEM` then directs them as a film director would (where
each starts, what each does through the clip, what crosses their faces) and
moves the camera with the drama.

The other chapters are B-roll, cut in between scenes and never two in a row.
`PLAN_RULES` gives the planner an editor's kit for it: where it is (an unlabeled map or globe, a view
from orbit), the place itself (a drone flyover, a top-down aerial), time
passing (a time-lapse), the detail (a macro close-up), the past (a
reenactment, archive-style film), how it works (a demonstration, a scale
model) and the scale. An episode uses at least three kinds, never the same one
twice in a row, plus the kinds its show style lists. The director then writes
each kind by its craft: an aerial's height and flight path, a film stock, a
macro's sliver of focus.

Maps are filmed as real things with no lettering on them, because the video
model garbles text. Charts, diagrams, overlays and tickers are still out, and
so are map *pictures* from the article as references. The one screen allowed
is a studio's wall behind the host, below.

### Rich pictures

A plain picture of the right thing is still a dull clip, so both steps are told
to fill the frame.

- **The planner** shows each fact at its richest true moment (the forge with
  the sparks flying, not the sword in a case) and gives every beat the hour and
  its light, the life around the subject and something moving in the air. Two
  or three chapters, at the story's turn and its payoff, are set pieces staged
  at full scale. The world changes from chapter to chapter: day and night,
  indoors and out, vast and intimate. The bible states the look the way a
  cinematographer would pitch it: lens and format, a grade of three named
  colours, the signature light.
- **The director** builds the world around the beat's subject and action:
  depth in three layers (something close to the lens, the subject, a far
  background), a light with a source and an hour, air the light can catch,
  at least two things moving besides the main action, and materials and
  colours by name. It is still one action and one camera move: the richness
  is in the world, not in more events.

In a dark chapter the richness is in the place and its light. No weapon is
fired or raised and nobody is seen hurt, even when the beat mentions it;
`directorMessage()` repeats that for each dark chapter.

Shots are longer for it: the director writes 4-6 sentences instead of 3-5, and
in tests the assembled prompts grew by about a sixth to a half.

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

The bar has a language picker beside the show style. It lists the languages
the article on screen is written in, fetched from Wikipedia's own list for
that article (`articleLanguages()` in `src/worker/article.ts`, served at
`/api/languages`), and picking one opens the article in that edition. The
same picker is on the playback screen's top row, where picking a language
starts the episode again from that edition.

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
line. Chapter 2 waits for the edit, which takes 4-5 s on DeepSeek V4.1 Flash,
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
   every 1.5 seconds, one at a time, and in at most 10 frames (`MAX_FRAMES`):
   each is a call to a vision model, and a host who never faces the camera
   would otherwise be asked about for the whole episode.
2. Sends it to `/api/face`, where a vision model finds the host's head (a box)
   and rates how clear the face is, from 0 (hidden) to 3 (sharp and facing the
   camera).
3. Skips heads that are too small, crops a square around the head, and checks
   the crop again, to catch a confident but wrong box.
4. Keeps the clearest crop, and stops at 3 or when the frames run out.

`keepHost()` in `Episode.tsx` uploads the crop, shows it next to the show name
in the guide, and every later chapter with the host on screen uses it. Box
accuracy matters: Gemini 3.5 Flash found heads well in tests; Flash Lite often
missed.

## Starting before Watch

The plan takes 20-30 s to write, and chapter 1's shot can't be written before
it, so an episode that only started planning at Watch showed nothing for about
half a minute. So `warm()` in `src/client/prefetch.ts` asks for both as soon as
an article page is on screen (a tab opened in the background waits until it is
looked at), and again when the viewer picks another show style. On the Main
Page it plans today's featured article, which Watch opens there.

The episode asks for them in the same words, built by `planBody()` and
`directorBody()`, through `ask()`, which gives a request already made on the
page the answer to the first one, even while it is still on its way. So Watch
pressed halfway through planning waits only for the rest of it, and nothing is
asked twice. Chapter 1's shot is always the same request: it never continues a
clip, the host's face isn't caught yet, and no prompts come before it.

`cached()` in `src/worker/api.ts` keeps planning after the viewer has left the
page, under `waitUntil`, and keeps the plan, so the next visit gets it at once.
A Worker keeps going for up to 30 s after its caller has gone, about as long as
a plan takes.

This spends a plan and a shot on every article page someone opens, watched or
not: on the default models, a DeepSeek call on Workers AI and a Gemini 3.5
Flash-Lite call. Pages already planned that day cost nothing. To plan only at
Watch, remove the two `warm()` effects in `src/client/App.tsx`.

## 6. Filming and playing

`send()` in `src/client/Episode.tsx` uploads the picture once per session
(through `/api/image`, which only fetches Wikimedia images) and adds the clip to
the model's queue with `enqueue`. The session has autoplay on, so each finished
clip plays as soon as the one before it ends, and the last frame stays on screen
if the next clip is late. The model sends picture and sound to the browser over
WebRTC; the app doesn't edit video.

The app keeps `EPISODE.clipsAhead` clips in the queue ahead of the one playing,
and has the director write the next chapter while earlier clips are filmed.
`produce()` in `Episode.tsx` is that production line, as one loop: script a
chapter (`prepare()`), wait for room in the queue and, for a continuation, for
the clip it continues to be built, then `send()` it. It starts when the plan
arrives, so chapter 1 is scripted while the video session is still opening.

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

### Switching the style

The TV shows the show style twice: as a tag over the title on the picture,
and as a picker. On a wide screen
the picker is the one from the article's bar, in the row at the top of the
picture; below 1001 px and in the small player it is a switch beside the
volume. Picking another
one starts the episode over in that style: `changeVibe()` in `App.tsx` calls
`restart()`, which gives the TV a new episode, with a new plan and a new video
session, the same way the next part starts. The TV goes back to its tuning
screen, for a few seconds when someone has watched the article in that style
today (the plan and the shots come from the cache), otherwise for as long as a
first episode takes.

Each style tells the article as its own series, with its own host, story and
list of parts, so the new episode is that style's part 1, whichever part was
on. Nothing of the old episode is kept: clips already sent to the video model
can't be changed, and two plans joined in the middle repeat or skip facts.
On a serious topic the switch is off, since every style gives the same
documentary.

## Timing

Measured on the deployed app:

| Step | Default model | Workers AI fallback (gpt-oss-20b) |
| --- | --- | --- |
| Seriousness check and plan (DeepSeek V4.1 Flash on Workers AI) | 23-32 s (measured locally; the check is 1-2 s of it) | 17-39 s |
| Script editor (DeepSeek V4.1 Flash on Workers AI) | 4-5 s, while chapter 1 films (measured locally) | 14-38 s (then the plan's script is kept) |
| Director, each chapter (Gemini 3.5 Flash-Lite) | about 2 s | about 3 s, sometimes much longer |
| Filming a 10 s clip | 7-8 s | 7-8 s |
| First picture after Watch, page open long enough to plan | about 15 s (measured locally: the session opening, then chapter 1 filmed) | about 15 s |
| First picture after Watch, planning from Watch | about 35 s (measured locally: a 17-21 s plan, then the above) | 30-60 s |

A 10-second clip takes 7 to 8 seconds to film, so keeping two clips ahead is
enough for smooth playback. Clips are now 12 seconds, which hasn't been timed
yet; filming should still take less than a clip plays. With longer clips or a slower model, raise
`EPISODE.clipsAhead`.

## The cache

A plan is kept for a day in the `EPISODES` store (Workers KV), under the
article, its language and the show style. The next viewer of the same three gets
that plan back in a few hundredths of a second, with no call to the planner, the
check for serious topics or the picture checks; `cached: true` in the answer
says so, and the control room log shows "from the cache". The script editor's
answer is kept the same way, under the text of its own request, so a plan from
the cache finds its edit there too. So is the director's shot for each chapter.
Its request carries what the clips before it looked like, but for a kept plan
those are the same shots: chapter 1's request is the same for every viewer, and
the later ones are too unless a clip failed or the host's face was caught at a
different moment. An episode watched before starts with no language-model call
at all. The shot is kept, not the prompt: `assemblePrompt()` runs on every
request, so a change to it shows at once.

Two answers are about the article and not the show style, and are kept apart
from the plan so every style and part shares them: whether the topic is serious
(a day), and what kind of picture each article picture is (a month).

A later part's plan is kept under what the parts before it told. When an
earlier part's plan runs out and is written again, the later parts are planned
again too, and not paired with a story they were never written to follow.

The plan's key also carries a fingerprint of the planner's instructions, its
schema and `PLAN_MODEL`. Change any of them and every article is planned again;
nothing has to be cleared by hand. Everyone who watches a cached article in one
style hears the same script for that day, though each clip is still filmed
anew. An edit to the Wikipedia article shows up when the entry expires.

`cached()`, `recall()` and `keep()` in `src/worker/api.ts` do all of it. The
store is written after the answer has gone out (`ctx.waitUntil`), so nobody
waits for it. Without the binding, or if the store fails, the routes work as
they did. While `npm run dev` runs, send
`"fresh": true` in the body of `/api/plan` to plan again; local dev keeps its
own store on disk, under `.wrangler/`.

## The language model

`src/worker/llm.ts` chooses the model from `PLAN_MODEL`, `SCRIPT_MODEL` and
`DIRECTOR_MODEL` in `wrangler.jsonc`:

- an id that starts with `@cf/` runs on Workers AI, with no key and no credits;
- a `google/…` id runs on Gemini through Cloudflare AI Gateway, paid with the
  account's AI Gateway credits or a Google key stored in the gateway.

Every call goes through `llmCall()`. If a gateway model fails, it tries again
on Workers AI. A Workers AI model gets two tries (it sometimes has no capacity
for a moment, or returns an answer that can't be read), then one on
`GATEWAY_FALLBACK` (Claude Haiku 5.5, which plans as fast as DeepSeek and needs
AI Gateway credits), then one on `WORKERS_AI_FALLBACK`. The check for serious topics matters most here: if it
fails altogether, the article is treated as serious and the picked style is
dropped.

The AI binding decides whether to return an HTTP response or a parsed answer
from the options of the latest call, so two calls in flight at once can get
each other's kind. `ownAnswers()` in `llm.ts` turns each answer into the kind
its call asked for. Without it, the planner's answer came back empty whenever
the picture checks were running. While `npm run dev` runs,
send `"model"` in the body of `/api/plan`, `/api/script` or `/api/director` to
try a model on one request.

The planner and the script editor run on DeepSeek V4.1 Flash, and the director
on Gemini 3.5 Flash-Lite. DeepSeek plays a show style's frame fully (a
telenovela comes back as a love story) and keeps the article's facts in the
lines. It is a reasoning model: left to think, it uses the whole output limit
and returns nothing, so `llm.ts` sends `reasoning_effort: "none"` with every
DeepSeek call. The planner used to run on Gemini 3.5 Flash-Lite, which plans
in 7-16 s; set `PLAN_MODEL` and `SCRIPT_MODEL` to `google/gemini-3.5-flash-lite`
to go back. Other gateway ids work too: `anthropic/claude-haiku-5.5` and
`openai/gpt-6-luna` plan in about 25 s, and `meta/muse-ember-1.1` in 25-35 s.
All three reason by default and spend a plan's whole output limit on it, so
`llm.ts` turns that off (Muse Ember only goes down to "low", and on a long
article it can still run out). Every field of a schema a model fills in is
required, because OpenAI's structured output refuses an optional one. The
director only fills in shot fields, so it keeps the fastest
model; DeepSeek takes 4-5 s a chapter there.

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
