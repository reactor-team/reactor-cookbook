import { z } from "zod";
import { FACE_CLARITY, MUSIC_CUES, PICTURE_KINDS } from "./show";

// The answer formats of the language-model steps: what the planner, the
// seriousness check, the director, the script editor and the two picture
// checks must return. A model reads each field's description as part of its
// instructions, so this is where to change what a model is asked to write. The
// instructions around these formats are in show.ts, and docs/EPISODES.md
// explains every field.
//
// Only the Worker imports this file. The browser imports show.ts, and a
// bundler keeps every schema of a file it bundles, used or not (building one
// is a call it can't prove harmless). With the schemas here, the page's script
// carries neither zod nor these descriptions.

// The planner's episode plan, and one chapter of it.
export const ChapterSchema = z.object({
  section: z.number().int().min(0).describe("The [section N] number of the article this chapter explains; 0 for the introduction."),
  dark: z.boolean().describe("True if this chapter covers a war, a dictator or dictatorship, colonial rule, slavery, persecution, a massacre, a disaster, a disease, deaths or victims. Dark chapters are told straight: no jokes, puns or alliteration in their title or line."),
  title: z.string().describe("Short on-screen chapter title, 2-5 words, that names the specific thing in this chapter and makes the viewer want to see it (\"The Clock That Ran Late\", never \"History\" or \"Overview\"). Can be a pun, unless dark is true: then a plain factual title such as \"Fascist Rule\" or \"World War II\"."),
  beat: z.string().describe("What we SEE in this ~12 second clip: the thing the line explains, shown so the picture helps it make sense (the object at work, the place, the process, the event reenacted). Most chapters are a scene with actors in it (the format's cast, or people of the time in costume) playing the fact out: who is in it, the one thing that happens between them, and the reaction on a face. The rest are B-roll between scenes. Either way, start with the kind of shot (close-up on a face, two-shot, tracking shot through a crowd; or drone flyover, unlabeled map with a push in, macro close-up, time-lapse, archive-style film, scale model) and name the real places and things in it as the article does. When the host is on screen, never a talking head: say where they are, what is behind them (the real place on the spot, or in a studio a wall map, weather map or video wall showing the subject) and the one thing they do with it (walk through it, pick it up, point it out, work it). One clear visual action, who or what is on screen, where; a different kind of shot from the chapter before. Show it at its richest true moment, with the hour and its light, the life around it and something moving in the air. 1-2 sentences, present tense."),
  line: z.string().describe("What the host or narrator SAYS in this clip: this chapter's passage of the narration, copied word for word, never a standalone quote. It tells this chapter's fact (the same position in facts) in plain conversational English, so it still teaches that fact with every style word taken out. It picks up where the previous chapter's line left off (what happened next, why, what that meant), and ends by rounding off this scene: a closing clause that lands the thought, often a consequence or a small hint of what comes next. Wit lives in the telling, a wry word or aside now and then, never a punchline on every line (none when dark is true). No hype words (amazing, incredible, remarkable, epic...), no exclamation marks. one or two full sentences, 20-26 words, never more (a longer line is cut off when its clip ends); never a short fragment. Only the spoken words: no stage directions, gestures or sound cues, nothing in brackets or asterisks. No quotes inside."),
  picture: z.number().int().nullable().describe("The [picture N] number from the article to use as the visual reference for this chapter, or null. Only photos that clearly show a place, an object, an animal or an artwork; never a picture of a person (a photo, painting or statue of a real human), and never diagrams, maps, charts or logos (a map in a beat is filmed from its description, without a picture)."),
  cut: z.boolean().describe("True when this chapter starts with a hard cut to a new scene; false when it continues the previous shot."),
  host: z.boolean().describe("True when the host is seen on screen in this clip; false when only their voice is heard over other footage."),
  music: z.enum(MUSIC_CUES).describe("How music is used in this clip, the way a TV editor scores a show: 'theme' plays the show's theme in full, for the opening and the closing chapter; 'under' plays the theme's instruments steadily beneath the narration, for most chapters, dark ones included; 'build' lets it rise toward a reveal, a turning point or a striking number; 'in-scene' is music we see being played in the scene (the band on stage, a street musician, a radio), with no score over it; 'none' leaves the scene to its own sounds, for at most one or two quiet moments in an episode. Never 'theme' or 'build' on a dark chapter."),
});

export const PlanSchema = z.object({
  show: z.string().describe("The made-up name of this episode's TV show, 2-6 words, specific to the topic (funny unless the topic is serious). Never just 'WikiTV', and never a real person's name."),
  format: z.string().describe("The TV format in a few words, e.g. 'nature documentary', 'breaking news'. When the format is your choice, add its frame: how it recasts the story ('heist caper: the crew, the plan, the vault')."),
  bible: z.string().describe("The fixed look and sound of the episode, reused in every clip: the host or narrator (name, exact appearance and wardrobe, or 'off-screen narrator'), their voice (accent, pitch, manner), the recurring cast the format needs (two or three original characters, exact looks, the role each plays), the set or locations (a studio set has a wall-sized video wall or map wall behind the host; each chapter says what it shows), the look as a cinematographer would pitch it (lens and format, a grade of three named colours, the signature light, the image's texture), the look of its B-roll (film stock, lenses, the kinds of shot this format is known for), and the theme music, described only as sound: two or three named instruments, the part each plays (such as a plucked walking line, long held notes, a repeating arpeggio, an off-beat snare), and the tempo (slow, moderate or fast), with instruments chosen for this show's style and era. No mood words (mysterious, mournful, epic, playful, triumphant), no sound effects and no singing, so every clip can name the same instruments. 80-160 words."),
  voice: z.string().describe("The host's or narrator's voice as one phrase, the same voice the bible describes, reused word for word in every clip so it never changes. Write it for this show's host and style, in this order: 'a [man or woman] in [their age], a [role], with a [pitch], [timbre], [pace] voice and a [strength] [accent] accent, [delivery]'. The role is what the host is in this show, in a few words (a West Coast rapper, a nature-documentary naturalist, a breaking-news anchor, a hard-boiled detective, a bedtime storyteller), never a name. The delivery is how they perform every line in this style: the request's host delivery, word for word, or when it gives none, a phrase starting with a verb that fits the style (e.g. 'rapping every line in a laid-back, rhythmic flow that rides the beat'). Pick each part to suit the host; don't default to a deep British narrator. In a funny show the accent is strong (thick, heavy or broad, never light or slight) and the delivery theatrical; in a serious one, a documentary narrator, plain and calm. 20-40 words, no name, no quotes."),
  hook: z.string().describe("Written first: the most surprising true, specific thing in the article, the one a viewer would repeat to a friend, and the question it raises that this episode answers. One or two plain sentences, no hype. For a serious topic, the plain fact that shows why the subject matters, and how or why it happened."),
  parts: z.array(z.string()).describe("Written right after the hook: the separate stories this article holds, as a series of one to three parts, each one teaser sentence of at most 25 words. The first is this episode's story. Each of the others is a different whole story from the article text (another era, person, invention, conflict or side of the subject) with a hook and an answer of its own and enough in the text for five chapters, and none repeats another's facts. A short article has one story; a long article with many sections has two or three. Never a leftover list of facts."),
  facts: z.array(z.string()).describe("Written before any wording: the facts this episode teaches, one per chapter, in the order the episode tells them: the hook and what the subject is, how it began, the turns of the story, the payoff that answers the hook's question. Each is one plain, specific statement taken from the article (what, where, when, who, how, why, how many), with no style, slang or jokes, chosen because a viewer would want to know it, not because the article has a section for it. The first says what the subject is, where and when, together with the hook. Each fact builds on the ones before it, so a newcomer can follow; no fact or event appears twice."),
  story: z.string().describe("Written before the chapters: the episode's through-line in two to four sentences, told inside the format's frame with real things from the article in its roles (who the hero is, what they want, what stands in the way): the hook it opens with and the question it raises, the chain of events or causes that carries it from chapter to chapter, the turn near the middle, and how the ending pays the hook off."),
  narration: z.string().describe("Written before the chapters: the episode's whole voiceover, as ONE paragraph of flowing storytelling, the way the narrator reads it aloud from start to finish. It has one passage per chapter, in chapter order, each 20-26 words (one or two full sentences): passage N tells fact N, in the host's voice, and runs on from the passage before it. Each chapter's line is then its passage, copied word for word."),
  chapters: z.array(ChapterSchema).describe("The episode in order, as many chapters as the request asks for: a cold open with the hook, the turns of the story, the payoff, and a closing chapter that rounds it off."),
});

/**
 * A chapter as the app keeps it. The planner must fill in every field (OpenAI's
 * structured output refuses a schema with an optional one), but music is optional
 * here, so an open page with a plan from before it existed still works.
 */
export const KeptChapterSchema = ChapterSchema.partial({ music: true });
export type Chapter = z.infer<typeof KeptChapterSchema>;
export type Plan = z.infer<typeof PlanSchema>;

// Whether a topic may be funny at all, decided before planning (see SENSITIVITY_SYSTEM).
export const SensitivitySchema = z.object({
  serious: z.boolean().describe("True if the topic must be treated soberly, without any humor."),
  why: z.string().describe("A few words on why."),
});

// The director's description of one clip; assemblePrompt() turns it into the video prompt.
export const ShotSchema = z.object({
  subject: z.string().describe("Only when the request gives a reference picture: what the picture shows and exactly what to keep, e.g. 'the emu, retaining its shaggy grey-brown plumage, long neck and red eyes'. Empty string otherwise."),
  summary: z.string().describe("One sentence summarising the clip."),
  shot: z.string().describe("The full visual description of the single 12-second shot, present tense, 4-6 sentences: who and what is on screen with the host's exact look from the bible; the setting in depth (something close to the lens, the subject, a far background); the light, its source and the hour; what hangs in the air (mist, smoke, dust, rain); the life moving around the action; materials and colours by name; the one action, and exactly one named camera move. For B-roll, say the kind of shot and its craft (an aerial's height and flight path, the film stock of archive-style footage, a macro's sliver of focus, what races in a time-lapse). With the host on screen, say what is behind them (the real place, or a studio wall map or video wall showing the subject, pictures only) and what they do with it through the clip (walking, handling, pointing out). Real things only: no diagrams, graphics, labels or text, and no screen except that studio wall; a map or globe is an object with no lettering on it. Do NOT include any spoken words."),
  manner: z.string().describe("How the line is performed in this clip, as a few words that follow 'says', without the words and without describing the voice itself (the app adds the voice and its delivery): e.g. 'to camera, deadpan', 'quietly, with dry amusement' or 'to camera, rapping on the beat with a cool nod'. Keep to the delivery the voice describes: a rapper still raps, a whispering naturalist still whispers. When the host is heard but not seen, no camera direction: e.g. 'softly, with gentle wonder'. In a funny episode, perform it in character and a little over the top (a dramatic pause, a wink, a flex, a breathless rush), unless the chapter is dark or the topic serious. Always clear, so every word is understood."),
  soundscape: z.string().describe("Ambience, physical sounds and non-verbal human sounds of the clip, one or two sentences. No speech and no music: music heard in the scene goes in shot."),
  music: z.string().describe("Background music only the viewer hears, following this clip's music cue, in 1-3 sentences: name the instruments (the bible's theme instruments, so the show sounds like one show), the part each plays, the tempo and rhythm, and how the volume changes over the clip. It plays from the first second to the last; under speech, one phrase such as 'beneath the voice' is enough. Never write 'the show's theme' (the video model doesn't know it), mood words ('mysterious', 'triumphant', 'sad') or 'very low', 'faint' or 'barely audible': a faint score comes out as no score. Exactly 'N/A' when the cue is none or in-scene."),
});
export type Shot = z.infer<typeof ShotSchema>;

// The script editor's running order and voiceover; checkScript() reads it.
export const ScriptSchema = z.object({
  order: z.array(z.number().int()).describe("The running order: every chapter number exactly once, in the order the episode airs them, chapter 1 first and the closing chapter last."),
  voiceover: z
    .string()
    .describe("The whole voiceover in that order, as ONE continuous piece read aloud by the presenter from start to finish. Before each chapter's passage, put its marker [N] with the chapter's number, e.g. '[1] ... [3] ... [2] ...'. Each passage is one or two full sentences, 18-26 words, never more, and runs on from the passage before it. Chapter 1's passage is its line, copied exactly."),
});
export type Script = z.infer<typeof ScriptSchema>;

// Where the host's head is in a frame, and how clearly it shows (see facePrompt()).
export const FaceSchema = z.object({
  found: z.boolean().describe("True if the host's head is visible in the frame."),
  // Gemini's own box format: [ymin, xmin, ymax, xmax], each from 0 to 1000.
  box_2d: z.array(z.number()).describe("A tight box around just the host's head, as [ymin, xmin, ymax, xmax] scaled from 0 to 1000. Empty if not found."),
  clarity: z.number().int().min(0).max(3).describe(`How clearly the frame shows the host's face: ${FACE_CLARITY.map((c, i) => `${i} = ${c}`).join("; ")}.`),
});
export type FaceAnswer = z.infer<typeof FaceSchema>;

// What kind of picture an article picture is (see PICTURE_CHECK_PROMPT).
export const PictureCheckSchema = z.object({
  kind: z.enum(PICTURE_KINDS).describe("What the picture mainly shows. People count only when they are a main subject, not small figures in a landscape or a crowd far away."),
});
