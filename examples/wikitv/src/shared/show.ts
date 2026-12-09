import { z } from "zod";

// Prompts and answer formats for the two language-model steps: the planner
// turns an article into a short TV episode, and the director describes each
// chapter as one ~12 s Pika H3 Flex clip. docs/EPISODES.md explains both.
// Pika's prompt formats follow github.com/Pika-Labs/Pika-H3-Flex
// docs/prompt-guidance.md, and the speech rules MiniMax H3's own prompt guides
// (huggingface.co/MiniMaxAI/MiniMax-H3, docs/), which Pika H3 Flex is built on; the continuity rules for the director are adapted
// from DreamVerse Harness (MIT, see NOTICE).

export const VIBES = {
  auto: { label: "Surprise me", emoji: "🎲", hint: "Pick whatever TV format suits the article best, and play it big: a larger-than-life host with a strong accent and a cheesy, irreverent edge." },
  documentary: { label: "Nature doc", emoji: "🦎", hint: "A hushed nature documentary, played a little too seriously: a plummy, velvet-voiced elderly British naturalist crouching in the undergrowth and whispering about the subject as if it might bolt, with long, dramatic pauses and deadpan understatement, even for mundane topics.", delivery: "whispering every line in a slow, hushed, conspiratorial cadence with long, dramatic pauses" },
  news: { label: "Breaking news", emoji: "📺", hint: "Cheesy 24-hour breaking news: a square-jawed anchor with a booming, over-enunciated American newsreader voice at a glossy desk, treating the topic as the story of the century, with dramatic pauses and stern looks to camera, and a breathless reporter on the scene. Every 'update' is a real fact.", delivery: "booming every word in a clipped, over-enunciated newsreader cadence with stern, dramatic pauses" },
  infomercial: { label: "3am infomercial", emoji: "📞", hint: "A cheesy late-night infomercial: a grinning, fast-talking host with a big, brassy New Jersey accent, demonstrating how the topic works as if it were a product, with exaggerated gasps, double takes and a whooping studio audience. The pitch is all specifics (how it works, what it does, real numbers from the article), never empty hype.", delivery: "pitching every line in a fast, brassy, high-energy sales patter" },
  kids: { label: "Kids' TV", emoji: "🧸", hint: "A sugary children's show: a bright puppet-filled set, a wide-eyed, sing-song host with a bouncy, exaggerated voice who explains things simply and clearly, and a squeaky puppet sidekick whose questions set up each explanation.", delivery: "bouncing through every line in a bright, sing-song lilt" },
  trailer: { label: "Movie trailer", emoji: "🎬", hint: "A cheesy blockbuster movie trailer: a gravel-voiced, booming narrator who leans hard on every word, sweeping slow-motion shots and a thundering score. Each line is one concrete event of the real story, in order (who did what, when, and what happened next), in short, punchy trailer cadence, never vague grandeur.", delivery: "growling every word in a slow, booming trailer cadence that leans hard on each word" },
  history: { label: "History reenactment", emoji: "🏛️", hint: "A slightly hammy history-channel docudrama: overacted costumed reenactments and an intense presenter in a tweed jacket with a rich, theatrical Received Pronunciation voice, who strides through the scenes explaining what happened and why.", delivery: "declaiming every line with theatrical intensity in rolling, dramatic phrases" },
  // Hosts below are archetypes, never a real person: the video model would copy a real face or voice.
  rapper: { label: "West Coast rap", emoji: "🎤", hint: "A laid-back West Coast hip-hop show, cranked up: an original rapper character called Lil' Breeze, in sunglasses and a bucket hat, leaning back in a bouncing lowrider or a sunny backyard, rapping each fact in a laid-back, rhythmic flow that rides a mellow G-funk beat, in a heavy Californian drawl, stretching his vowels and landing a half-rhyme at the end of each line, with a few words of West Coast slang and a cool nod after every line. Rapped on the beat, never sung; clean language.", delivery: "rapping every line in a laid-back, rhythmic flow that rides the beat" },
  bodybuilder: { label: "Austrian bodybuilder", emoji: "💪", hint: "A cheesy 80s gym show: an original Austrian bodybuilder character called Franz Flexmeister, with enormous muscles and a tank top, flexing between sets, with a very thick, heavy Austrian-German accent (hard consonants, 'ja', clipped and deadpan). He explains every fact mid-workout in short, confident sentences, comparing it to reps, protein and pumping iron, and finishes lines with a pose.", delivery: "barking every line in short, clipped, deadpan bursts" },
  glamrock: { label: "80s glam rock", emoji: "🎸", hint: "A cheesy 80s glam-metal music video: an original band with huge teased hair, spandex, leather and eyeliner on a smoky stage with lasers and pyrotechnics. The raspy, swaggering frontman, with a big Sunset Strip rocker drawl, shouts each fact to the crowd like a stadium shout-out, striking rock-god poses, between wailing guitar riffs, with big synth stabs and a pounding drum beat that keep playing under his words.", delivery: "shouting every line to the crowd like a stadium shout-out, with raspy rock-star swagger" },
  cooking: { label: "Cooking show", emoji: "🍳", hint: "A cheesy TV cooking show: a flamboyant chef with a thick, theatrical Italian accent at a gleaming studio kitchen, kissing his fingers and gesturing wildly, explains the topic as if walking through a recipe, step by step, with real ingredients and utensils standing in for its parts, sizzling pans and satisfying close-ups.", delivery: "gushing through every line with sweeping, passionate flourishes" },
  sports: { label: "Sports commentary", emoji: "🏟️", hint: "Over-the-top live sports coverage: an excitable play-by-play commentator with a booming, breathless voice calls the topic as if it were the final of the century, with slow-motion replays of the key moments, roaring crowds and a deadpan co-commentator's dry asides. Every call is a real fact from the article.", delivery: "calling every line in a breathless, rising play-by-play rush" },
  noir: { label: "Film noir", emoji: "🕵️", hint: "A cheesy 1940s black-and-white film noir: a weary, hard-boiled detective in a trench coat and fedora with a thick, gravelly 1940s New York accent narrates the topic like a case he's cracking, full of moody similes, with rain-slicked streets, venetian-blind shadows, hazy lamplight and a lonely saxophone.", delivery: "drawling every line in a weary, gravelly, hard-boiled monotone" },
  telenovela: { label: "Telenovela", emoji: "🌹", hint: "A lush, melodramatic daytime telenovela: impossibly glamorous original characters with strong, passionate Spanish accents in a sunlit hacienda deliver each fact as a shocking revelation, with gasps, dramatic pauses, slow push-ins on stunned faces and swelling strings. The drama is in the delivery, never in made-up facts.", delivery: "delivering every line as a shocked, breathless revelation with dramatic pauses" },
  bedtime: { label: "Bedtime story", emoji: "🌙", hint: "A cosy bedtime story: a soft-spoken grandmotherly storyteller with a gentle Irish lilt in an armchair by a crackling fire, and the topic told as a cozy tale in warm, storybook-style animation, with a quiet music box under the narration.", delivery: "murmuring every line in a soft, slow, soothing storytelling cadence" },
} as const;
export type Vibe = keyof typeof VIBES;
export const isVibe = (v: unknown): v is Vibe => typeof v === "string" && v in VIBES;

/** How music is used in one clip; see ChapterSchema.music and musicCue(). */
export const MUSIC_CUES = ["theme", "under", "build", "in-scene", "none"] as const;
export type MusicCue = (typeof MUSIC_CUES)[number];

export const ChapterSchema = z.object({
  section: z.number().int().min(0).describe("The [section N] number of the article this chapter explains; 0 for the introduction."),
  dark: z.boolean().describe("True if this chapter covers a war, a dictator or dictatorship, colonial rule, slavery, persecution, a massacre, a disaster, a disease, deaths or victims. Dark chapters are told straight: no jokes, puns or alliteration in their title or line."),
  title: z.string().describe("Short on-screen chapter title, 2-5 words. Can be a pun, unless dark is true: then a plain factual title such as \"Fascist Rule\" or \"World War II\"."),
  beat: z.string().describe("What we SEE in this ~12 second clip: the thing the line explains, shown so the picture helps it make sense (the object at work, the place, the process, the event reenacted). One clear visual action, who or what is on screen, where. 1-2 sentences, present tense."),
  line: z.string().describe("What the host or narrator SAYS in this clip: this chapter's passage of the narration, copied word for word, never a standalone quote. It tells this chapter's fact (the same position in facts) in plain conversational English, so it still teaches that fact with every style word taken out. It picks up where the previous chapter's line left off (what happened next, why, what that meant), and ends by rounding off this scene: a closing clause that lands the thought, often a consequence or a small hint of what comes next. Wit lives in the telling, a wry word or aside now and then, never a punchline on every line (none when dark is true). No hype words (amazing, incredible, remarkable, epic...), no exclamation marks. one or two full sentences, 25-32 words, so it fills 12 seconds of unhurried speech; never a short fragment. Only the spoken words: no stage directions, gestures or sound cues, nothing in brackets or asterisks. No quotes inside."),
  picture: z.number().int().nullable().describe("The [picture N] number from the article to use as the visual reference for this chapter, or null. Only photos that clearly show a place, an object, an animal or an artwork; never a picture of a person (a photo, painting or statue of a real human), and never diagrams, maps, charts or logos."),
  cut: z.boolean().describe("True when this chapter starts with a hard cut to a new scene; false when it continues the previous shot."),
  host: z.boolean().describe("True when the host is seen on screen in this clip; false when only their voice is heard over other footage."),
  music: z.enum(MUSIC_CUES).optional().describe("How music is used in this clip, the way a TV editor scores a show: 'theme' plays the show's theme in full, for the opening and the closing chapter; 'under' plays the theme's instruments steadily beneath the narration, for most chapters, dark ones included; 'build' lets it rise toward a reveal, a turning point or a striking number; 'in-scene' is music we see being played in the scene (the band on stage, a street musician, a radio), with no score over it; 'none' leaves the scene to its own sounds, for at most one or two quiet moments in an episode. Never 'theme' or 'build' on a dark chapter."),
});

export const PlanSchema = z.object({
  show: z.string().describe("The made-up name of this episode's TV show, 2-6 words, specific to the topic (funny unless the topic is serious). Never just 'WikiTV', and never a real person's name."),
  format: z.string().describe("The TV format in a few words, e.g. 'nature documentary', 'breaking news'."),
  bible: z.string().describe("The fixed look and sound of the episode, reused in every clip: the host or narrator (name, exact appearance and wardrobe, or 'off-screen narrator'), their voice (accent, pitch, manner), the set or locations, the visual style, lighting and palette, and the theme music, described only as sound: two or three named instruments, the part each plays (such as a plucked walking line, long held notes, a repeating arpeggio, an off-beat snare), and the tempo (slow, moderate or fast), with instruments chosen for this show's style and era. No mood words (mysterious, mournful, epic, playful, triumphant), no sound effects and no singing, so every clip can name the same instruments. 60-130 words."),
  voice: z.string().describe("The host's or narrator's voice as one phrase, the same voice the bible describes, reused word for word in every clip so it never changes. Write it for this show's host and style, in this order: 'a [man or woman] in [their age], a [role], with a [pitch], [timbre], [pace] voice and a [strength] [accent] accent, [delivery]'. The role is what the host is in this show, in a few words (a West Coast rapper, a nature-documentary naturalist, a breaking-news anchor, a hard-boiled detective, a bedtime storyteller), never a name. The delivery is how they perform every line in this style: the request's host delivery, word for word, or when it gives none, a phrase starting with a verb that fits the style (e.g. 'rapping every line in a laid-back, rhythmic flow that rides the beat'). Pick each part to suit the host; don't default to a deep British narrator. In a funny show the accent is strong (thick, heavy or broad, never light or slight) and the delivery theatrical; in a serious one, a documentary narrator, plain and calm. 20-40 words, no name, no quotes."),
  facts: z.array(z.string()).describe("Written first, before any wording: the facts this episode teaches, one per chapter, in the order the episode tells them. Each is one plain, specific statement taken from the article (what, where, when, who, how, why, how many), with no style, slang or jokes. The first says what the subject is, where and when. Each fact builds on the ones before it, so a newcomer can follow; no fact or event appears twice."),
  story: z.string().describe("Written before the chapters: the episode's through-line in two or three sentences, as the narrator would tell it: the hook it opens with, the chain of events or causes that carries it from chapter to chapter, and how the ending rounds it off by answering the hook."),
  narration: z.string().describe("Written before the chapters: the episode's whole voiceover, as ONE paragraph of flowing storytelling, the way the narrator reads it aloud from start to finish. It has one passage per chapter, in chapter order, each 25-32 words (one or two full sentences): passage N tells fact N, in the host's voice, and runs on from the passage before it. Each chapter's line is then its passage, copied word for word."),
  chapters: z.array(ChapterSchema).describe("The episode in order, as many chapters as the request asks for: a cold open, the article's sections that explain it best, and a closing chapter that rounds the story off."),
});

export type Chapter = z.infer<typeof ChapterSchema>;
export type Plan = z.infer<typeof PlanSchema>;

// Some topics must never get the comedy treatment, whatever style the viewer
// picked. A small model doesn't reliably follow an "except when serious"
// clause, so seriousness is decided first (see /api/plan) and the comedy
// instructions are left out of the prompt entirely for serious topics.
export const SensitivitySchema = z.object({
  serious: z.boolean().describe("True if the topic must be treated soberly, without any humor."),
  why: z.string().describe("A few words on why."),
});

export const SENSITIVITY_SYSTEM = `You decide whether a Wikipedia article may be turned into a light-hearted, jokey TV episode, or must be treated soberly.

Judge what the subject itself IS, not everything it touches. An episode plays its dark chapters straight one by one, so a subject that deals with wars, crises or disasters along the way can still be told with gentle humour.

It is SERIOUS (serious: true) if the subject itself is, or is mainly about: genocide, the Holocaust, war crimes, massacres, terrorism, slavery, wars and battles with casualties, disasters and accidents with deaths, murders and other violent crimes, victims of any of these, suicide, abuse, serious illness or epidemics, religion and sacred figures, living people in the news, or recent politically divisive events. A biography of someone who was persecuted, killed or died violently is SERIOUS.

Otherwise it is fine for gentle comedy (serious: false): animals, food, science, places, objects, inventions, sports, culture, countries and cities, organisations and institutions (including international ones like the United Nations or the European Union, and alliances), political systems, and most history (including wars that are famously comic, like a war against birds). An organisation that keeps the peace, or a country that once fought wars, is not itself a war.

When the subject itself is in doubt, choose serious.`;

const SERIOUS_WORDS = /\b(holocaust|genocide|concentration camp|extermination|massacre|pogrom|war crimes?|terroris[tm]|suicide|murder(ed)?|killed|executed|ethnic cleansing|slavery|enslaved|famine|epidemic|pandemic|mass shooting|lynch(ed|ing)?|torture[ds]?|victims?|atrocit(y|ies)|bombing)\b/i;

/** A word check that runs before the seriousness model: some words always mean serious. */
export function looksSerious(text: string): boolean {
  const hits = text.match(new RegExp(SERIOUS_WORDS.source, "gi")) ?? [];
  return hits.length >= 2 || /\b(holocaust|genocide|concentration camp|massacre|war crimes?)\b/i.test(text);
}

const PLAN_INTRO = `You are the showrunner of WikiTV, a TV channel that turns any Wikipedia article into a short episode, generated live while the viewer watches. A video model turns each chapter you write into one ~12 second clip with sound (picture, ambience, music and spoken lines), and the clips play back to back.

Plan ONE episode, with as many chapters as the request asks for (each chapter is about 12 seconds):
- Chapter 1 introduces the subject to someone who has never heard of it: first what it is, where and when, in plain words (section 0), then the one specific thing that makes it worth watching. Never open on an event, a consequence or a joke before the viewer knows what the subject is.
- Then the parts of the article that explain the subject best, usually in the article's order, but reordered where the story flows better (life before death, cause before effect): what it is, how it works or how it came about, and the specifics that make it interesting. Skip dry or unfilmable sections.
- A long article gets a long episode: cover more of its sections, in order, rather than stretching one section over several chapters or padding with filler.

The episode's job is to EXPLAIN. Someone who knew nothing about the subject should finish it understanding what it is and how it works or why it happened, and remembering a few specifics.
- Every line teaches one concrete thing from its section: a mechanism, a cause and its effect, a number, a name, a date, or a comparison that gives a sense of scale. Never invent facts.
- Explain, don't praise. "Two-thirds of its neurons are in its arms, so each arm can taste and grab on its own" teaches something; "its arms are truly remarkable" doesn't.
- No hype or filler: no empty superlatives (amazing, incredible, remarkable, astonishing, magnificent, wondrous, legendary, dazzling, mind-blowing, epic, truly, fascinating, captivating, marvel, "a testament to"), no lines that only say something is impressive, weird or big, no "welcome to", "folks" or "behold". A question only as a hook that the same or the next line answers. Avoid exclamation marks: let the fact carry the line.
- Each chapter builds on the last, so the episode adds up to an explanation rather than a list of trivia.
- Plan the facts before the words. First list the facts the episode will teach, one per chapter, in an order a newcomer can follow (what it is, then how it came about, how it works or what it looks like and why, then what it led to). Then tell each fact in the host's voice. The style changes how a fact is said, never whether it is said.
- Strip every style word, slang word and joke out of a line, and what is left must still teach its fact. A line that says only that something was wild, big, crazy or over the top teaches nothing.
- Tell each event once. Later lines can point back to it in a few words ("after the quake"), but never tell it again.

NARRATE it. The lines, read one after another, are ONE story told aloud by one storyteller, like the voiceover of a good documentary, not a string of quotes, soundbites or punchlines. Write the narration first, as one paragraph, then cut it into the chapters' lines: that way it is told as one piece.
- Follow a thread: how it came to be, how it works, what happened next, what it led to. Use cause and effect and time order, and let small tensions build (a problem, then how it was solved; a mystery, then the answer).
- Each line opens by picking up the previous scene: the next step, the consequence, the reason, the moment after. Use what a storyteller uses: "it", "they", "there", "that", a callback to something already said, and spoken links where they help ("So...", "But...", "Which is why...", "Then...", "Centuries later...", "By now...", "And that's where..."). Vary them; never the same link twice in a row.
- Each line ends by rounding off its own scene, so every clip feels finished: the sentence carries its fact through to what it meant or led to ("..., so...", "..., which meant...", "..., and that is how..."), often leaning toward the next scene. Never stop on a bare fact or a dangling setup, and never tack a verdict onto the end ("a vital process", "quite agile", "a remarkable adaptation", "truly unique"): that is padding, not a story.
- A line is not a catchy one-liner that could stand on a poster. Don't open a line by restating the subject's name as if starting over ("The octopus is...", "Pizza is...") after the first chapter.
- The narrator talks to the viewer like a storyteller: a little anticipation, a callback to an earlier chapter now and then, never a list read aloud.

A story told across five chapters, on another topic (each line is one ~12 second clip):
1. "Honey is nectar that bees spend their whole lives concentrating. The result keeps so well that a sealed jar can outlast its owner, and the reason starts with one small bee."
2. "She is a forager, and she visits up to a hundred flowers on a single trip, sipping their nectar into a second stomach that she carries all the way home."
3. "Back at the hive, she passes it mouth to mouth to the younger house bees, and with every pass their enzymes split a little more of its sugar into simpler sugars."
4. "Then the whole colony gets to work fanning it with their wings, hour after hour, until barely a fifth of it is water, and in a syrup that thick, no bacteria can survive."
5. "And that is why honey sealed in Egyptian tombs was still good to eat three thousand years later: a preservative built one flower at a time, by bees who never taste the finished jar."

What goes wrong, from a real episode about Sicilian Baroque in an 80s glam rock style. These two opening lines are BAD:
1. "Yo, Sicily! This place got rocked by a killer quake, but out of the rubble, man, it rose up with some seriously over-the-top Baroque style!" (Never says what Sicilian Baroque is, opens on an event the viewer has no context for, and with the slang taken out says nothing.)
2. "Then BAM! The 1693 earthquake smashed towns and killed sixty thousand people, but it also gave architects a blank canvas to build wilder than ever." (Tells the same quake again, jokes about sixty thousand deaths, and "a blank canvas to build wilder" teaches nothing.)
The same opening, done right:
1. "Alright, Sicily, listen up: Sicilian Baroque is the style that dressed this island's churches and palaces in the late 1600s and 1700s, with curving fronts, grinning stone masks and chubby cherubs."
2. "Its big moment came out of a disaster. In 1693 an earthquake flattened whole towns across the south-east of the island and killed around sixty thousand people, so entire cities had to be rebuilt."
3. "That's why a town like Noto looks the way it does: it was rebuilt from scratch on a new site, every street, church and palace in the same new style, all at the same time."`;

const PLAN_FUNNY = `- The last chapter rounds the whole episode off, in the host's character: it brings the story back to the cold open's hook and answers it, says in one specific clause what it all adds up to, and closes with a warm goodbye in the host's own style (a few words, the character's signature sign-off). Never a bare "that's all", "back after the break" or a slogan with nothing in it.

The tone is irreverent: dry, a little cheeky, confident, like a clever friend telling the story over a drink. The humour lives inside the storytelling: a wry word, an understatement or a cheeky aside of a few words in some lines, woven into the sentence, never a punchline tacked on the end of every line. The show style shapes the host, the staging and the voice, not the content: an infomercial host still tells how the thing came to be and how it works. Keep it kind; no mockery of real people.

The same honey story, told by a cheeky host:
1. "So, honey. It is, let's be honest, bee spit, and it is so stubbornly unspoilable that a sealed jar will probably outlive you. Here's how they pull it off."
2. "It all starts with one forager, who hits up to a hundred flowers on a single trip and hauls the nectar home in a spare stomach, like a tiny flying lunchbox."
3. "Back at the hive, she passes it mouth to mouth down the line, which is exactly as glamorous as it sounds, and every pass adds enzymes that split the sugar."
4. "Then the whole colony fans it with their wings until it's barely a fifth water, and in a syrup that thick, bacteria simply give up and die of thirst."
5. "Which is how honey from Egyptian tombs was still edible three thousand years on. So next time you spread it on toast, spare a thought for the bees. Goodnight, everybody."

Commit to the show style and play it big in the delivery: the host is a slightly cheesy, larger-than-life TV character with a strong, unmistakable accent and a few signature mannerisms, and performs every line in character. The character lives mostly in the voice, the staging and the bible; in the words, at most a few words of slang or a catchphrase per line, on top of a line that is plain explanation, and none in most lines. The host is always an original character: never name, play or imitate a real person, in the show name, the bible or the lines.

When a chapter covers something dark (a war, a dictatorship, colonial rule, slavery, persecution, a massacre, a disaster, deaths, victims, illness), mark it dark and play it straight, whatever the show style: a plain, factual title (no puns, alliteration or words like "fiasco"), and a calm line in plain words, with no slang, no sound effects ("BAM", "boom"), no exclamation mark and no playful verbs ("smashed", "rocked", "killer"). Any line that mentions deaths is a dark line.`;

const PLAN_SERIOUS = `- The last chapter is a quiet, respectful close that rounds the story off: it returns to the opening, says specifically why the subject matters, and ends on a calm closing sentence.

This is a SERIOUS topic. Make a sober, respectful documentary. No jokes, puns, gags, wordplay, silly costumes, disguises, fake accents, wacky props, exclamation marks or upbeat music. Chapter titles are plain and dignified. The narrator is calm and measured, usually off-screen. Show places, objects, documents, landscapes and quiet reenactments; never depict violence, suffering or death explicitly. The score is restrained but always there: slow, sustained instruments such as strings, piano or a low synth pad, under every line.

Every chapter's line tells and explains a true fact from its section in plain, careful words, as the next part of one continuous narration.`;

const PLAN_RULES = `Rules:
- One chapter is one clear visual action that fits in 12 seconds. Never cram two events into one.
- Keep one recurring host or narrator with a fixed look and voice (in the bible, and the voice again in voice). Show the subject more than the host: the host is on screen in a few chapters, and in the others we see what they are explaining while they speak over it.
- Visuals must be filmable as live action or high-quality animation: show the subject itself, the places, the people (as generic actors, never as photorealistic depictions of real living people), reenactments, objects. No on-screen text, signs or props with writing, captions, charts, diagrams, maps, graphics or screens. Explain with real things: in a studio format, the subject is on the set as a real object, model or puppet.
- Use the article's pictures (listed with [picture N], their section and caption) as references where a photo clearly shows a place, an object, an animal or an artwork in a chapter. Reuse the best photo of the subject for several chapters if it helps keep the subject consistent. Not every chapter needs one.
- Never pick a picture of a person (a photo, painting or statue of a real human). The video model would copy that person's face, for example onto the host. Real people in the story are played by generic actors.
- Mark host true for the chapters where the host is seen on screen: the first chapter, so viewers meet them, and at most about a third of the rest. In the other chapters the host is only heard, and the picture shows what they explain.
- Score the episode like a TV editor: the theme plays in full in the opening and the closing chapter, plays on under the narration in most chapters (dark ones too, more restrained), and builds toward a reveal now and then: in a long episode, give a couple of turning points a build. Music under the voice is what makes it feel like TV, so leave at most one or two quiet moments with none. When the host performs with music on screen (a band on stage, a kitchen radio, a street musician), mark that chapter in-scene.
- cut is true for the first chapter and whenever the scene changes; false when a chapter continues the same shot as the one before it. Use cuts freely: most chapters start a new scene.

Reply with the plan only.`;

export function planSystem(serious: boolean): string {
  return [PLAN_INTRO, serious ? PLAN_SERIOUS : PLAN_FUNNY, PLAN_RULES].join("\n");
}

export function planMessage(input: { title: string; description: string; digest: string; pictures: string; vibe: Vibe; serious: boolean; length: { min: number; max: number } }): string {
  const vibe: { hint: string; delivery?: string } = VIBES[input.vibe];
  const style = input.serious ? "A sober, respectful documentary (the requested style is overridden because the topic is serious)." : vibe.hint;
  const delivery = input.serious ? SERIOUS_DELIVERY : vibe.delivery;
  const { min, max } = input.length;
  const minutes = (n: number) => (n / 5).toFixed(1).replace(/\.0$/, "");
  return `Article: ${input.title}${input.description ? ` (${input.description})` : ""}

Show style: ${style}
${delivery ? `\nHost delivery (end the voice with it, word for word): ${delivery}\n` : ""}
Length: ${min === max ? max : `${min} to ${max}`} chapters (about ${min === max ? minutes(max) : `${minutes(min)} to ${minutes(max)}`} minutes). This article has enough material for that.

Line length: every line is 25-32 words, one or two full sentences, because each clip is 12 seconds of speech. A line under 22 words leaves the clip half silent, so give it the next step of the story too.

Article pictures:
${input.pictures || "(none)"}

Article text:
${input.digest}`;
}

/** How a serious episode's narrator performs every line, whatever style was asked for. */
const SERIOUS_DELIVERY = "speaking every line in a calm, measured cadence";

/** The most words a host can say clearly in one ~12 second clip. */
export const MAX_LINE_WORDS = 34;

/**
 * Keep a spoken line short enough for one clip. The planner is asked for 25-32
 * words, but the Workers AI fallback model often writes 30 or 40: too long to
 * say in 12 seconds. Cut where a clause really ends (a full stop, a semicolon
 * or colon, or before ", and" / ", while" / ", which"...), keeping at least 10
 * words. With no such place, leave the line alone: long beats garbled.
 */
export function fitLine(line: string): string {
  // Small models sometimes add a stage direction ("(Nod)", "*flexes*"); H3 would read it aloud.
  const text = line.replace(/\s*(\([^)]*\)|\[[^\]]*\]|\*[^*]*\*)/g, "").replace(/([.!?])\s*[.!?]+$/, "$1").replace(/\s{2,}/g, " ").trim();
  const count = (t: string) => t.split(/\s+/).filter(Boolean).length;
  if (count(text) <= MAX_LINE_WORDS) return endLine(text);
  const ends = [/[.!?](?=\s)/g, /[;:\u2013\u2014](?=\s)/g, /,(?=\s+(?:and|but|while|whereas|so|which|because|though)\s)/g];
  for (const pattern of ends) {
    const fits = [...text.matchAll(pattern)].map((m) => text.slice(0, m.index).trim()).filter((t) => count(t) >= 10 && count(t) <= MAX_LINE_WORDS);
    if (fits.length) return `${fits.at(-1)}.`;
  }
  return endLine(text);
}

/** H3 reads a spoken line as a sentence: it must end with ".", "?" or "!" (a trailing comma or dash becomes a full stop). */
function endLine(text: string): string {
  const trimmed = text.replace(/["'\u201c\u201d\u2018\u2019]+$/, "").trim();
  if (/[.!?]$/.test(trimmed)) return trimmed;
  return `${trimmed.replace(/[\s,;:\u2013\u2014-]+$/, "")}.`;
}

/** Which Pika prompt format a clip uses, and the labels it may name. */
export type ClipFormat =
  | { kind: "t2va" }
  /** `host`: <Picture 1> is a close-up of the host from an earlier clip; an article picture, if any, comes after it. */
  | { kind: "ref2va"; pictures: number; tail: number | null; host?: boolean };

export const ShotSchema = z.object({
  subject: z.string().describe("Only when the request gives a reference picture: what the picture shows and exactly what to keep, e.g. 'the emu, retaining its shaggy grey-brown plumage, long neck and red eyes'. Empty string otherwise."),
  summary: z.string().describe("One sentence summarising the clip."),
  shot: z.string().describe("The full visual description of the single 12-second shot, present tense, 3-5 sentences: who and what is on screen with the host's exact look from the bible, the setting, lighting, the one action, and exactly one named camera move. Real things only: no diagrams, maps, graphics, screens, labels or text. Do NOT include any spoken words."),
  manner: z.string().describe("How the line is performed in this clip, as a few words that follow 'says', without the words and without describing the voice itself (the app adds the voice and its delivery): e.g. 'to camera, deadpan', 'quietly, with dry amusement' or 'to camera, rapping on the beat with a cool nod'. Keep to the delivery the voice describes: a rapper still raps, a whispering naturalist still whispers. When the host is heard but not seen, no camera direction: e.g. 'softly, with gentle wonder'. In a funny episode, perform it in character and a little over the top (a dramatic pause, a wink, a flex, a breathless rush), unless the chapter is dark or the topic serious. Always clear, so every word is understood."),
  soundscape: z.string().describe("Ambience, physical sounds and non-verbal human sounds of the clip, one or two sentences. No speech and no music: music heard in the scene goes in shot."),
  music: z.string().describe("Background music only the viewer hears, following this clip's music cue, in 1-3 sentences: name the instruments (the bible's theme instruments, so the show sounds like one show), the part each plays, the tempo and rhythm, and how the volume changes over the clip. It plays from the first second to the last; under speech, one phrase such as 'beneath the voice' is enough. Never write 'the show's theme' (the video model doesn't know it), mood words ('mysterious', 'triumphant', 'sad') or 'very low', 'faint' or 'barely audible': a faint score comes out as no score. Exactly 'N/A' when the cue is none or in-scene."),
});
export type Shot = z.infer<typeof ShotSchema>;

export const DIRECTOR_SYSTEM = `You direct WikiTV, a live TV channel that explains a Wikipedia article as a short episode. A video model (Pika H3 Flex) turns each shot you describe into a ~12 second clip with picture and sound. You describe the next clip only, as structured fields; the app assembles the model's prompt.

Rules:
- One clip is ONE continuous shot of ONE clear action at normal real-time speed. Describe it concretely and visually: subjects, setting, light, palette, motion, and exactly one camera move (slow push in, pan left, crane up, orbit, handheld follow, locked off).
- The model remembers nothing between clips. Restate the host's exact look, wardrobe and the set word for word from the bible every time they are on screen, and keep the same visual style.
- When the clip continues the previous clip, start from where it ended (pose, motion, camera) and keep the same place and light.
- The picture helps explain the line: put what the line talks about on screen, large and clear (the object, the place, the process at work, the event reenacted). Film the subject itself, never on a TV, monitor, poster or picture inside the shot. Any humour is in the host's manner and small touches, never slapstick, silly props or costumes that pull attention from the subject.
- When the host is on screen, show them with the real subject: on location, or beside the object itself. On a set (a news desk, a kids' studio), bring the subject in as a real object or model, never as a backdrop, graphic or inset picture.
- When the host is heard but not seen, keep them out of the shot entirely: the subject fills the frame and the host speaks off-screen.
- When the request gives a reference picture, it is a real photo from the article. Put that subject (animal, object, building, landscape) clearly on screen in the shot, looking exactly like the photo.
- Explain with real things: live action, close-ups, demonstrations, reenactments or naturalistic animation of the subject itself. Never diagrams, maps, charts, arrows, labels, news tickers or chyrons, and never a TV, monitor or screen showing the subject.
- No on-screen text, signs with words, captions, titles, logos or watermarks. No morphing. People are generic actors, never a real person's likeness.
- Music follows the clip's music cue and plays through the whole clip, under the spoken line too: describe it by its instruments, their parts, tempo and volume changes, never by mood or as "the theme". Music played inside the scene (a band, a radio) goes in the shot, with who plays it and what it sounds like, never in music or the soundscape.
- Do not write the spoken line or describe the speaker's voice; the app adds both, the same in every clip. In manner, say only how the line is performed in this clip, in character and in the delivery the voice describes (rapped on the beat, whispered, boomed to camera), with every word still clear.`;

export function directorMessage(r: {
  serious?: boolean;
  title: string;
  show: string;
  format: string;
  bible: string;
  voice?: string;
  chapter: Chapter;
  number: number;
  total: number;
  picture?: string;
  recent: string[];
  clip: ClipFormat;
  nextBeat?: string;
}): string {
  const history = r.recent.length ? r.recent.map((p, i) => `Clip ${i + 1}:\n${p}`).join("\n\n") : "None yet. This is the opening clip.";
  const how = r.clip.kind === "ref2va" && r.clip.tail ? "This clip CONTINUES the previous clip's shot directly." : "This clip starts a NEW scene (hard cut).";
  const tone = r.serious
    ? "\nTONE: serious topic. Play it completely straight: calm, respectful, no humor, no gags, no silly costumes or accents; never show violence or suffering explicitly.\n"
    : "";
  return `Episode: "${r.show}" (${r.format}), explaining the Wikipedia article "${r.title}".
Bible: ${r.bible}${tone}

Latest clips, oldest first:

${history}

Chapter ${r.number} of ${r.total}: "${r.chapter.title}". ${how}
Host: ${r.chapter.host ? "on screen in this clip." : "heard only, not seen. The subject fills the frame and the host speaks off-screen."}${r.voice?.trim() ? `\nHost's voice and delivery (the app adds it; your manner performs this line in it, never against it): ${r.voice.trim()}` : ""}
What we see: ${r.chapter.beat}
Music: ${MUSIC_DIRECTIONS[musicCue(r.chapter, r.number, r.total, r.serious)]}${r.chapter.dark ? " This chapter is dark: slow, sustained, restrained playing, no drums." : ""}
Line that will be spoken (show what it talks about; do not repeat its words on screen): ${r.chapter.line}
${pictureLines(r.clip, r.picture)}${r.nextBeat ? `\n\nNext chapter, for context only (do not show it): ${r.nextBeat}` : ""}`;
}

/**
 * The clip's music cue. Old plans have none, so pick one from the clip's place
 * in the episode; a dark chapter never gets a theme or a build, but keeps a
 * restrained score under the narration.
 */
export function musicCue(chapter: Pick<Chapter, "music" | "dark">, number: number, total: number, serious?: boolean): MusicCue {
  const cue = chapter.music ?? (number === 1 || number === total ? "theme" : "under");
  if (chapter.dark && (cue === "theme" || cue === "build")) return "under";
  if (serious && cue === "build") return "under";
  return cue;
}

/**
 * What the director writes in music for each cue. MiniMax H3 (and so Pika H3
 * Flex) reads music as instruments, tempo, rhythm and volume changes, and a
 * score described as low, sparse or dipping under a line that fills the whole
 * clip comes out as no score at all. So every cue that has music says it plays
 * from the first second to the last, and names the bible's instruments.
 */
const MUSIC_DIRECTIONS: Record<MusicCue, string> = {
  theme: "theme. Every instrument of the bible's theme, each with its part, at the theme's tempo: it opens at full volume and plays on beneath the voice to the last second. Form: '[instrument] [its part], [instrument] [its part] and [instrument] [its part] at a [tempo] tempo open at full volume and continue beneath the voice to the end.'",
  under: "under. Two or three of the bible's theme instruments, each with its part, at a steady tempo, playing from the first second to the last beneath the voice. Form: '[instrument] [its part] and [instrument] [its part] at a [tempo] tempo play steadily beneath the voice from start to finish.'",
  build: "build. One or two of the bible's theme instruments start the clip; name the others that join one by one, and the rhythm and volume rise toward the end, still beneath the voice. Form: '[instrument] [its part] at a [tempo] tempo, joined by [instrument] and then [instrument], gradually increasing in volume toward the end.'",
  "in-scene": "in-scene. No score: the music is played inside the scene, so the shot shows who or what plays it and says what it sounds like, carrying on more quietly while the line is spoken. Music: N/A.",
  none: "none. No music: the scene's own sounds carry it. Music: N/A.",
};

function pictureLines(clip: ClipFormat, picture?: string): string {
  const host = clip.kind === "ref2va" && clip.host;
  const article = clip.kind === "ref2va" && picture && clip.pictures > (host ? 1 : 0);
  const lines = [];
  if (host) lines.push("<Picture 1> is a close-up of the host, taken from an earlier clip. The host is on screen and must look exactly like it: same face, hair and clothes.");
  lines.push(article ? `Article picture (<Picture ${host ? 2 : 1}>): ${picture}` : "Article picture: none (leave subject empty).");
  return lines.join("\n");
}

/** What the host says in one clip, and how. */
export type Speech = {
  /** The plan's line, spoken as written. */
  line: string;
  /** The plan's voice, the same in every clip. */
  voice: string;
  /** True when the host is on screen; false for an off-screen voiceover. */
  onScreen: boolean;
  /** How the line is said in this clip (the director's manner), or empty. */
  manner?: string;
  /** True when the host is <Subject 1>, from a picture of their face. */
  subject?: boolean;
};

/**
 * The spoken part of a clip, written the way MiniMax H3 (which Pika H3 Flex is
 * built on) expects speech: the speaker and their voice outside the tag, one
 * stable speaker ID, and only the language and the exact words inside <d>. Each
 * clip is generated on its own, so the voice is described in full every time.
 * An off-screen line uses the exact phrase "says in an off-screen voiceover"
 * and says that the people on screen keep their lips closed, or they mouth it.
 */
export function spokenLine(s: Speech): string {
  const voice = s.voice.trim().replace(/[.,;:\s]+$/, "");
  const said = (s.manner ?? "").trim().replace(/^says\s+/i, "");
  // Nobody is on camera in a voiceover, so a camera direction there ("to camera") would put the host back in the shot.
  const manner = (s.onScreen ? said : said.replace(/\b(?:straight\s+)?(?:to|into|at)\s+(?:the\s+)?camera\b,?\s*/gi, "")).replace(/^[,;\s]+/, "").replace(/[.,;:\s]+$/, "");
  const words = `<d>[English] ${fitLine(s.line)}</d>`;
  if (!s.onScreen) {
    const who = voice ? `The narrator, ${voice} (S1),` : "The narrator (S1)";
    return `${who} says in an off-screen voiceover${manner ? `, ${manner}` : ""}: ${words} while anyone on screen keeps their lips completely closed.`;
  }
  const host = s.subject ? "<Subject 1> (S1), the host" : "The host";
  const who = s.subject ? `${host}${voice ? `, ${voice},` : ""}` : voice ? `${host}, ${voice} (S1),` : `${host} (S1)`;
  return `${who} says${manner ? ` ${manner}` : ""}: ${words}`;
}

/**
 * The score, said again in the shot's timeline just before the spoken line.
 * Pika H3 Flex drops non_diegetic_music almost entirely while someone speaks,
 * whatever that field says; in test clips the same seed with this sentence in
 * the description kept the music audible between and beneath the words of an
 * off-screen narration. It helps a host speaking on camera much less.
 */
export function musicBed(music: string): string {
  const score = music.trim().replace(/[.\s]+$/, "");
  if (!score || score === "N/A") return "";
  return `Throughout the shot, background music plays continuously, heard clearly between and beneath the words: ${score.charAt(0).toLowerCase()}${score.slice(1)}. `;
}

/** Assemble Pika's prompt format from the director's fields and the plan's spoken line and voice. */
export function assemblePrompt(shot: Shot, speech: Speech, clip: ClipFormat): string {
  const spoken = spokenLine({ ...speech, manner: shot.manner, subject: clip.kind === "ref2va" && Boolean(clip.host) && speech.onScreen });
  const music = shot.music?.trim() || "N/A";
  const action = `${shot.shot.trim()} ${musicBed(music)}${spoken}`;
  if (clip.kind === "t2va") {
    return `integrated_multimodal_description:\n[Shot 1] ${action} No on-screen text.\n\noverall_soundscape:\n${shot.soundscape.trim()}\n\nnon_diegetic_music:\n${music}`;
  }
  const defs: string[] = [];
  const keep: string[] = [];
  let n = 0;
  if (clip.host) {
    n += 1;
    defs.push(`<Subject ${n}> is the host from <Picture ${n}>, retaining their face, hair and clothes exactly.`);
    keep.push(`<Subject ${n}> (appears in [Shot 1]): fully_preserved - the same host as in every other clip.`);
  }
  if (clip.pictures > n) {
    n += 1;
    const subject = shot.subject.trim() || "the subject of the photo, retaining its appearance";
    defs.push(`<Subject ${n}> is ${subject.replace(/\.$/, "")}, from <Picture ${n}>.`);
    keep.push(`<Subject ${n}> (appears in [Shot 1]): fully_preserved - retain the defined appearance.`);
  }
  if (clip.tail) {
    defs.push(`<Video ${clip.tail}> is the previous clip; this clip continues directly from its final moments.`);
    keep.push(`<Video ${clip.tail}>: continue its final moment: the scene, lighting, motion, camera and sound carry across the boundary.`);
  }
  const tag = clip.tail ? "[video continuation]" : "[reference generation]";
  return `subject_definitions:\n${defs.join("\n")}\n\nsummary:\n${tag} ${shot.summary.trim()}\n\nretention_analysis:\n${keep.join("\n")}\n\ndetailed_description:\n[Shot 1] ${action} No on-screen text.\n\noverall_soundscape:\n${shot.soundscape.trim()}\n\nnon_diegetic_music:\n${music}`;
}

// The script editor. The planner writes the facts, the shots and a first
// voiceover in one go, and a small model writing all of that at once strings
// facts together in the article's order with links that aren't true ("Which
// brings us to...", "Long before that..."). So once the plan is ready, a second
// call reads the whole voiceover against the shots, the way a head writer
// reads a script aloud, sets the running order and rewrites every line after
// the first so each one follows from the last. Chapter 1 is already being
// filmed by then, so its line stays as it is.

export const ScriptSchema = z.object({
  order: z.array(z.number().int()).describe("The running order: every chapter number exactly once, in the order the episode airs them, chapter 1 first and the closing chapter last."),
  voiceover: z
    .string()
    .describe("The whole voiceover in that order, as ONE continuous piece read aloud by the presenter from start to finish. Before each chapter's passage, put its marker [N] with the chapter's number, e.g. '[1] ... [3] ... [2] ...'. Each passage is one or two full sentences, 22-32 words, and runs on from the passage before it. Chapter 1's passage is its line, copied exactly."),
});
export type Script = z.infer<typeof ScriptSchema>;

export const SCRIPT_SYSTEM = `You are the head writer of WikiTV, a TV channel that turns a Wikipedia article into a short episode. The showrunner has planned an episode: chapters of about 12 seconds, each with one fact to teach, a shot (what we see) and a first draft of the voiceover line. Read the voiceover aloud from start to finish with the shots in front of you, as a presenter would before recording it. The first draft was written one fact at a time and read like a list, so you get each chapter's fact and shot instead. Set the running order, then write the voiceover again from chapter 2 on, from scratch, as ONE continuous piece told by one presenter, from each chapter's fact and shot: write it the way you would say it, in one go, not line by line.

1. Running order first. Decide the order a presenter would tell these chapters in: what the subject is; where it came from, in time order; how it works or how it is made; how it spread and what it became; where it stands today. Keep chapters on the same thread together, as three to five segments a viewer can feel (say: where it came from, how it works, how it lives, what people made of it). Time only moves forward within a segment, unless a line says why it goes back. Chapter 1 stays first. Any chapter can close the episode: pick the one that makes the best ending (often the one that answers what chapter 1 set up), not a leftover fact.

2. Every join is true. Before writing a passage, know how it follows the one before it: the next moment in time ("Nine centuries later..."), the next place ("Across the Atlantic..."), a consequence ("Because of that..."), a contrast ("But..."), or a callback that picks up a person, place, object or word from the line before. When the episode moves to a new thread (from history to how it is made, say), don't force a link: turn the corner the way a presenter does, with a short question or signpost the passage then answers ("So what actually goes on one?"). If neither works, the order is wrong: change it. Never use a link the facts don't support, and never a filler link: "Which means", "Which brings us to", "Then", "Everything changed", "But wait, there's more", "Little did they know".

3. Write to picture. Each line talks about what we see in its chapter's shot, so the words and the picture land together.

4. Every line lands. It finishes its own thought in full sentences. No teaser fragments or trailing hooks ("Which led directly to the streets of Naples.", "And how it cooks is pure theater."), no verdicts tacked on the end ("a global food revolution", "truly unique"). A presenter may set up the next chapter two or three times an episode, only as a full clause promising something the next line delivers: "..., and to see why, you have to go to Naples."

5. Keep the facts, in your own words. Each line teaches its chapter's fact, with its names, numbers and dates exactly, but said the way a person says it aloud, never in the fact's written wording ("the bottom of the pizza is called the crust" is how a list reads, not a presenter). Add nothing that isn't in the chapter's fact, its draft line or its shot. When a fact is short, add a concrete detail from the chapter, never padding or hype.

6. Keep the host. The presenter is the character the host line describes, all the way through, not only in chapter 1: in a funny show, about every other passage has a touch of them (a turn of phrase, an aside, a pet word), always on top of a line that explains. A dark chapter is plain and calm. In a serious episode every line is plain and calm.

7. Sound like one person talking. Vary how lines open: never two in a row the same way, and never restart with the subject's name after chapter 1. Use "it", "they", "there" and callbacks the way people do when they tell a story.

8. Open and close. Chapter 1 is already on air: copy its line exactly, and make chapter 2 follow from it. The closing chapter rounds the episode off: it comes back to what chapter 1 set up and answers it, and ends with the host's sign-off.

9. Write it to be heard. Short clauses, the important word at the end, numbers said simply ("fifty kilos", "under a gram"). Never technical terms the viewer can't picture unless the line says what they are.

Each line is one or two full sentences, 22-32 words, so it fills 12 seconds of speech. Only the spoken words: no stage directions, nothing in brackets, no quotes inside, no exclamation marks unless the host's delivery calls for them.

A join that doesn't work, from a real episode about pizza:
"That very word first appeared in a chilling document demanding a tenant give the bishop of Gaeta twelve pizzas annually. Which led directly to the streets of Naples."
"Then, the dark secret of Naples emerged, where Raffaele Esposito is credited with creating the modern version at the end of the nineteenth century. And how it cooks is pure theater."
(A teaser fragment, a filler "Then", a made-up "dark secret", nine centuries skipped without a word, and a tail about cooking that the next shot doesn't show.)
The same two chapters, written as one presenter:
"The word itself first turns up in 997, in a Latin lease from Gaeta, up the coast from Naples, where a tenant owed the bishop twelve pizzas a year."
"Nine centuries later, in Naples itself, a pizza maker named Raffaele Esposito is credited with making the modern version, with tomato and mozzarella, at the end of the 1800s."

Reply with the order and the voiceover only.`;

/** What the script editor reads about one chapter. */
export type ScriptChapter = Pick<Chapter, "title" | "beat" | "line" | "dark" | "host"> & { fact?: string };

export function scriptMessage(r: { title: string; serious: boolean; vibe?: Vibe; show: string; format: string; voice?: string; story?: string; chapters: ScriptChapter[] }): string {
  const chapters = r.chapters
    .map((c, i) => [
      `Chapter ${i + 1}${i === 0 ? " (already on air: keep its line exactly)" : i === r.chapters.length - 1 ? " (planned as the close)" : ""}: "${c.title}"${c.dark ? " (dark: play it plain)" : ""}`,
      c.fact ? `Fact: ${c.fact}` : "",
      `Shot: ${c.beat}${c.host ? " The host is on screen." : " The host speaks off-screen."}`,
      i === 0 || !c.fact ? `${i === 0 ? "Line (on air, keep exactly)" : "Draft, for its facts only"}: ${c.line}` : "",
    ].filter(Boolean).join("\n"))
    .join("\n\n");
  return `Article: ${r.title}
Show: "${r.show}" (${r.format})${r.serious ? "\nThis is a SERIOUS topic: a sober, respectful documentary, every line plain and calm, no jokes." : r.vibe && r.vibe !== "auto" ? `\nShow style: ${VIBES[r.vibe].hint}` : ""}
Host: ${r.voice?.trim() || "the show's narrator"}
${r.story ? `Story: ${r.story}\n` : ""}
${chapters}`;
}

/** The editor's script after checking: the airing order (plan indexes) and the line for each, in that order. */
export type ScriptEdit = { order: number[]; lines: string[] };

/**
 * Check the editor's script against the plan, or return null to keep the plan
 * as it is. The order must name every chapter once, chapter 1 first. Chapter 1 keeps its line (it is already being filmed), and a
 * line that came back too short or too long keeps its draft.
 */
export function checkScript(script: Script | undefined, lines: string[]): ScriptEdit | null {
  const n = lines.length;
  const order = (script?.order ?? []).map((c) => c - 1);
  if (order.length !== n || new Set(order).size !== n || order.some((i) => !(i >= 0 && i < n)) || order[0] !== 0) return null;
  // Split the voiceover at its [N] markers: each passage is the line of chapter N.
  const passages = new Map<number, string>();
  for (const m of (script?.voiceover ?? "").matchAll(/\[(\d+)\]\s*([^[]*)/g)) passages.set(Number(m[1]) - 1, m[2].trim());
  const words = (t: string) => t.split(/\s+/).filter(Boolean).length;
  return {
    order,
    lines: order.map((i) => {
      const line = fitLine(passages.get(i) ?? "");
      return i === 0 || words(line) < 15 || words(line) > MAX_LINE_WORDS ? lines[i] : line;
    }),
  };
}

/**
 * The plan's chapters in the script's order, with its lines. A chapter that was
 * to continue the shot before it starts a new scene if a different chapter now
 * comes before it. The close keeps the planned close's music (the theme), and
 * the planned close, if it moved, plays on under the narration instead.
 */
export function applyScript<C extends Pick<Chapter, "line" | "cut" | "music">>(chapters: C[], edit: ScriptEdit): C[] {
  const last = chapters.length - 1;
  const out = edit.order.map((i, k) => ({ ...chapters[i], line: edit.lines[k], cut: chapters[i].cut || (k > 0 && edit.order[k - 1] !== i - 1) }));
  if (edit.order[last] !== last) {
    out[last] = { ...out[last], music: chapters[last].music ?? "theme" };
    const moved = edit.order.indexOf(last);
    if (out[moved].music === "theme") out[moved] = { ...out[moved], music: "under" };
  }
  return out;
}

/** A chapter as the planner API returns it: the plan's fields plus what the client needs to film and follow it. */
export type PlannedChapter = Chapter & { heading: string | null; pictureSrc: string | null; pictureCaption: string | null };
export type PlanResponse = {
  plan: Omit<Plan, "chapters"> & { chapters: PlannedChapter[] };
  serious: boolean;
  /** The model that wrote the plan (the configured one, or the Workers AI fallback). */
  model: string;
  ms: number;
};

/** What the Worker tells the injected client about the page it is on. */
export type PageData = { slug: string; title: string; lang: string; watchable: boolean; autoWatch: boolean; vibe: Vibe; mobile: boolean; mainPage: boolean; analytics: Analytics | null };

/** Where the browser sends usage analytics (PostHog), when the Worker has a key. See src/worker/analytics.ts. */
export type Analytics = { key: string; apiHost: string; uiHost: string };

// Keeping the host the same: the video model redraws the host from the bible's
// words in every clip, so their face drifts. While the host is on screen, the
// app samples frames, asks a vision model for a box around the host's head and
// how clear it is, and keeps the clearest crop as a reference picture for the
// host's later clips (see src/client/host.ts and docs/EPISODES.md).

/** How clearly a frame shows the host's face, from 0 to 3. */
export const FACE_CLARITY = [
  "the host isn't in the picture",
  "small, turned away, or blocked",
  "visible but blurry or at an angle",
  "sharp, front-on, and unblocked",
];

export const FaceSchema = z.object({
  found: z.boolean().describe("True if the host's head is visible in the frame."),
  // Gemini's own box format: [ymin, xmin, ymax, xmax], each from 0 to 1000.
  box_2d: z.array(z.number()).describe("A tight box around just the host's head, as [ymin, xmin, ymax, xmax] scaled from 0 to 1000. Empty if not found."),
  clarity: z.number().int().min(0).max(3).describe(`How clearly the frame shows the host's face: ${FACE_CLARITY.map((c, i) => `${i} = ${c}`).join("; ")}.`),
});
export type FaceAnswer = z.infer<typeof FaceSchema>;

export function facePrompt(host: string): string {
  return `This is a frame from a TV show. The host is: ${host}

Find the host's head. Give a tight box around just the head (about as wide as the head, not the shoulders), and score how clearly the face is shown. If several people are visible, pick the one who matches the host's description.`;
}

/**
 * Whether an article picture can be a reference for the video model. Pictures
 * of people are never used (the model would copy the face), and neither are
 * pictures it can't film from (maps, flags, charts, logos, diagrams).
 */
export const PICTURE_KINDS = [
  "photo of a place, building or landscape",
  "photo of an object, food, plant or animal",
  "artwork without people",
  "portrait or photo of people",
  "painting or statue of people",
  "map",
  "diagram, drawing, chart or graph",
  "flag, coat of arms, logo or symbol",
  "text or document",
] as const;

/** The kinds of picture the video model can work from. Everything else is skipped. */
export const FILMABLE_KINDS: readonly string[] = PICTURE_KINDS.slice(0, 3);

export const PictureCheckSchema = z.object({
  kind: z.enum(PICTURE_KINDS).describe("What the picture mainly shows. People count only when they are a main subject, not small figures in a landscape or a crowd far away."),
});

export const PICTURE_CHECK_PROMPT = "What kind of picture is this, from a Wikipedia article? Pick the one kind that fits best.";
