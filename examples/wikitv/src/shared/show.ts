import type { Chapter, Plan, Script, Shot } from "./schemas";

// Prompts for the two language-model steps: the planner turns an article into
// a short TV episode, and the director describes each chapter as one ~12 s
// Pika H3 Flex clip. docs/EPISODES.md explains both. The formats the models
// answer in (PlanSchema, ShotSchema and the rest) are in schemas.ts, which
// only the Worker imports: this file also runs in the browser, so it has no zod.
// Pika's prompt formats follow github.com/Pika-Labs/Pika-H3-Flex
// docs/prompt-guidance.md, and the speech rules MiniMax H3's own prompt guides
// (huggingface.co/MiniMaxAI/MiniMax-H3, docs/), which Pika H3 Flex is built on; the continuity rules for the director are adapted
// from DreamVerse Harness (MIT, see NOTICE).

// A show style is four things the planner reads: `hint` is the format, its host and its moves
// (how it opens, turns and signs off), `frame` is how the format recasts the article's true story
// (a telenovela's love story, a noir's case), `broll` is the footage its crew shoots, and
// `delivery` is how the host performs every line.
export const VIBES = {
  auto: {
    label: "Surprise me",
    emoji: "🎲",
    hint: "Pick the TV format this article was born for and name it in format: a real genre with its own look and moves (a heist caper for a bank, a travel show for a city, a true-crime special for a famous theft, a space-race newsreel for a rocket), never a plain documentary. Recast the article's story in that genre's terms (a heist has a crew, a plan and a vault; a travel show has a journey with stops), with real things from the article in every role. Play it big: a larger-than-life original host with a strong accent and a cheesy, irreverent edge, the genre's own way of opening, turning and signing off, and the cutaways that genre is known for.",
  },
  documentary: {
    label: "Nature doc",
    emoji: "🦎",
    hint: "A hushed, prestige nature documentary, played a little too seriously: a plummy, velvet-voiced elderly British naturalist crouched in the undergrowth, whispering about the subject as if it might bolt, even when it is a teapot or a tax law. Everything is wildlife to him: it has a habitat, a daily routine, rivals and a season, and the article's facts are its behaviour. Its moves, each used once at its own moment: 'Here, in its natural habitat...', 'Watch closely now.', 'But it is not alone.', a held breath before each reveal, and a murmured farewell as the subject slips out of sight. Long, dramatic pauses and deadpan understatement.",
    frame: "The subject is the creature under observation, whatever it really is: the episode watches where it lives, how it gets through a day, its rivals, its courtship and its young, as a naturalist watches behaviour in the wild.",
    broll: "Wildlife-film footage: long-lens shots through leaves and grass, macro close-ups with a sliver of focus, slow motion of the one decisive movement, time-lapses of clouds, tides and seasons turning, sweeping aerials over the habitat at golden hour, and the naturalist peering out of a hide.",
    delivery: "whispering every line in a slow, hushed, conspiratorial cadence with long, dramatic pauses",
  },
  news: {
    label: "Breaking news",
    emoji: "📺",
    hint: "Cheesy 24-hour breaking news that treats the topic as the story of the century, even when it happened eight hundred years ago: a square-jawed anchor with a booming, over-enunciated American newsreader voice at a glossy desk, stern looks to camera, and a breathless, windswept reporter live at the scene. It runs like a bulletin, and its moves, each used once at its own moment, are: 'This just in', 'We go live to the scene', 'We can now confirm', 'Sources close to' the subject, 'Back to you in the studio' and 'More on this story as it develops'. Every update is a real fact from the article.",
    frame: "The article's story is breaking tonight, however long ago it happened: every chapter is a development in a running story, with a correspondent at the scene, eyewitnesses in the dress of the time and an expert in the studio.",
    broll: "News footage: helicopter shots circling the scene, shaky handheld pictures from the ground, the reporter live on location clutching a foam microphone, an unlabeled map or a view from orbit showing where it happened, grainy archive-style film for the back story, and crowds, sirens and flashing cameras.",
    delivery: "booming every word in a clipped, over-enunciated newsreader cadence with stern, dramatic pauses",
  },
  infomercial: {
    label: "3am infomercial",
    emoji: "📞",
    hint: "A cheesy 3am infomercial that sells the topic as if you could order it tonight: a grinning, fast-talking host with a big, brassy New Jersey accent, an amazed co-host who can't believe her eyes, and a whooping studio audience. It follows the pitch, and its moves, each used once at its own moment, are: 'Has this ever happened to you?' over a clumsy problem, the live demonstration, 'But that's not all', a stunned testimonial, and 'Operators are standing by' to close. Every selling point is a real fact from the article (how it works, what it does, real numbers), never empty hype.",
    frame: "The subject is the product on sale tonight: its origin is the problem it solved, its features are live demonstrations, the people who took it up are testimonials, and the offer keeps getting better.",
    broll: "Infomercial footage: black-and-white 'before' scenes of hapless people struggling without it, the subject turning on a display stand under sparkling studio lights, extreme close-ups of the demonstration, slow-motion pours, slices and wipes, the audience gasping and leaping to their feet, and a row of operators answering ringing telephones.",
    delivery: "pitching every line in a fast, brassy, high-energy sales patter",
  },
  kids: {
    label: "Kids' TV",
    emoji: "🧸",
    hint: "A sugary children's TV show, and all of it is animated: a 3D-animated family feature film, never live action and never real footage. Rounded, stylised characters with big expressive eyes and soft, appealing shapes; warm bounce light, saturated candy colours, tactile surfaces, gentle depth of field. The host is a wide-eyed, sing-song animated character with a bouncy, exaggerated voice who explains things simply and clearly, with a small, squeaky, fuzzy animated sidekick whose questions set up each explanation. Every person, animal, place and object in every chapter is drawn in that same animated look, the people of the past included. The bible's look says so first, in those words, so every clip repeats it. It runs like a kids' show, and its moves, each used once at its own moment, are: 'Today we're finding out about...', 'Can you guess?', counting things out together, the sidekick getting it wrong before the host puts it right, 'That's right!', and a wave goodbye until next time. Simple words, real facts.",
    frame: "The subject is today's special guest in the host's animated world: the sidekick meets it, counts it, tries it, gets it wrong and is put right, and the episode is today's lesson, with a recap everyone can say together.",
    broll: "Animated cutaways in the same 3D family-film look: a storybook world that pops up and builds itself, a toy-box globe or painted map with a little toy travelling across it, bright close-ups of the subject as a friendly animated object, and the places of the story as colourful animated sets seen from a child's height. Never real footage.",
    delivery: "bouncing through every line in a bright, sing-song lilt",
  },
  trailer: {
    label: "Movie trailer",
    emoji: "🎬",
    hint: "A cheesy blockbuster movie trailer for the article: a gravel-voiced, booming narrator who leans hard on every word, and the real story cut like a summer epic. Its moves, each used once at its own moment: it opens 'In a world...' (or 'In a time...', 'One city...'), raises the stakes act by act with 'But when...', 'Now...' and 'Only one...', drops to a whisper for the darkest hour, and ends on a 'This summer' tagline that says how the real story came out. Each line is one concrete event of the real story, in order (who did what, when, and what happened next), in short, punchy trailer cadence, never vague grandeur.",
    frame: "The article is this summer's blockbuster: the subject is the hero, what stood against it is the villain, its turning points are the set pieces, and every chapter is a shot from the film.",
    broll: "Trailer footage, every shot a money shot: sweeping aerials over the real location at dawn, slow-motion hero shots, silhouettes against fire, storm or sunrise, a slow push in on one telling object, charging crowds and armies, a gloved hand sweeping across an old unlabeled map, and lens flares, dust and embers in the air.",
    delivery: "growling every word in a slow, booming trailer cadence that leans hard on each word",
  },
  history: {
    label: "History reenactment",
    emoji: "🏛️",
    hint: "A slightly hammy history-channel docudrama: an intense presenter in a tweed jacket with a rich, theatrical Received Pronunciation voice strides through overacted costumed reenactments, stopping to explain what happened and why while the scene carries on behind him. It tells history as a thriller in the present tense, and its moves, each used once at its own moment, are: 'The year is...' with the real year, 'Picture the scene.', 'What he does next changes everything.', 'But he has made one fatal mistake.', and a slow turn to camera for the verdict of history. Every twist is a real event from the article.",
    frame: "Every chapter is a scene from the time, played in costume: the people who were there, in their rooms, workshops and streets, doing what the fact says they did.",
    broll: "Docudrama footage: candlelit reenactments with costumed actors, quills scratching and wax seals pressed in close-up, a finger tracing a route across an antique unlabeled map, slow moves over old paintings and engravings, museum objects turning in a spotlight, and drone shots over the real ruins, castles and battlefields as they stand today.",
    delivery: "declaiming every line with theatrical intensity in rolling, dramatic phrases",
  },
  // Hosts below are archetypes, never a real person: the video model would copy a real face or voice.
  rapper: {
    label: "West Coast rap",
    emoji: "🎤",
    hint: "A laid-back West Coast hip-hop video, cranked up: an original rapper character called Lil' Breeze, in sunglasses and a bucket hat, leaning back in a bouncing lowrider or a sunny backyard, rapping each fact in a laid-back, rhythmic flow that rides a mellow G-funk beat, in a heavy Californian drawl, stretching his vowels and landing a half-rhyme at the end of each line. It plays like a rap video, and its moves, each used once at its own moment, are: a shout-out to the subject and where it's from, verses that tell its come-up in order from humble start to the top, a line for the rivals it left behind, a little West Coast slang, and a peace-out sign-off. Rapped on the beat, never sung; clean language.",
    frame: "The subject is the legend the track is about: where it came from, who doubted it, its rivals, its come-up and its crown, told the way a rapper tells his own rise.",
    broll: "Rap-video footage: low-angle fisheye shots, a lowrider bouncing on its hydraulics down a palm-lined boulevard, slow-motion walks toward the camera, golden-hour drone shots over the subject's home turf, the crew nodding along behind, and the subject itself filmed from below like a prized possession, gleaming.",
    delivery: "rapping every line in a laid-back, rhythmic flow that rides the beat",
  },
  bodybuilder: {
    label: "Austrian bodybuilder",
    emoji: "💪",
    hint: "A cheesy 80s workout tape: an original Austrian bodybuilder character called Franz Flexmeister, with enormous muscles and a tank top, with a very thick, heavy Austrian-German accent (hard consonants, 'ja', clipped and deadpan). He explains every fact mid-workout in short, confident sentences, comparing it to reps, protein and pumping iron. It runs like a training session, and its moves, each used once at its own moment, are: a warm-up that says what the subject is, facts counted out like reps, 'No pain, no gain' at the hardest part of the story, the subject's rivals dismissed as puny, and a final pose and a cool-down to sign off.",
    frame: "The subject is in training for greatness: its humble start is the 'before' picture, every stage of its history is a heavier set, and its peak is competition day.",
    broll: "80s workout-video footage with a soft videotape look: training montages, chalk dust bursting in slow motion, straining close-ups, the subject itself lifted, measured and admired like a trophy, an aerobics class in neon leotards and leg warmers keeping time behind, and heroic low-angle poses against a sunset.",
    delivery: "barking every line in short, clipped, deadpan bursts",
  },
  glamrock: {
    label: "80s glam rock",
    emoji: "🎸",
    hint: "A cheesy 80s glam-metal music video: an original band with huge teased hair, spandex, leather and eyeliner on a smoky stage with lasers and pyrotechnics. The raspy, swaggering frontman, with a big Sunset Strip rocker drawl, shouts each fact to the crowd between wailing guitar riffs, with big synth stabs and a pounding drum beat that keep playing under his words. It plays like a stadium show, and its moves, each used once at its own moment, are: 'Are you ready?' to open, each fact a shout-out the crowd roars back at, the lights dropping for a power-ballad moment at the most tender fact, a guitar solo into the biggest one, and 'Thank you, goodnight!' to close.",
    frame: "The subject is the rock star: the article is its rise from nowhere, its years of excess, its fall and its comeback tour, sung from the stage.",
    broll: "80s music-video footage: pyrotechnics and laser fans through smoke, wind machines, crash zooms, a sea of raised fists and lighters, slow-motion hair and spinning guitars, and the subject itself filmed like a rock star: on a smoking pedestal in coloured stage light, or from a helicopter at sunset.",
    delivery: "shouting every line to the crowd like a stadium shout-out, with raspy rock-star swagger",
  },
  cooking: {
    label: "Cooking show",
    emoji: "🍳",
    hint: "A cheesy TV cooking show: a flamboyant chef with a thick, theatrical Italian accent at a gleaming studio kitchen, kissing his fingers and gesturing wildly, explains the topic as if it were a recipe, with real ingredients and utensils standing in for its parts. It follows the recipe, and its moves, each used once at its own moment, are: the ingredients laid out first, 'First, we take...', 'Now, a pinch of...', 'We let it simmer' for the real number of years, a taste and a gasp, a kitchen disaster at the story's setback, and the finished dish carried to camera with 'Buon appetito'.",
    frame: "The story is tonight's recipe: the facts are the ingredients, added in the order history added them, with heat, time and one secret, and the finished dish is what the subject became.",
    broll: "Food-show footage: overhead shots of ingredients laid out on a wooden board, macro close-ups of sizzling, pouring and bubbling, slow-motion tosses and sprinkles, steam curling in warm light, quick hands at work, the finished dish turning on its plate, and sunny cutaways to where the 'ingredients' come from: the real places and things of the story.",
    delivery: "gushing through every line with sweeping, passionate flourishes",
  },
  sports: {
    label: "Sports commentary",
    emoji: "🏟️",
    hint: "Over-the-top live sports coverage: an excitable play-by-play commentator with a booming, breathless voice calls the topic as if it were the final of the century, and a deadpan co-commentator adds dry asides. It is called like a match, and its moves, each used once at its own moment, are: the pre-game build-up, 'And they're off', the big moments called as they happen, 'Let's see that again' for the replay, the numbers at half-time, an upset nobody saw coming, and the final whistle. Every call is a real fact from the article.",
    frame: "The story is a match: two real sides from the article, a score that changes with each fact, a foul, a comeback, extra time and the final whistle.",
    broll: "Live-sports footage: a blimp shot high over the venue, long-lens tracking of the action, super-slow-motion replays of the decisive moment from a second angle, the stands roaring and doing the wave, a tense bench, and the two commentators in headsets in their booth.",
    delivery: "calling every line in a breathless, rising play-by-play rush",
  },
  noir: {
    label: "Film noir",
    emoji: "🕵️",
    hint: "A cheesy 1940s black-and-white film noir: a weary, hard-boiled detective in a trench coat and fedora with a thick, gravelly 1940s New York accent narrates the topic like a case he's cracking, full of moody similes. It unfolds like a case, and its moves, each used once at its own moment, are: 'It was a night like any other when' the subject walked in, clues turned over one by one, a lead that goes cold, 'That's when it hit me' for the key fact, and 'Case closed' at the end. The clues are the article's real facts.",
    frame: "The story is a case: the article's central question is the mystery, the facts are clues, real people and things from the article are the witnesses and the suspect, and the last chapter names who did it.",
    broll: "Black-and-white noir footage: hard shadows through venetian blinds, rain running down glass, tilted angles, silhouettes in doorways, evidence laid out under a desk lamp, a wall map pinned with objects and string and no writing, a magnifying glass over the telling detail, footsteps down a wet alley, and the skyline at night from a rooftop.",
    delivery: "drawling every line in a weary, gravelly, hard-boiled monotone",
  },
  telenovela: {
    label: "Telenovela",
    emoji: "🌹",
    hint: "A lush, melodramatic daytime telenovela: impossibly glamorous original characters with strong, passionate Spanish accents in a sunlit hacienda deliver each fact as a shocking revelation. It plays like an episode, and its moves, each used once at its own moment, are: a breathless 'Previously...', a secret confessed ('All these years...'), 'It cannot be!', a rival sweeping in at the story's turn, a long stunned stare, and a cliffhanger before the goodbye. The drama is in the delivery, never in made-up facts.",
    frame: "The story is a love story: the subject and whatever the article ties it to most closely (its city, its maker, its other half) are the lovers, what kept them apart is the obstacle, a real rival from the article sweeps in, a secret from its past comes out, and at the end they are reunited or parted for ever. A recurring cast in the hacienda plays these roles.",
    broll: "Soap-opera footage in soft focus and warm light: crash zooms onto stunned faces, a glass dropped in slow motion, wind in long curtains, a sweeping staircase, hazy flashbacks with a glow around them, thunder over the hacienda, and the subject itself revealed like a long-lost twin, turning slowly to the camera.",
    delivery: "delivering every line as a shocked, breathless revelation with dramatic pauses",
  },
  bedtime: {
    label: "Bedtime story",
    emoji: "🌙",
    hint: "A cosy bedtime story: a soft-spoken grandmotherly storyteller with a gentle Irish lilt in an armchair by a crackling fire, with a quiet music box under the narration. It is told as a fairy tale, and its moves, each used once at its own moment, are: 'Once upon a time, in' the real place and time, the subject as its small hero setting out, three things that happen to it, 'And do you know what happened next?', 'And so, to this very day...', and a whispered goodnight.",
    frame: "The story is a fairy tale: once upon a time the subject is the little hero who sets out, meets helpers and troubles from the article, and comes home changed, in a hand-painted storybook world.",
    broll: "Storybook footage: the pages of a picture book turning to paper-cut and watercolour scenes that gently come alive, a hand-painted map with a tiny lantern crossing it, toy-like miniature towns under starlight, snow or fireflies drifting past, and the fire, the armchair and a sleeping cat.",
    delivery: "murmuring every line in a soft, slow, soothing storytelling cadence",
  },
} as const;
export type Vibe = keyof typeof VIBES;
export const isVibe = (v: unknown): v is Vibe => typeof v === "string" && v in VIBES;

/** How music is used in one clip; see ChapterSchema.music and musicCue(). */
export const MUSIC_CUES = ["theme", "under", "build", "in-scene", "none"] as const;
export type MusicCue = (typeof MUSIC_CUES)[number];

// Some topics must never get the comedy treatment, whatever style the viewer
// picked. A small model doesn't reliably follow an "except when serious"
// clause, so seriousness is decided first (see /api/plan) and the comedy
// instructions are left out of the prompt entirely for serious topics.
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

/**
 * The English name of a Wikipedia edition's language ("cs" is "Czech"), which is
 * how MiniMax H3 tags a spoken line: <d>[Czech] …</d>. An edition whose code
 * names no language is told in English.
 */
export function languageName(lang?: string): string {
  if (!lang || lang === "simple") return "English";
  // Wikipedia's codes for Cantonese, Min Nan and Classical Chinese aren't the standard ones.
  const code = { "zh-yue": "yue", "zh-min-nan": "nan", "zh-classical": "lzh" }[lang] ?? lang;
  try {
    const name = new Intl.DisplayNames(["en"], { type: "language" }).of(code) ?? code;
    return name === code ? "English" : name.replace(/\s*\(.*$/, "");
  } catch {
    return "English";
  }
}

/** What the planner and the script editor are told when the article isn't in English. The video model's instructions stay in English; what is said and shown as text is in the article's language. */
function inLanguage(language: string, fields: string): string {
  return `Language: this article is in ${language}, and so is the episode. Write ${fields} in natural, idiomatic ${language}, the way a ${language} television writer would, never as translated English. Say the format's moves and the host's catchphrases the way ${language} television says them. Names of people and places are spelled as the article spells them.`;
}

const PLAN_INTRO = `You are the showrunner of WikiTV, a TV channel that turns any Wikipedia article into a short episode, generated live while the viewer watches. A video model turns each chapter you write into one ~12 second clip with sound (picture, ambience, music and spoken lines), and the clips play back to back.

Think like someone who makes short videos for a living. The viewer can leave at any second, and the best episodes are watched to the end and sent to a friend. An article is organised for looking things up; an episode is organised to be watched. So don't summarise the article: find the story in it, and tell that.

Plan ONE episode, with as many chapters as the request asks for (each chapter is about 12 seconds):
- Find the hook first: the most surprising true, specific thing in the article, the one a viewer would repeat to a friend (a strange origin, a record, a mistake, a rivalry, something everyone gets wrong, a number that is hard to believe). It raises a question, and the episode is the answer. The hook is in the article, told as the article tells it. For a broad subject (a city, a country, a whole kind of animal) the story is still the subject's own: the hook is where the episode comes in and where it lands, and the chapters between are the subject's real turning points, never facts bent to fit the hook.
- Chapter 1 is the cold open. In one line it gives the hook and says what the subject is, where and when, in plain words (section 0), for someone who has never heard of it, so the viewer knows what they are watching and what question it will answer. Never open on an event or a joke the viewer has no context for, on a greeting, or on a definition with no hook in it.
- Then tell it as a story with a shape, not as the article's table of contents:
  - the set-up: where and when we are, and how it began;
  - the build: each chapter a new turn (a problem and how it was solved, a rival, a setback, a discovery, a change of fortune), each one raising the stakes or the scale;
  - a turn near the middle: the thing most people don't know or get wrong, or the moment everything changed;
  - the payoff: the chapter that answers the cold open's question;
  - the close.
  In five or six chapters that is: the cold open, one chapter of set-up, two or three turns, and a last chapter that is the payoff and the close in one.
- With so few chapters, each one is rich. Its line carries two things from the article: the step of the story, and the one detail that makes it stick (who did it, by name; the odd number; the object in their hand; what it cost them; what people said). Choose the turn that has such a detail over the one that is only important, and put a person in it wherever the article has one.
- Give the story stakes, where the article has them: what could have gone wrong, who stood to lose, what nobody expected, what it cost. A turn with something at stake is a scene; a turn without it is a fact.
- Every chapter must earn its 12 seconds. Take the article's most vivid, strange, human and specific material, wherever it sits, and reorder it where the story flows better (life before death, cause before effect). Skip what is dry or unfilmable, however much room the article gives it: lists, administration, statistics, the economy, climate, transport, twin towns. A chapter whose fact would not make a viewer think "I didn't know that" is cut.
- The episode is short, however long the article: ONE story, the one the hook starts, told through to its answer. Pick the few turns that carry it from the question to the answer and leave the rest out, good material included: a second story, a tour of countries or periods, a list of kinds or uses. Every chapter between the first and the last is a step toward the answer; one that only adds another fact about the subject is cut.
- Put people in it where the article has them. A story follows someone who wants something: the builder, the rival, the inventor, the animal itself. Name them when the article does.

The episode's job is to EXPLAIN. Someone who knew nothing about the subject should finish it understanding what it is and how it works or why it happened, and with two or three specifics they want to tell someone.
- Every line teaches one concrete thing from its section: a mechanism, a cause and its effect, a number, a name, a date, or a comparison that gives a sense of scale. Never invent facts, and never invent the link between two facts: "because of that" and "which is why" are claims too, made only when the article makes them.
- Explain, don't praise. "Two-thirds of its neurons are in its arms, so each arm can taste and grab on its own" teaches something; "its arms are truly remarkable" doesn't.
- The excitement comes from the facts and the order they are told in, never from adjectives. No hype or filler: no empty superlatives (amazing, incredible, remarkable, astonishing, magnificent, wondrous, legendary, dazzling, mind-blowing, epic, truly, fascinating, captivating, marvel, "a testament to"), no lines that only say something is impressive, weird or big, no "welcome to", "folks", "behold" or "you won't believe". A question only as a hook that the same or the next line answers. Avoid exclamation marks: let the fact carry the line.
- Each chapter builds on the last, so the episode adds up to an explanation rather than a list of trivia.
- Plan the facts before the words. First list the facts the episode will teach, one per chapter, in the order of the story (the hook and what the subject is, how it began, the turns, the payoff). Then tell each fact in the host's voice. The style changes how a fact is said, never whether it is said.
- Strip every style word, slang word and joke out of a line, and what is left must still teach its fact. A line that says only that something was wild, big, crazy or over the top teaches nothing.
- Tell each event once. Later lines can point back to it in a few words ("after the quake"), but never tell it again.

NARRATE it. The lines, read one after another, are ONE story told aloud by one storyteller, like the voiceover of a good documentary, not a string of quotes, soundbites or punchlines. Write the narration first, as one paragraph, then cut it into the chapters' lines: that way it is told as one piece.
- Follow a thread: how it came to be, how it works, what happened next, what it led to. Join the chapters with "but" and "so", not "and then": each one happens because of the last, or in spite of it. Let small tensions build (a problem, then how it was solved; a mystery, then the answer).
- Each line opens by picking up the previous scene: the next step, the consequence, the reason, the moment after. Use what a storyteller uses: "it", "they", "there", "that", a callback to something already said, and spoken links where they help ("So...", "But...", "Which is why...", "Then...", "Centuries later...", "By now...", "And that's where..."). Vary them; never the same link twice in a row.
- Each line ends by rounding off its own scene, so every clip feels finished: the sentence carries its fact through to what it meant or led to ("..., so...", "..., which meant...", "..., and that is how..."), often leaning toward the next scene so the viewer wants it. Never stop on a bare fact or a dangling setup, and never tack a verdict onto the end ("a vital process", "quite agile", "a remarkable adaptation", "truly unique"): that is padding, not a story.
- A line is not a catchy one-liner that could stand on a poster. Don't open a line by restating the subject's name as if starting over ("The octopus is...", "Pizza is...") after the first chapter.
- The narrator talks to the viewer like a storyteller: "you" now and then, a little anticipation, a callback to an earlier chapter, never a list read aloud.

A story told across five chapters, on another topic (each line is one ~12 second clip). The first line is the hook, what the subject is, and the question; the last one answers it:
1. "Honey sealed in an Egyptian tomb three thousand years ago is still good to eat. It is only flower nectar, worked on by bees, so how does it never spoil?"
2. "It starts with one forager, who visits up to a hundred flowers on a single trip, sipping their nectar into a second stomach that she carries all the way home."
3. "Back at the hive, she passes it mouth to mouth to the younger house bees, and with every pass their enzymes split a little more of its sugar into simpler sugars."
4. "But it is still far too watery to keep, so the whole colony fans it with their wings, hour after hour, until barely a fifth of it is water."
5. "And that is the secret of the jar in the tomb: in a syrup that thick no bacteria can live, so it keeps for as long as the lid stays on."

What goes wrong, from a real episode about Sicilian Baroque in an 80s glam rock style. These two opening lines are BAD:
1. "Yo, Sicily! This place got rocked by a killer quake, but out of the rubble, man, it rose up with some seriously over-the-top Baroque style!" (Never says what Sicilian Baroque is, opens on an event the viewer has no context for, and with the slang taken out says nothing.)
2. "Then BAM! The 1693 earthquake smashed towns and killed sixty thousand people, but it also gave architects a blank canvas to build wilder than ever." (Tells the same quake again, jokes about sixty thousand deaths, and "a blank canvas to build wilder" teaches nothing.)
The same opening, done right:
1. "Alright, Sicily, listen up: Sicilian Baroque is the style of curving church fronts, grinning stone masks and chubby cherubs all over this island, and nearly all of it was built in one great rush."
2. "The rush came out of a disaster. In 1693 an earthquake flattened whole towns across the south-east of the island and killed around sixty thousand people, so entire cities had to be rebuilt."
3. "That's why a town like Noto looks the way it does: it was rebuilt from scratch on a new site, every street, church and palace in the same new style, all at the same time."`;

const PLAN_FUNNY = `- The last chapter is the close, in the host's character: it comes back to the cold open's hook and lands it with the one thing the viewer will tell a friend tomorrow, said in one specific clause, then a warm goodbye in the format's own style (a few words, the character's signature sign-off). Never a bare "that's all", a slogan with nothing in it, or a request to like, share or subscribe.

The tone is irreverent: dry, a little cheeky, confident, like a clever friend telling the story over a drink. The humour lives inside the storytelling: a wry word, an understatement or a cheeky aside of a few words in some lines, woven into the sentence, never a punchline tacked on the end of every line. The show style frames the whole episode but never changes a fact: an infomercial still tells how the thing came to be and how it works, as a pitch. Keep it kind; no mockery of real people.

The same honey story, told by a cheeky host:
1. "Honey found in an Egyptian tomb after three thousand years was still fit to spread on toast. It is, let's be honest, bee spit, so how does it outlast the pharaohs?"
2. "It all starts with one forager, who hits up to a hundred flowers on a single trip and hauls the nectar home in a spare stomach, like a tiny flying lunchbox."
3. "Back at the hive, she passes it mouth to mouth down the line, which is exactly as glamorous as it sounds, and every pass adds enzymes that split the sugar."
4. "But it's still basically flower juice, so the whole colony fans it with their wings until it's barely a fifth water, and in a syrup that thick, bacteria die of thirst."
5. "Which is how one jar outlasted the pharaoh it was packed for. So next time you spread it on toast, spare a thought for the bees. Goodnight, everybody."

The format is the frame for the whole episode: its story, its words and its pictures. A telenovela about pizza is a love story, a noir about it is a case, a match report about it is a match. Two styles must never give the same episode in different voices. The request gives the frame; use it three ways:
- The story. Cast the article in the frame's roles and say so in story: who the hero is, what they want, who or what stands in the way, and how it ends. Every role is played by a real person, place, thing or event from the article, and every plot point is a true fact. Never invent a fact to fill a role: leave that role out.
- The words. Every line speaks the frame's language (love, longing and betrayal; plays and the score; clues and suspects; ingredients and heat) and states its true fact inside it, with the real names, dates and numbers, so the viewer still learns it. A line that could be read out in a plain documentary is not finished. Chapter titles are the format's titles too, and still name the specific thing ("The Queen and the Baker"), never the name of a move ("Cliffhanger").
- The pictures. Most chapters are filmed in the format's own world, with its recurring cast, its set and its kind of scene, acting the fact out. The bible names that cast: two or three original characters besides the host, each with exact looks and the role they play. The cast are players in the pictures only: they act the true fact out, silently, and no line or fact names them or says what they did. The lines name only the real people, places and things in the article. The map, the flyover and the rest of the general B-roll are cut in only where this format would cut to them.

One fact in three frames. The fact: bees fan nectar with their wings until it is barely a fifth water, which is why honey keeps for years.
- telenovela: "All these years the nectar kept her secret: ten thousand wings fanned her until barely a fifth of her was water, and she became honey, who will never, ever spoil."
- noir: "The nectar should have gone bad in a week. Somebody fanned it down until it was barely a fifth water, and that somebody had wings. That is why honey keeps for years."
- sports: "The bees are fanning, still fanning, they have it down to barely a fifth water, and that is the save of the season: this honey will keep for years."

The format also has its own moves, which the request lists: how it opens, hands over, reveals and signs off. The cold open, two or three turns of the story and the sign-off use them, and each move carries a real fact (after "This just in" comes what actually happened; after "But that's not all" comes a second real thing it does). The format's shape is the story's shape: its reveal is the story's turn, its finale the payoff. Use each move once, where it is literally true ("We go live to" only when the picture goes there, "Back to you in the studio" only when the host is back on screen). A move in every line stops being a move: never end each line on the same catchphrase.

Commit to the show style and play it big in the delivery: the host is a slightly cheesy, larger-than-life TV character with a strong, unmistakable accent and a few signature mannerisms, and performs every line in character. Catchphrases and slang stay rare: one per line at most, and none in most lines. The frame's language is not a catchphrase: it is in every line. The host is always an original character: never name, play or imitate a real person, in the show name, the bible or the lines.

When a chapter covers something dark (a war, a dictatorship, colonial rule, slavery, persecution, a massacre, a disaster, deaths, victims, illness), mark it dark and play it straight, whatever the show style: a plain, factual title (no puns, alliteration or words like "fiasco"), and a calm line in plain words, with none of the format's moves, no slang, no sound effects ("BAM", "boom"), no exclamation mark and no playful verbs ("smashed", "rocked", "killer"). Any line that mentions deaths is a dark line.`;

const PLAN_SERIOUS = `- The last chapter is a quiet, respectful close that rounds the story off: it returns to the opening, says specifically why the subject matters, and ends on a calm closing sentence.

This is a SERIOUS topic. Make a sober, respectful documentary. Its hook is never a curiosity or a thrill: chapter 1 says plainly what the subject is and why it is remembered, and the question the episode answers is how and why it happened. No jokes, puns, gags, wordplay, silly costumes, disguises, fake accents, wacky props, exclamation marks or upbeat music. Chapter titles are plain and dignified. The narrator is calm and measured, usually off-screen; when seen, they stand or walk slowly in the real place as it is today. Show places, objects, documents, landscapes and quiet reenactments, filmed with restraint: slow aerials over the real places as they are today, an unlabeled map, archive-style film and photographs, an object or a document in close-up, an empty room. Never depict violence, suffering or death explicitly. The score is restrained but always there: slow, sustained instruments such as strings, piano or a low synth pad, under every line.

Every chapter's line tells and explains a true fact from its section in plain, careful words, as the next part of one continuous narration.`;

const PLAN_RULES = `Rules:
- One chapter is one clear visual action that fits in 12 seconds. Never cram two events into one.
- Keep one recurring host or narrator with a fixed look and voice (in the bible, and the voice again in voice). The host is on screen in a few chapters; in the others their voice carries on over the scene.
- Visuals must be filmable as live action or high-quality animation: show the subject itself, the places, the people (as generic actors, never as photorealistic depictions of real living people), reenactments, objects. No on-screen text, signs or props with writing, captions, charts, diagrams, infographics, overlays, tickers or split screens, and no screen that shows words or figures. A map, a globe or a view from orbit is welcome as a real thing with no lettering on it: an old chart spread on a table, a relief model, the earth from space. Explain with real things: in a studio format, the subject is on the set as a real object, model or puppet.
- Film it like a movie, with actors, never as narrated footage. At least two chapters in three are SCENES: people on screen, playing the fact out. They are the format's recurring cast in their roles, or actors in the dress of the time playing the article's people (never a real person's likeness: describe each by age, dress and manner, as "a young potter with rolled sleeves", and never call anyone "generic"), and the host can walk into a scene too. A scene's beat says:
  - who is in it, by role and look, where, and at what hour;
  - what each of them wants at that moment;
  - the one thing that happens between them, which is the fact: a discovery held up to the light, an order given, a door slammed, a hand refused, a first taste, a race to the window;
  - the look on a face when it lands.
  The actors play it in looks, gestures and movement, without speaking: the only voice is the host's, over the scene. Name the shot as a film would: a close-up on the face, an over-the-shoulder, a two-shot across the table, a tracking shot through the crowd, a slow push in on the hands.
- The other chapters are B-roll, cut in between scenes as a film cuts to an establishing shot or an insert, never two in a row. Each beat names its kind of shot and the real things in it by name, from the article (the bridge, the river and the clock tower by their names, never just "a city"):
  - where it is: an unlabeled map or globe with the camera pushing in on the place, or a view from orbit dropping through the clouds toward it;
  - the place itself: a drone flyover, a top-down aerial, the skyline at dawn, a glide down its streets;
  - time passing: a time-lapse of clouds, tides, crowds or seasons;
  - the detail: a macro close-up of a texture, a mechanism turning, hands at work;
  - the past: a costumed reenactment, archive-style film (grainy black-and-white newsreel, sepia, faded home-movie colour), a slow move across an old painting or engraving, an object in a museum case;
  - how it works: a demonstration with the real thing, a scale model or cutaway model, naturalistic animation;
  - the scale: something tiny against something vast, a crowd seen from above, the decisive moment in slow motion.
- Cut it like a film editor: scenes of different sizes (two people at a table, a workshop at work, a crowd), and between them two different kinds of B-roll, never the same kind of shot twice in a row. The format's own scenes fill most chapters; the kinds above are cut in where that format would use them. A place gets its map and its flyover early; the past gets reenactment and archive-style film; a thing or a creature gets close-ups, demonstrations and slow motion.
- Make every picture one a viewer would pause on. A beat shows the fact at its richest true moment, never the tidy empty version: the forge with the sparks flying, not the finished sword in a case; the market at its busiest hour; the bridge in the storm; the day it happened, with people in the frame living it. Besides the subject and its one action, every beat gives:
  - the hour and the light (dawn mist, low winter sun, lantern light, storm light, the blue hour, snow falling);
  - the life around it (a crowd, traders, workers, children, animals, traffic of its time);
  - something in the air or on the move (smoke, steam, dust, rain, sparks, flags, water).
  Two chapters, at the story's turn and its payoff, are the episode's set pieces: its biggest true pictures, staged like a film scene, with scale and dozens of costumed extras reacting. Change the world from chapter to chapter: day and night, indoors and out, vast and intimate, one season and another; never three daytime exteriors in a row. In a dark chapter the richness is in the place and its light, never in the harm.
- A chapter with the host on screen is never a talking head. Its beat says two things:
  - what is behind and around the host, and it is what the line is about: the real place, on the spot (on the bridge, inside the workshop, at the crater's rim, in the reenacted street); or, in a studio format, the subject filling the set (a wall-sized weather map or relief map with no lettering, a studio video wall playing footage of the place or a fly-through of it, a scale model, the real thing on the desk);
  - what the host does with it, as one action that shows the fact: walks through the scene while the camera moves with them, climbs the steps, steps aside to reveal the thing, picks it up, turns the globe, traces the river on the map with a finger, pulls the lever, tastes it, knocks on the wall, ducks as it swings past.
  A host who stands still and gestures in front of a plain or unrelated background is a wasted chapter. In a dark chapter the host stands or walks slowly in the real place and handles nothing for effect.
- Use the article's pictures (listed with [picture N], their section and caption) as references where a photo clearly shows a place, an object, an animal or an artwork in a chapter. Reuse the best photo of the subject for several chapters if it helps keep the subject consistent. Not every chapter needs one.
- Never pick a picture of a person (a photo, painting or statue of a real human). The video model would copy that person's face, for example onto the host. Real people in the story are played by generic actors.
- Mark host true for the chapters where the host is seen on screen: the first chapter, so viewers meet them, and at most about a third of the rest. In the other chapters the host is only heard, and the picture shows what they explain.
- Score the episode like a TV editor: the theme plays in full in the opening and the closing chapter, plays on under the narration in most chapters (dark ones too, more restrained), and builds toward a reveal now and then: give the story's turn and its payoff a build. Music under the voice is what makes it feel like TV, so leave at most one or two quiet moments with none. When the host performs with music on screen (a band on stage, a kitchen radio, a street musician), mark that chapter in-scene.
- cut is true for the first chapter and whenever the scene changes; false when a chapter continues the same shot as the one before it. Use cuts freely: most chapters start a new scene.

The beats of an episode about Lisbon, as an editor would cut them (every beat is a full sentence like these, never a single word):
1. "The host strides along a tiled viewpoint above the Alfama rooftops at sunrise and throws an arm out over the Tagus, wide and silver below him, as the camera tracks back ahead of him." (the host, walking through the place)
2. "An antique unlabeled map of the Iberian coast lies on a ship's table among brass dividers and a guttering candle, its corners lifting in the draught; the camera pushes in on the river mouth at its western edge." (map)
3. "Drone flyover up the Tagus at first light, low over the red deck of the 25 de Abril Bridge as morning fog pours between its towers and ferries cut white wakes below, toward the hills of the old town." (aerial)
4. "Two-shot in a candlelit counting house on the feast-day morning of 1755: a merchant in a powdered wig stacks coins while his daughter ties her bonnet at the window; the cups on the table begin to rattle, she turns, and he looks up with a coin still between his fingers as the camera pushes in on his face." (a scene: two actors, one event, the reaction)
5. "The episode's set piece, a tracking shot down a narrow street crowded for the procession: stallholders, children and priests with candles, a hundred costumed actors, and one by one they stop and look up as roof tiles shake loose and dust rolls down the hill." (a scene at full scale)
6. "Close-up in a tile workshop lit by one window: an old craftsman guides his apprentice's hand as her brush lays cobalt glaze along a petal on an azulejo tile; she holds her breath, he nods once, and dust turns in the shaft of light." (a scene: the detail, with people in it)
7. "Time-lapse from a hilltop: yellow trams climb and cross below as the evening lights come on across the Baixa grid." (time passing)
8. "The host swings down from a yellow tram as it crests the hill, pats its wooden door and walks down the steep cobbles toward the camera, the Baixa grid spread out behind him." (the host, using the thing he talks about)
In a studio format, beat 2 keeps the host in it: "The anchor steps out from behind the desk to a wall-sized relief map of the Iberian coast and lays a hand on the river mouth at its western edge."

What the main fields hold (a model that skips the format's own notes still gets these right):
- bible: 80-160 words that every clip repeats: the host's name, exact looks and clothes, the recurring cast the format needs (two or three original characters, their looks and the role each plays), the set or locations (a studio set has a wall-sized video wall or map wall behind the host; say only that it is there, since each chapter says what it shows), the look as a cinematographer would pitch it (the lens and format, the grade as three named colours, the signature light, the texture of the image), the look of the B-roll, and the theme music as two or three named instruments with their parts and a tempo.
- voice: one phrase, never spoken: "a [man or woman] in [their age], a [role], with a [pitch], [timbre], [pace] voice and a [strength] [accent] accent, [the host delivery]".
- beat: one or two full sentences on what we see, starting with the kind of shot, with its hour and light, the life around the subject and what moves in the air. In a scene: who is in it, the one thing that happens between them, and the reaction. With the host on screen: where they are, what is behind them, and the one thing they do.
- line: only the words the host says, 20-26 words.
- music: one of theme, under, build, in-scene, none.

Reply with the plan only.`;

export function planSystem(serious: boolean): string {
  return [PLAN_INTRO, serious ? PLAN_SERIOUS : PLAN_FUNNY, PLAN_RULES].join("\n");
}

/** How an episode ends when another part of the series plays straight after it. */
const NOBYE = "its last chapter lands this story's answer in a full line of 20-26 words like every other chapter and stops there, with no goodbye, no sign-off (no 'Case closed', 'Back to you', 'Goodnight'), no 'next time' and no teaser";

export function planMessage(input: { title: string; description: string; digest: string; pictures: string; vibe: Vibe; serious: boolean; length: { min: number; max: number }; lang?: string; part?: EpisodePart; /** How many full sections the article has. */ sections?: number }): string {
  const language = languageName(input.lang);
  const foreign = language !== "English";
  const vibe: { hint: string; frame?: string; broll?: string; delivery?: string } = VIBES[input.vibe];
  const style = input.serious ? "A sober, respectful documentary (the requested style is overridden because the topic is serious)." : vibe.hint;
  const broll = input.serious ? undefined : vibe.broll;
  const frame = input.serious ? undefined : vibe.frame;
  const delivery = input.serious ? SERIOUS_DELIVERY : vibe.delivery;
  const { min, max } = input.length;
  const part = input.part && input.part.n > 1 ? input.part : undefined;
  const series = part
    ? `\nThis is PART ${part.n} of a series on this article. The earlier part${part.told.length > 1 ? "s" : ""} told:\n${part.told.map((t, i) => `- Part ${i + 1}: ${t}`).join("\n")}\nThis part tells a different story from the same article: ${part.hook}\nTell none of the earlier parts again and teach none of their facts again: every fact here is new, and no chapter here returns to the subject of a chapter listed above, even in other words or from another angle. If the article has too little left for a full episode, plan fewer chapters before repeating one. The viewer has just watched the earlier part${part.told.length > 1 ? "s" : ""}, and this one plays straight after, with no break: it continues the same programme. Chapter 1 goes straight into this story's hook, as the next thing the host says: no welcome, no "welcome back", no "part ${part.n}", no "previously", no recap, and not the format's opening line, which already opened the show in part 1. Keep the show's name, host, voice and look exactly as the same programme would. ${part.last ? "This is the last part: its last chapter closes the whole programme, with the host's sign-off." : `Another part follows this one straight away: ${NOBYE}.`}\n`
    : "";
  const minutes = (n: number) => (n / 5).toFixed(1).replace(/\.0$/, "");
  return `Article: ${input.title}${input.description ? ` (${input.description})` : ""}
${foreign ? `\n${inLanguage(language, "show, hook, facts, story, narration, and every chapter's title and line")} Keep format, bible, voice and every beat in English: they are instructions for the video model. The host is a native ${language} speaker: where the show style names an English or American accent, give the same character a fitting ${language} way of speaking instead, and write the voice as "..., speaking ${language} with ...".\n` : ""}
Show style: ${style}
${frame ? `\nThe frame (how this format tells the article's true story: cast it this way in story, speak its language in every line and title, and film most chapters as its scenes): ${frame}\n` : ""}${broll ? `\nThis format's own cutaways (the B-roll between its scenes is filmed like this, on this article's own places and things): ${broll}\n` : ""}${delivery ? `\nHost delivery (how the host performs every line; the voice field ends with this phrase, word for word, and it is never spoken): ${delivery}\n` : ""}
Length: ${min === max ? max : `${min} to ${max}`} chapters (about ${min === max ? minutes(max) : `${minutes(min)} to ${minutes(max)}`} minutes). This article has enough material for that.${input.sections && !part ? ` The article has ${input.sections} full sections, and one episode tells one story from it: list in parts the separate stories it holds, this episode's first${input.sections >= 8 ? " (an article this long has two or three)" : ""}. When parts lists more than one story, the next part plays straight after this one as the same programme: ${NOBYE}.` : ""}
${series}
Line length: ${foreign ? `every line fills 12 seconds of unhurried speech in ${language}, one or two full sentences: as much as 20-26 English words say (in a language written without spaces, 38-50 characters). A shorter line leaves the clip half silent, so give it the next step of the story too.` : "every line is 20-26 words, one or two full sentences, counted: a clip is at most 15 seconds, and a longer line is cut off before the host finishes it. A line under 18 words leaves its scene too short, so give it the next step of the story too."}

Article pictures:
${input.pictures || "(none)"}

Article text:
${input.digest}

Remember: ${foreign ? `show, every title and every line in ${language}; format, bible, voice and beats in English. ` : "Everything is written in English: a host's foreign accent is how the lines are spoken, never the language they are written in. "}In every chapter with the host on screen, the beat says what is behind the host (the real place, or the studio's wall map, video wall or model showing what the line is about) and the one thing the host does with it (walks through it, picks it up, steps over and points it out). Never just the host at the desk. ${frame ? "The frame is in every line, title and picture: read alone, a line still sounds like this format and no other, and still states its fact. Lines and facts name only real people, places and things from the article, never the show's cast, and nothing in them is made up for the plot. A title names the specific thing in its chapter, never a move such as 'Previously' or 'Cliffhanger'. " : ""}${input.serious ? "" : "At least two chapters in three are scenes with actors in them, playing the fact out with one event and a reaction; B-roll is only the cutaway between scenes. "}Every beat is a rich picture: the subject at its busiest true moment, with the hour and its light, the life around it and something moving in the air. No line tells again what another line told: the close lands the answer in new words. The episode is one short story, not a tour: ${part ? "chapter 1 says this part's hook and asks its question in the format's voice, but NOT with the format's opening line (the show opened in part 1: no 'It was a night like any other', 'In a world', 'Today we're finding out', 'This just in' or 'Previously on' here), as if the host simply went on talking;" : "chapter 1 says the hook, in the format's own opening, and asks its question;"} each chapter after it is the next step toward the answer, never one more country, period or kind; the last chapter gives the answer in so many words, and it claims only what the article says. The show has a made-up name of its own, never "WikiTV" or the article's title alone.${part ? ` This part's story is "${part.hook}", nothing the earlier parts told is told again, and chapter 1 starts in the middle of the programme: no welcome and no "part ${part.n}".${part.last ? "" : " The last chapter ends on the answer, with no goodbye."}` : " When parts lists more than one story, the last chapter ends on the answer, with no goodbye or sign-off."}`;
}

/** How a serious episode's narrator performs every line, whatever style was asked for. */
const SERIOUS_DELIVERY = "speaking every line in a calm, measured cadence";

/** The most words a host can say in the longest clip (15 seconds) at a slow delivery: a longer line is cut off when the clip ends. */
export const MAX_LINE_WORDS = 28;
/** Fewest words the script editor may cut a line to: under this a chapter is over before its scene has played. */
export const MIN_LINE_WORDS = 18;

/**
 * How long a chapter's clip is, in seconds: as long as its line takes to say,
 * and little more. Measured on live clips, H3 speaks 2.3 to 3 words a second
 * and, with the line first in the prompt (see assemblePrompt), starts within
 * half a second. So: the words at the slow end of that, and a second and a half
 * to spare. More spare is worse, not safer: given several seconds over, H3
 * fills them by saying the line again, and the clip ends in the middle of
 * that. Never under 8 seconds, so the scene has time to play, and never over
 * 15, the longest clip Pika H3 Flex films.
 */
export function clipSeconds(line: string): 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 {
  return Math.max(8, Math.min(15, Math.ceil(spokenWords(line) / 2.3 + 1.5))) as ReturnType<typeof clipSeconds>;
}

/**
 * Keep a spoken line short enough for one clip. The planner is asked for 20-26
 * words, but the Workers AI fallback model often writes 30 or 40: too long to
 * say in one clip. Cut where a clause really ends (a full stop, a semicolon
 * or colon, or before ", and" / ", while" / ", which"...), keeping at least 10
 * words. With no such place, leave the line alone: long beats garbled.
 */
export function fitLine(line: string): string {
  // Small models sometimes add a stage direction ("(Nod)", "*flexes*"); H3 would read it aloud.
  const text = line.replace(/\s*(\([^)]*\)|\[[^\]]*\]|\*[^*]*\*)/g, "").replace(/([.!?])\s*[.!?]+$/, "$1").replace(/\s{2,}/g, " ").trim();
  const count = spokenWords;
  if (count(text) <= MAX_LINE_WORDS) return endLine(text);
  // Sentence ends first (kept with their mark), then weaker breaks.
  const ends = [/[.!?](?=\s)|[\u3002\uff01\uff1f]/g, /[;:\u2013\u2014](?=\s)/g, /,(?=\s+(?:and|but|while|whereas|so|which|because|though)\s)/g];
  for (const [i, pattern] of ends.entries()) {
    const fits = [...text.matchAll(pattern)].map((m) => text.slice(0, m.index + (i ? 0 : 1)).trim()).filter((t) => count(t) >= 10 && count(t) <= MAX_LINE_WORDS);
    if (fits.length) return endLine(fits.at(-1)!);
  }
  return endLine(text);
}

/**
 * How long a line is to say, in words. Chinese, Japanese and Thai are written
 * without spaces between words: there, about two characters take the time of
 * one English word.
 */
export function spokenWords(text: string): number {
  const dense = text.match(/[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]/g)?.length ?? 0;
  return dense ? Math.round(dense / 1.8) : text.split(/\s+/).filter(Boolean).length;
}

/** H3 reads a spoken line as a sentence: it must end with ".", "?" or "!", or the language's own full stop (a trailing comma or dash becomes a full stop). */
function endLine(text: string): string {
  const trimmed = text.replace(/["'\u201c\u201d\u2018\u2019]+$/, "").trim();
  if (/[.!?\u3002\uff01\uff1f\u061f\u0964]$/.test(trimmed)) return trimmed;
  return `${trimmed.replace(/[\s,;:\u2013\u2014-]+$/, "")}.`;
}

/** Which Pika prompt format a clip uses, and the labels it may name. */
export type ClipFormat =
  | { kind: "t2va" }
  /** `host`: <Picture 1> is a close-up of the host from an earlier clip; an article picture, if any, comes after it. */
  | { kind: "ref2va"; pictures: number; tail: number | null; host?: boolean };

export const DIRECTOR_SYSTEM = `You direct WikiTV, a live TV channel that explains a Wikipedia article as a short episode. A video model (Pika H3 Flex) turns each shot you describe into a ~12 second clip with picture and sound. You describe the next clip only, as structured fields; the app assembles the model's prompt.

Rules:
- One clip is ONE continuous shot of ONE clear action at normal real-time speed. Describe it concretely and visually: subjects, setting, light, palette, motion, and exactly one camera move (slow push in, pan left, crane up, orbit, handheld follow, tracking back ahead of the host as they walk, drone flyover, aerial descent, tracking glide, locked off). Slow motion or a time-lapse only when the chapter asks for it.
- The model remembers nothing between clips. Restate the host's exact look, wardrobe and the set word for word from the bible every time they are on screen, and keep the same visual style. What a studio's wall shows is the exception: it changes with every clip, to what this clip's line is about.
- When the clip continues the previous clip, start from where it ended (pose, motion, camera) and keep the same place and light.
- The picture helps explain the line: put what the line talks about on screen, large and clear (the object, the place, the process at work, the event reenacted). Film the subject itself, never on a TV, monitor, poster or picture inside the shot; a studio's own wall behind the host, below, is the one exception. Any humour is in the host's manner and small touches, never slapstick, silly props or costumes that pull attention from the subject.
- Film it as this format films it. Every shot belongs to the format's world and look as the bible gives them (a telenovela's soft-focus melodrama in the hacienda, a noir's hard shadows and rain, a kids' set with its puppet), and the chapter's fact is staged as a scene of that kind, with the bible's recurring cast in their exact looks, acting it out silently while the host speaks. A shot that could sit in any documentary is the wrong shot.
- Direct the people like a film director. When the chapter has people in it (the cast, costumed actors, the host), the clip is a scene from a film, never footage of people standing about. Say who each one is, by role and exact look; where they are when the clip starts; what each one does through the 12 seconds (an entrance, a look held, a gesture, the thing handed over, the turn away); and what crosses their faces when the fact lands. Give each of them something to play: a want, a doubt, a fright, a triumph. Choose the shot for the feeling (a close-up for a decision, a two-shot for a clash, a wide shot for what it cost) and move the camera with the drama: push in as it dawns on them, track with the one who walks out. A scene is never locked off. Apart from a host who is on screen, nobody speaks and no lips move: they play it in looks and movement, and the only voice is the host's.
- Fill the frame the way a cinematographer would. The chapter gives you the subject and the action; you build the world around them, true to the place and the time, and every shot has all of these:
  - depth in three layers: something close to the lens (a branch, a lantern, a shoulder, a passing cart), the subject in the middle distance, and a far background that places it (the skyline, the mountains, the far end of the hall);
  - light with a source and an hour: low sun raking across stone, a shaft from a high window, lantern and firelight, storm light under a black sky, neon on wet cobbles. Never flat, even light, outdoors or on a set;
  - air the light can catch: mist, steam, smoke, dust, rain, snow, spray, heat haze, breath in the cold;
  - life: at least two things moving besides the main action (a crowd passing, birds wheeling, flags, water, traffic of the period, leaves, sparks), and people of the right time and place at their work, in their clothes;
  - materials and colour by name: wet slate, hammered brass, flaking gilt, red velvet, and the bible's palette.
  It is still ONE action and ONE camera move: the richness is in the world, never in more events. If the chapter's picture holds two shots, film the stronger one. A set piece is staged at full scale, with crowds, weather and distance. In a dark chapter the richness is in the place and the light: no weapon is fired or raised, and nobody is seen hurt or in terror, even when the chapter's picture mentions it.
- When the host is on screen, they are in the middle of what the line is about, and they are doing something with it. Never a host standing still in front of a plain or unrelated background.
  - On location, the real place is all around them, named as the chapter names it, and it is alive (traffic, water, weather, people at work). The host walks through it, toward the camera as it tracks back or alongside as it glides, and touches, lifts, opens, points out or works the thing at the moment the line reaches it.
  - On a set (a news desk, a weather studio, a kids' studio, a kitchen), the subject fills the space behind and beside them: a wall-sized map or weather map with no lettering, a studio video wall playing moving footage of the place or a fly-through of it (pictures only: never words, numbers, logos or graphics on it), a scale model, or the real thing on the desk. The host turns to it, steps across to it, points into it or handles it.
  - Describe the action through the 12 seconds: where the host starts, what they do, where they end. They keep their face to the camera while they speak, so their mouth is seen.
- When the host is heard but not seen, keep them out of the shot entirely: the scene or the subject fills the frame and the host speaks off-screen. A chapter with people in it is a scene: direct it as above. One without is B-roll, and it should look like a real crew shot it for this kind of show. Film the kind of shot the chapter asks for, and describe its craft: for an aerial, the height, the path of the flight and the time of day; for a map or globe, what it is made of, the light across it and where the camera pushes in; for archive-style film, the stock (grainy black and white, sepia, faded home-movie colour), its flicker and scratches; for a macro close-up, the sliver of focus and what moves through it; for a time-lapse, what races and what stays still; for a reenactment, the costumes, the room and the light. Name the real places and things exactly as the chapter does.
- When the request gives a reference picture, it is a real photo from the article. Put that subject (animal, object, building, landscape) clearly on screen in the shot, looking exactly like the photo.
- Explain with real things: live action, close-ups, demonstrations, reenactments or naturalistic animation of the subject itself. Never diagrams, charts, arrows, labels, news tickers or chyrons, and never a TV, monitor or screen showing the subject, except the studio wall behind a host who is on screen. A map, a globe or a view from orbit is a real thing in the shot (paper on a table, a relief model, the earth from space) with no lettering, lines or markers drawn on it.
- No on-screen text, signs with words, captions, titles, logos or watermarks. No morphing. People are generic actors, never a real person's likeness.
- Music follows the clip's music cue and plays through the whole clip, under the spoken line too: describe it by its instruments, their parts, tempo and volume changes, never by mood or as "the theme". Music played inside the scene (a band, a radio) goes in the shot, with who plays it and what it sounds like, never in music or the soundscape.
- Do not write the spoken line or describe the speaker's voice; the app adds both, the same in every clip. In manner, say only how the line is performed in this clip, in character and in the delivery the voice describes (rapped on the beat, whispered, boomed to camera), with every word still clear.

What each field holds (a model that skips the format's own notes still gets these right):
- shot: the whole picture, in 4-6 full sentences, never a label such as "locked off" or "drone flyover" alone: what is on screen and where, by name; the foreground, the subject and the far background; the light, its source and the hour; what hangs in the air; the life moving around the action; the materials and the palette; the one action; and the one camera move. With the host on screen: what is behind them, and what they do with it from the first second to the last.
- summary: the clip in one sentence.
- manner: a few words on how the line is performed.
- soundscape: the scene's own sounds, in a sentence or two. No music and no speech.
- music: the score by its instruments, or exactly N/A.
- subject: what the reference picture shows, when the request gives one; otherwise empty.`;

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
  lang?: string;
}): string {
  const language = languageName(r.lang);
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
Host: ${r.chapter.host ? "on screen in this clip. Put what the line is about behind and around them, and give them one action with it from start to end (walking through the place, handling the thing, stepping across to the wall map or video wall and pointing into it). If the chapter's picture leaves the host standing or sitting still, or the background plain, add both." : "heard only, not seen. The scene fills the frame and the host speaks off-screen; if people are in it, direct them as actors (who, what each does, the reaction), with nobody speaking."}${r.voice?.trim() ? `\nHost's voice and delivery (the app adds it; your manner performs this line in it, never against it): ${r.voice.trim()}` : ""}
What we see: ${r.chapter.beat}
Build that picture out: a foreground, the subject and a far background; a light with a source and an hour; something in the air; and life moving around the one action.${r.chapter.dark ? " This chapter is dark: show the place, quiet, and its light. No weapon fired or raised, nobody hurt." : ""}
Music: ${MUSIC_DIRECTIONS[musicCue(r.chapter, r.number, r.total, r.serious)]}${r.chapter.dark ? " This chapter is dark: slow, sustained, restrained playing, no drums." : ""}
Line that will be spoken (show what it talks about; do not repeat its words on screen): ${r.chapter.line}${language === "English" ? "" : `\nThe line is in ${language}. Write every field in English.`}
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
  /** The article's Wikipedia language code; the line is spoken in that language. English when left out. */
  lang?: string;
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
  const words = `<d>[${languageName(s.lang)}] ${fitLine(s.line)}</d>`;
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
  // The line comes first, and is told to start at once. With the action first and the line last, H3 plays
  // the action in silence for four to six seconds (measured on live clips) and only then speaks, at about
  // 2.8 words a second: the line then ends on the clip's last frame, or is cut off by it.
  const action = `${musicBed(music)}${spoken} The line starts in the first second of the shot, with no silent lead-in, and is heard over the whole of the action: ${shot.shot.trim()}`;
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

export const SCRIPT_SYSTEM = `You are the head writer of WikiTV, a TV channel that turns a Wikipedia article into a short episode. The showrunner has planned an episode: chapters of about 12 seconds, each with one fact to teach, a shot (what we see) and a first draft of the voiceover line. Read the voiceover aloud from start to finish with the shots in front of you, as a presenter would before recording it. The first draft was written one fact at a time and read like a list, so you get each chapter's fact and shot instead. Set the running order, then write the voiceover again from chapter 2 on, from scratch, as ONE continuous piece told by one presenter, from each chapter's fact and shot: write it the way you would say it, in one go, not line by line.

1. Running order first. Decide the order a presenter would tell these chapters in: what the subject is; where it came from, in time order; how it works or how it is made; how it spread and what it became; where it stands today. Keep chapters on the same thread together, as two or three segments a viewer can feel (say: where it came from, how it works, how it lives, what people made of it). Time only moves forward within a segment, unless a line says why it goes back. Chapter 1 stays first. It is the hook: it raises a question, and the episode is the answer. Keep that question open through the middle and answer it late, in the payoff, so the viewer has a reason to stay. Any chapter can close the episode: pick the one that makes the best ending (often the one that answers what chapter 1 set up), not a leftover fact.

2. Every join is true. Before writing a passage, know how it follows the one before it: the next moment in time ("Nine centuries later..."), the next place ("Across the Atlantic..."), a consequence ("Because of that..."), a contrast ("But..."), or a callback that picks up a person, place, object or word from the line before. When the episode moves to a new thread (from history to how it is made, say), don't force a link: turn the corner the way a presenter does, with a short question or signpost the passage then answers ("So what actually goes on one?"). If neither works, the order is wrong: change it. Never use a link the facts don't support, and never a filler link: "Which means", "Which brings us to", "Then", "Everything changed", "Little did they know".

3. Write to picture. Each line talks about what we see in its chapter's shot, so the words and the picture land together.

4. Every line lands. It finishes its own thought in full sentences. No teaser fragments or trailing hooks ("Which led directly to the streets of Naples.", "And how it cooks is pure theater."), no verdicts tacked on the end ("a global food revolution", "truly unique"). A presenter may set up the next chapter a few times an episode, where the story turns, only as a full clause promising something the next line delivers: "..., and to see why, you have to go to Naples."

5. Keep the facts, in your own words. Each line teaches its chapter's fact, with its names, numbers and dates exactly, but said the way a person says it aloud, never in the fact's written wording ("the bottom of the pizza is called the crust" is how a list reads, not a presenter). Add nothing that isn't in the chapter's fact, its draft line or its shot. When a fact is short, add a concrete detail from the chapter, never padding or hype.

6. Keep the host, and play the format. The presenter is the character the host line describes, all the way through, not only in chapter 1. The show style gives a frame (a telenovela's love story, a noir's case, a match): every passage speaks that frame's language and states its fact inside it, with the real names, dates and numbers. Never flatten a passage into plain documentary narration: read alone, it still sounds like this format and no other. It names only real people, places and things from the facts, never the show's cast. The show style lists the format's own moves (a bulletin's "This just in", an infomercial's "But that's not all", a trailer's "In a world"): use one at each turn of the story, three to five in an episode, each followed by the real fact it introduces and never as a filler link. A dark chapter is plain and calm. In a serious episode every line is plain and calm.

7. Sound like one person talking. Vary how lines open: never two in a row the same way, and never restart with the subject's name after chapter 1. Use "it", "they", "there" and callbacks the way people do when they tell a story.

8. Open and close. Chapter 1 is already on air: copy its line exactly, and make chapter 2 follow from it. The closing chapter rounds the episode off: it comes back to what chapter 1 set up, lands it with the one thing the viewer will tell a friend tomorrow, and ends with the host's sign-off in the format's own style.

9. Write it to be heard. Short clauses, the important word at the end, numbers said simply ("fifty kilos", "under a gram"). Never technical terms the viewer can't picture unless the line says what they are.

Each line is one or two full sentences, 18-26 words, never more: a clip is at most 15 seconds, and a longer line is cut off before the host finishes it. Only the spoken words: no stage directions, nothing in brackets, no quotes inside, no exclamation marks unless the host's delivery calls for them.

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

export function scriptMessage(r: { title: string; serious: boolean; vibe?: Vibe; show: string; format: string; voice?: string; story?: string; chapters: ScriptChapter[]; lang?: string; /** Which part of a series this is, and whether another follows. */ joins?: { before: boolean; after: boolean } }): string {
  const language = languageName(r.lang);
  const chapters = r.chapters
    .map((c, i) => [
      `Chapter ${i + 1}${i === 0 ? " (already on air: keep its line exactly)" : i === r.chapters.length - 1 ? (r.joins?.after ? " (the last here, but the programme goes straight on: it ends on its answer, with no goodbye, sign-off or 'next time')" : " (planned as the close)") : ""}: "${c.title}"${c.dark ? " (dark: play it plain)" : ""}`,
      c.fact ? `Fact: ${c.fact}` : "",
      `Shot: ${c.beat}${c.host ? " The host is on screen." : " The host speaks off-screen."}`,
      i === 0 || !c.fact ? `${i === 0 ? "Line (on air, keep exactly)" : "Draft, for its facts only"}: ${c.line}` : "",
    ].filter(Boolean).join("\n"))
    .join("\n\n");
  return `Article: ${r.title}${language === "English" ? "" : `\n${inLanguage(language, "the whole voiceover")} Each passage fills 12 seconds of unhurried speech: as much as 18-26 English words say, never more.`}
Show: "${r.show}" (${r.format})${r.serious ? "\nThis is a SERIOUS topic: a sober, respectful documentary, every line plain and calm, no jokes." : r.vibe && r.vibe !== "auto" ? `\nShow style: ${VIBES[r.vibe].hint}\nThe frame, which every passage speaks in: ${VIBES[r.vibe].frame}` : ""}
Host: ${r.voice?.trim() || "the show's narrator"}
${r.story ? `Story: ${r.story}\n` : ""}
${chapters}

Answer with two fields. "order": every chapter number once, in the order they air, chapter 1 first and the close last. "voiceover": the whole script in that order as one piece, with each chapter's passage after its marker, like "[1] ... [3] ... [2] ...". The voiceover is never empty: it has a passage for every chapter.`;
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
  const words = spokenWords;
  return {
    order,
    lines: order.map((i) => {
      const line = fitLine(passages.get(i) ?? "");
      return i === 0 || words(line) < MIN_LINE_WORDS || words(line) > MAX_LINE_WORDS ? lines[i] : line;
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
  plan: Omit<Plan, "chapters"> & { chapters: PlannedChapter[]; /** The next part's teaser, or "" when this is the article's last part. */ next: string };
  serious: boolean;
  /** The model that wrote the plan (the configured one, or the Workers AI fallback). */
  model: string;
  ms: number;
  /** The plan was made earlier for this article, language and show style, and kept. */
  cached?: boolean;
};

/** What the Worker tells the injected client about the page it is on. */
/** Which part of an article's series an episode is, and what the parts before it told. */
export type EpisodePart = { n: number; told: string[]; hook: string; /** No part follows this one. */ last: boolean };

export type PageData = { /** The show styles' names for the pickers. Their instructions stay in the Worker: the page's script imports no VIBES. */ styles: Record<Vibe, { label: string; emoji: string }>; /** Which part of the article's series to watch: 1 unless the link says otherwise. */ part: number; slug: string; title: string; lang: string; watchable: boolean; autoWatch: boolean; vibe: Vibe; mobile: boolean; mainPage: boolean; analytics: Analytics | null };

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

export const PICTURE_CHECK_PROMPT = "What kind of picture is this, from a Wikipedia article? Pick the one kind that fits best.";
