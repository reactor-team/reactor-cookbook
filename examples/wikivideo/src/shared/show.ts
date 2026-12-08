import { z } from "zod";

// Prompts and answer formats for the two language-model steps: the planner
// turns an article into a short TV episode, and the director describes each
// chapter as one ~10 s Pika H3 Flex clip. docs/EPISODES.md explains both.
// Pika's prompt formats follow github.com/Pika-Labs/Pika-H3-Flex
// docs/prompt-guidance.md; the continuity rules for the director are adapted
// from DreamVerse Harness (MIT, see NOTICE).

export const VIBES = {
  auto: { label: "Surprise me", emoji: "🎲", hint: "Pick whatever format suits the article best and give it a comic twist." },
  documentary: { label: "Nature doc", emoji: "🦎", hint: "A hushed, reverent nature documentary, a velvet-voiced British narrator marvelling at everything, even mundane topics." },
  news: { label: "Breaking news", emoji: "📺", hint: "A 24-hour news channel treating the topic as breaking news: an over-serious anchor at a glossy desk, live reporters on the scene, dramatic stings." },
  infomercial: { label: "3am infomercial", emoji: "📞", hint: "A late-night infomercial: a wildly enthusiastic host selling the topic as if it were a product, studio audience gasps, 'but wait, there's more!'." },
  kids: { label: "Kids' TV", emoji: "🧸", hint: "A cheerful children's educational show: a bright puppet-filled set, a friendly host, a puppet sidekick who asks silly questions." },
  trailer: { label: "Movie trailer", emoji: "🎬", hint: "An epic blockbuster movie trailer: a gravel-voiced trailer narrator ('In a world...'), sweeping shots, booming score, slow pushes." },
  history: { label: "History reenactment", emoji: "🏛️", hint: "A low-budget history-channel docudrama: earnest costumed reenactments, a serious presenter in a tweed jacket walking towards camera." },
} as const;
export type Vibe = keyof typeof VIBES;
export const isVibe = (v: unknown): v is Vibe => typeof v === "string" && v in VIBES;

export const ChapterSchema = z.object({
  section: z.number().int().min(0).describe("The [section N] number of the article this chapter explains; 0 for the introduction."),
  title: z.string().describe("Short on-screen chapter title, 2-5 words, can be a pun."),
  beat: z.string().describe("What we SEE in this ~10 second clip: one clear visual action, who or what is on screen, where. 1-2 sentences, present tense."),
  line: z.string().describe("The one thing the host or narrator SAYS in this clip: a real fact from that section, said in the show's voice, funny where possible. 12-24 words, plain English, no quotes inside."),
  picture: z.number().int().nullable().describe("The [picture N] number from the article to use as the visual reference for this chapter, or null. Only use photos that clearly show the subject or setting; never diagrams, maps, charts or logos."),
  cut: z.boolean().describe("True when this chapter starts with a hard cut to a new scene; false when it continues the previous shot."),
});

export const PlanSchema = z.object({
  show: z.string().describe("The made-up name of this episode's TV show, 2-6 words, specific to the topic (funny unless the topic is serious). Never just 'Wikivideo'."),
  format: z.string().describe("The TV format in a few words, e.g. 'nature documentary', 'breaking news'."),
  bible: z.string().describe("The fixed look and sound of the episode, reused in every clip: the host or narrator (name, exact appearance and wardrobe, or 'off-screen narrator'), their voice (accent, pitch, manner), the set or locations, the visual style, lighting and palette, and the theme music. 60-130 words."),
  chapters: z.array(ChapterSchema).describe("The episode in order, 6-9 chapters: a cold open, the article's most interesting sections, and a sign-off."),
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

It is SERIOUS (serious: true) if the article is mainly about, or centrally involves: genocide, the Holocaust, war crimes, massacres, terrorism, slavery, wars and battles with casualties, disasters and accidents with deaths, murders and other violent crimes, victims of any of these, suicide, abuse, serious illness or epidemics, religion and sacred figures, living people in the news, or recent politically divisive events. A biography of someone who was persecuted, killed or died violently is SERIOUS.

Otherwise it is fine for gentle comedy (serious: false): animals, food, science, places, objects, inventions, sports, culture, most history (including wars that are famously comic, like a war against birds).

When in doubt, choose serious.`;

const SERIOUS_WORDS = /\b(holocaust|genocide|concentration camp|extermination|massacre|pogrom|war crimes?|terroris[tm]|suicide|murder(ed)?|killed|executed|ethnic cleansing|slavery|enslaved|famine|epidemic|pandemic|mass shooting|lynch(ed|ing)?|torture[ds]?|victims?|atrocit(y|ies)|bombing)\b/i;

/** A word check that runs before the seriousness model: some words always mean serious. */
export function looksSerious(text: string): boolean {
  const hits = text.match(new RegExp(SERIOUS_WORDS.source, "gi")) ?? [];
  return hits.length >= 2 || /\b(holocaust|genocide|concentration camp|massacre|war crimes?)\b/i.test(text);
}

const PLAN_INTRO = `You are the showrunner of Wikivideo, a TV channel that turns any Wikipedia article into a short episode, generated live while the viewer watches. A video model turns each chapter you write into one ~10 second clip with sound (picture, ambience, music and spoken lines), and the clips play back to back.

Plan ONE episode of 6-9 chapters (about 1-1.5 minutes):
- Chapter 1 is a cold open: hook the viewer and say what the article is about (section 0).
- Then the most interesting, visual parts of the article, in the article's order. Skip dry or unfilmable sections. Prefer surprising facts.`;

const PLAN_FUNNY = `- The last chapter is a sign-off that lands a joke and wraps up the topic.

The episode must teach real facts from the article. Every chapter's line states a true fact from its section in plain words (numbers, names, dates are good). Never invent facts.

Make it funny and charming: committed deadpan, absurd but affectionate staging, visual gags, a host who takes the format very seriously. Keep it kind; no mockery of real people.`;

const PLAN_SERIOUS = `- The last chapter is a quiet, respectful close that reflects on why the subject matters.

This is a SERIOUS topic. Make a sober, respectful documentary. No jokes, puns, gags, wordplay, silly costumes, disguises, fake accents, wacky props, exclamation marks or upbeat music. Chapter titles are plain and dignified. The narrator is calm and measured, usually off-screen. Show places, objects, documents, landscapes and quiet reenactments; never depict violence, suffering or death explicitly. Music, if any, is restrained.

The episode must teach real facts from the article. Every chapter's line states a true fact from its section in plain, careful words. Never invent facts.`;

const PLAN_RULES = `Rules:
- One chapter is one clear visual action that fits in 10 seconds. Never cram two events into one.
- Keep one recurring host or narrator with a fixed look and voice (in the bible). The host can appear on screen in some chapters and be heard over footage in others.
- Visuals must be filmable as live action or high-quality animation: show the subject itself, the places, the people (as generic actors, never as photorealistic depictions of real living people), reenactments, objects. No on-screen text, signs or props with writing, captions, charts, diagrams or maps.
- Use the article's pictures (listed with [picture N], their section and caption) as references where a photo clearly shows the subject or setting of a chapter. Reuse the best photo of the subject for several chapters if it helps keep the subject consistent. Not every chapter needs one.
- cut is true for the first chapter and whenever the scene changes; false when a chapter continues the same shot as the one before it. Use cuts freely: most chapters start a new scene.

Reply with the plan only.`;

export function planSystem(serious: boolean): string {
  return [PLAN_INTRO, serious ? PLAN_SERIOUS : PLAN_FUNNY, PLAN_RULES].join("\n");
}

export function planMessage(input: { title: string; description: string; digest: string; pictures: string; vibe: Vibe; serious: boolean }): string {
  const style = input.serious
    ? "A sober, respectful documentary (the requested style is overridden because the topic is serious)."
    : VIBES[input.vibe].hint;
  return `Article: ${input.title}${input.description ? ` (${input.description})` : ""}

Show style: ${style}

Article pictures:
${input.pictures || "(none)"}

Article text:
${input.digest}`;
}

/** Which Pika prompt format a clip uses, and the labels it may name. */
export type ClipFormat =
  | { kind: "t2va" }
  | { kind: "ref2va"; pictures: number; tail: number | null };

export const ShotSchema = z.object({
  subject: z.string().describe("Only when the request gives a reference picture: what the picture shows and exactly what to keep, e.g. 'the emu, retaining its shaggy grey-brown plumage, long neck and red eyes'. Empty string otherwise."),
  summary: z.string().describe("One sentence summarising the clip."),
  shot: z.string().describe("The full visual description of the single 10-second shot, present tense, 3-5 sentences: who and what is on screen with the host's exact look from the bible, the setting, lighting, the one action, and exactly one named camera move. Do NOT include any spoken words."),
  delivery: z.string().describe("Who speaks the line and how, without the words, e.g. 'Bob says to camera in a chipper, sunburnt Australian voice' or 'The narrator says off-screen in a hushed, velvety British voice'."),
  soundscape: z.string().describe("Ambience and physical sounds of the clip, one sentence."),
  music: z.string().describe("The bible's theme music, described the same way each time, quieter under speech. 'N/A' only if the bible has none."),
});
export type Shot = z.infer<typeof ShotSchema>;

export const DIRECTOR_SYSTEM = `You direct Wikivideo, a live TV channel that explains a Wikipedia article as a short episode. A video model (Pika H3 Flex) turns each shot you describe into a ~10 second clip with picture and sound. You describe the next clip only, as structured fields; the app assembles the model's prompt.

Rules:
- One clip is ONE continuous shot of ONE clear action at normal real-time speed. Describe it concretely and visually: subjects, setting, light, palette, motion, and exactly one camera move (slow push in, pan left, crane up, orbit, handheld follow, locked off).
- The model remembers nothing between clips. Restate the host's exact look, wardrobe and the set word for word from the bible every time they are on screen, and keep the same visual style.
- When the clip continues the previous clip, start from where it ended (pose, motion, camera) and keep the same place and light.
- When the request gives a reference picture, it is a real photo from the article. Put that subject (animal, object, building, landscape) clearly on screen in the shot, looking exactly like the photo.
- No on-screen text, signs with words, captions, titles, logos or watermarks. No morphing. People are generic actors, never a real person's likeness.
- Do not write the spoken line; the app adds it. Describe only how it is delivered.`;

export function directorMessage(r: {
  serious?: boolean;
  title: string;
  show: string;
  format: string;
  bible: string;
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
What we see: ${r.chapter.beat}
Line that will be spoken (for timing and mood only): ${r.chapter.line}
Reference picture: ${r.picture && r.clip.kind === "ref2va" && r.clip.pictures ? r.picture : "none (leave subject empty)"}${r.nextBeat ? `\n\nNext chapter, for context only (do not show it): ${r.nextBeat}` : ""}`;
}

/** Assemble Pika's prompt format from the director's fields and the plan's spoken line. */
export function assemblePrompt(shot: Shot, line: string, clip: ClipFormat): string {
  const spoken = `${shot.delivery.replace(/[.,;:\s]+$/, "")} (S1), <d>[English] ${line.trim()}</d>`;
  const music = shot.music?.trim() || "N/A";
  if (clip.kind === "t2va") {
    return `integrated_multimodal_description:\n[Shot 1] ${shot.shot.trim()} ${spoken} No on-screen text.\n\noverall_soundscape:\n${shot.soundscape.trim()}\n\nnon_diegetic_music:\n${music}`;
  }
  const defs: string[] = [];
  const keep: string[] = [];
  if (clip.pictures) {
    const subject = shot.subject.trim() || "the subject of the photo, retaining its appearance";
    defs.push(`<Subject 1> is ${subject.replace(/\.$/, "")}, from <Picture 1>.`);
    keep.push("<Subject 1> (appears in [Shot 1]): fully_preserved - retain the defined appearance.");
  }
  if (clip.tail) {
    defs.push(`<Video ${clip.tail}> is the previous clip; this clip continues directly from its final moments.`);
    keep.push(`<Video ${clip.tail}>: continue its final moment: the scene, lighting, motion, camera and sound carry across the boundary.`);
  }
  const tag = clip.tail ? "[video continuation]" : "[reference generation]";
  return `subject_definitions:\n${defs.join("\n")}\n\nsummary:\n${tag} ${shot.summary.trim()}\n\nretention_analysis:\n${keep.join("\n")}\n\ndetailed_description:\n[Shot 1] ${shot.shot.trim()} ${spoken} No on-screen text.\n\noverall_soundscape:\n${shot.soundscape.trim()}\n\nnon_diegetic_music:\n${music}`;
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
export type PageData = { slug: string; title: string; lang: string; watchable: boolean; autoWatch: boolean; vibe: Vibe; mobile: boolean; mainPage: boolean };
