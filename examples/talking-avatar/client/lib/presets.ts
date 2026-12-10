/**
 * The portraits that ship in `assets/`, each with the voice it speaks with by default and a description of what it
 * shows: the person and the place. The page's server sends the description with the portrait in the session's starting
 * `set_avatar`, so a model that renders under a text prompt describes the person it is given; without one, as for an
 * uploaded portrait, the model uses its own prompt. Keep each description true to its image, in the words of the
 * model's training captions (AURA's are Hallo3's), or the model drifts toward the person the text describes.
 */
export const PRESETS = [
  {
    id: "maya",
    name: "Maya",
    voice: "marin",
    description:
      "A woman in her late thirties with fair skin and shoulder-length dark brown wavy hair, wearing a navy " +
      "crew-neck sweater, in a bright modern home office with white shelves holding books and small plants.",
  },
  {
    id: "daniel",
    name: "Daniel",
    voice: "cedar",
    description:
      "A middle-aged man with tanned skin, short salt-and-pepper hair and a short gray beard, wearing a light blue " +
      "button-up shirt open at the collar, in a warm study with wooden bookshelves and a glowing table lamp.",
  },
  {
    id: "amara",
    name: "Amara",
    voice: "coral",
    description:
      "A young woman with medium-brown skin and dark curly shoulder-length hair, wearing a mustard-yellow V-neck " +
      "top, in a cozy café with green plants and warm lights behind her.",
  },
  {
    id: "kenji",
    name: "Kenji",
    voice: "ash",
    description:
      "An elderly East Asian man with short white hair and round wire-rimmed glasses, wearing a dark green knit " +
      "cardigan over a white collared shirt, in a calm living room with a wooden bookcase and a potted plant.",
  },
] as const;

export type PresetId = (typeof PRESETS)[number]["id"];

/** OpenAI Realtime voices the agent can speak with. */
export const VOICES = ["marin", "cedar", "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse"];

export function isPreset(id: string): id is PresetId {
  return PRESETS.some((p) => p.id === id);
}
