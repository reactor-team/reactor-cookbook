import "server-only";

import { readFile } from "node:fs/promises";
import path from "node:path";

import { PRESETS, isPreset } from "./presets";
import type { Portrait } from "./reactor";

const MAX_PORTRAIT_BYTES = 10 * 1024 * 1024;

export interface CallForm {
  portrait: Portrait | null;
  voice?: string;
  instructions?: string;
}

/**
 * Read a call's form: `preset` (one of the portraits in `assets/`, with its description from `presets.ts`) or
 * `portrait` (an uploaded image, with none); without either, the model's default portrait. `voice` (an OpenAI Realtime voice) and `instructions` (the agent's system prompt).
 */
export async function readCallForm(form: FormData): Promise<CallForm> {
  const file = form.get("portrait");
  const preset = form.get("preset");
  let portrait: Portrait | null = null;
  if (typeof preset === "string" && preset) {
    if (!isPreset(preset)) throw new Error("unknown preset");
    const bytes = await readFile(path.join(process.cwd(), "assets", `${preset}.jpg`));
    const { description } = PRESETS.find((p) => p.id === preset)!;
    portrait = { name: `${preset}.jpg`, type: "image/jpeg", bytes: new Uint8Array(bytes), description };
  } else if (file instanceof File && file.size > 0) {
    if (!file.type.startsWith("image/") || file.size > MAX_PORTRAIT_BYTES) {
      throw new Error("the portrait must be an image of at most 10 MB");
    }
    portrait = { name: file.name || "portrait", type: file.type, bytes: new Uint8Array(await file.arrayBuffer()) };
  }
  const text = (key: string) => {
    const value = form.get(key);
    return typeof value === "string" && value.trim() ? value.trim().slice(0, 4000) : undefined;
  };
  return { portrait, voice: text("voice"), instructions: text("instructions") };
}
