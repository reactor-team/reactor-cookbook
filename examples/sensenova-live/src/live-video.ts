/** The live panel's sample questions, its form, and the detail of each video answer. live.ts owns the session. */
import type { Answer, Camera, Outcome, Query } from "./video-query.ts";

export type VideoKind = "question" | "event";
export interface VideoRequest { command: string; data: Record<string, unknown> }
export interface Decision extends Answer { probabilities: Record<string, number>; choice: string }
export interface EventResult extends Answer {
  present_probability: number; start_seconds: number; end_seconds: number; predicted_iou: number;
}
interface Draft { sample: number; text: string; options: string }
interface Sample { name: string; text: string; options?: string }

const FRAMES = 16;
/** The model package's limit on a request's text, counting a bare label as its own description. */
const TEXT_BYTES = 480;
const OWN = -1;
const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
export const seconds = (value: number) => value.toFixed(1) + " s";

/** Every list has a way out, because the model always picks one of the answers. */
const SAMPLES: Record<VideoKind, Sample[]> = {
  question: [
    { name: "Gesture", text: "What is the person doing with their hand?",
      options: "waving\nthumbs up\npointing\nvictory sign\nrock horns\nOK sign\nsomething else\nno hand in view" },
    { name: "Hand direction", text: "Which way does the hand move across the picture?",
      options: "left to right\nright to left\nno movement\ncan’t tell" },
    { name: "Pick up or put down", text: "What happens to the object?",
      options: "picked up\nput down\nneither\ncan’t tell" },
    { name: "Nod or shake", text: "How does the person move their head?",
      options: "nodding up and down\nshaking side to side\nkeeping still\ncan’t tell" },
  ],
  event: [
    { name: "Wave", text: "Someone waves a hand" },
    { name: "Pick something up", text: "A hand picks up an object" },
    { name: "Leave the picture", text: "A person leaves the picture" },
  ],
};

export const CAMERA_STATUS: Record<Camera, string> = {
  waiting: "Waiting for the model to see the picture",
  mine: "Collecting the first seconds of video",
  other: "The model is using video from another connection in this session, so its answers aren’t shown here.",
  unknown: "Reactor can’t tell which connection the video came from, so the model won’t answer from it.",
};

export function explain(outcome: Outcome) {
  if (outcome.kind === "accepted") return "";
  if (outcome.kind === "refused") return "The model refused that. " + outcome.reason;
  return "The model hasn’t confirmed that. It may still take it." + (outcome.reason ? ` (${outcome.reason})` : "");
}

/** How long to show an answer without a newer one. The window takes a frame every sixteenth of its length. */
export const staleAfter = (query: Query) => 3000 + query.windowSeconds / FRAMES * 1000;

/** Checks what the model package checks, so most mistakes show before a session is spent on them. */
function line(text: string, what: string) {
  const clean = text.normalize("NFC").trim().replace(/\s+/g, " ");
  if (!clean) throw new Error(`Write ${what}.`);
  if (/[<>]/.test(clean)) throw new Error("Use plain text without angle brackets.");
  return clean;
}

function readOptions(text: string) {
  const rows = text.split("\n").filter(row => row.trim()).map(row => line(row, "an answer"));
  if (rows.length < 2 || rows.length > 8) throw new Error("Write two to eight answers, one per line.");
  const options = rows.map(row => {
    const colon = row.indexOf(":");
    const label = (colon < 0 ? row : row.slice(0, colon)).trim();
    const meaning = colon < 0 ? label : row.slice(colon + 1).trim();
    if (!label || [...label].length > 32 || !meaning) {
      throw new Error("Write each answer as a label of up to 32 characters, or as “label: description”.");
    }
    return { label, meaning };
  });
  if (new Set(options.map(({ label }) => label.toLowerCase())).size !== options.length) {
    throw new Error("Give each answer a different label.");
  }
  return { rows, text: options.map(({ label, meaning }) => label + meaning).join("") };
}

/** `onPick` runs when a sample is chosen. Editing the text only marks it as the visitor's own. */
export function createLiveVideo(onPick: () => void) {
  const text = { question: get<HTMLInputElement>("video-question"), event: get<HTMLInputElement>("video-event") };
  const options = get<HTMLTextAreaElement>("video-options");
  const lookBack = get<HTMLSelectElement>("video-window");
  const editor = get<HTMLDetailsElement>("video-edit");
  const rows = get("video-answers");
  const facts = get("video-times");
  let kind: VideoKind = "question";
  // Each kind keeps its own choice, and the visitor's own words are kept next to the samples.
  const drafts = new Map<VideoKind, Draft>(), own = new Map<VideoKind, Draft>();
  const samples = () => SAMPLES[kind];
  const draft = () => {
    let found = drafts.get(kind);
    if (!found) drafts.set(kind, found = { sample: 0, text: samples()[0].text, options: samples()[0].options ?? "" });
    return found;
  };

  function clear() {
    rows.replaceChildren();
    facts.hidden = true;
    for (const id of ["video-covered", "video-gap", "video-clock"]) get(id).textContent = "—";
  }

  function mark() {
    const { sample, options: answers } = draft();
    for (const button of get("samples").children) button.setAttribute("aria-pressed", String((button as HTMLElement).dataset.sample === String(sample)));
    const labels = kind === "event" ? [] : answers.split("\n").map(row => row.split(":")[0].trim()).filter(Boolean);
    get("sample-answers").textContent = labels.length ? "Answers: " + labels.join(", ") : "Gives an estimate that it happened, and when.";
  }

  function pick(sample: number) {
    const chosen = samples()[sample];
    const saved = own.get(kind);
    // With nothing of their own yet, a visitor starts from what's there.
    const next = chosen ? { sample, text: chosen.text, options: chosen.options ?? "" } : saved ?? { ...draft(), sample: OWN };
    drafts.set(kind, next);
    text[kind].value = next.text;
    options.value = next.options;
    get("video-error").textContent = "";
    mark();
    if (chosen) return onPick();
    own.set(kind, { ...next });
    editor.open = true;
    text[kind].focus();
    text[kind].select();
  }

  function edited() {
    const next = { sample: OWN, text: text[kind].value, options: options.value };
    drafts.set(kind, next);
    own.set(kind, { ...next });
    mark();
  }
  for (const field of [text.question, text.event, options]) field.addEventListener("input", edited);

  function row(name: string, meaning: string, value: number, chosen: boolean) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    const number = document.createElement("b");
    label.textContent = meaning === name ? name : `${name}: ${meaning}`;
    number.textContent = value.toFixed(2);
    item.style.setProperty("--share", String(value));
    item.dataset.chosen = String(chosen);
    if (chosen) item.setAttribute("aria-current", "true");
    item.append(label, number);
    return item;
  }

  /** The interval as the visitor would describe it, for the line under the picture. */
  function interval(result: EventResult) {
    const about = result.clock === "approximate" ? "about " : "";
    // Times count from the first frame in the model's window. Counting back from the last one is easier
    // to follow. That isn't "ago", because the last frame is already older than this result.
    const [from, to] = [result.start_seconds, result.end_seconds].map(at => Math.max(0, result.duration_seconds - at).toFixed(1));
    return `${about}${from} to ${to} s before the last frame`;
  }

  return {
    clear,
    interval,
    choose(next: VideoKind) {
      kind = next;
      for (const field of document.querySelectorAll<HTMLElement>("[data-kind]")) field.hidden = field.dataset.kind !== kind;
      editor.open = false;
      const { text: words, options: answers } = draft();
      text[kind].value = words;
      options.value = answers;
      get("samples").replaceChildren(...[...samples().map(({ name }, index) => [name, index] as const), ["Your own", OWN] as const].map(([name, index]) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = name;
        button.dataset.sample = String(index);
        button.onclick = () => pick(index);
        return button;
      }));
      get("samples").setAttribute("aria-label", kind === "event" ? "Choose an event to look for" : "Choose a question");
      mark();
    },
    /** Opens the form on a mistake, so the field to fix is in view. */
    fix(message: string) {
      editor.open = true;
      get("video-error").textContent = message;
    },
    /** The form as a command. Throws with something to fix if the model would refuse it. */
    read(): VideoRequest {
      const window_seconds = Number(lookBack.value);
      const request = line(text[kind].value, kind === "event" ? "an event to look for" : "a question");
      const answers = kind === "event" ? undefined : readOptions(options.value);
      if (new TextEncoder().encode(request + (answers?.text ?? "")).length > TEXT_BYTES) {
        throw new Error("That’s too long. Shorten the question or its answers.");
      }
      return answers
        ? { command: "set_video_question", data: { question: request, options: answers.rows.join("\n"), window_seconds } }
        : { command: "set_video_event", data: { event: request, window_seconds } };
    },
    showAnswer(query: Query, type: string, answer: Answer) {
      if (type === "video_decision") {
        const { probabilities, choice } = answer as Decision;
        facts.hidden = true;
        rows.replaceChildren(...Object.entries(probabilities).map(([name, value]) => row(name, query.meanings[name] ?? name, value, name === choice)));
      } else {
        const result = answer as EventResult, length = result.duration_seconds || 1;
        rows.replaceChildren();
        get("video-present").textContent = result.present_probability.toFixed(2);
        get("video-when").textContent = interval(result);
        get("video-iou").textContent = result.predicted_iou.toFixed(2);
        const bar = get("video-bar");
        bar.style.left = result.start_seconds / length * 100 + "%";
        bar.style.width = Math.max(0, result.end_seconds - result.start_seconds) / length * 100 + "%";
        facts.hidden = false;
      }
      get("video-covered").textContent = seconds(answer.duration_seconds);
      get("video-gap").textContent = seconds(answer.max_gap_seconds);
      get("video-clock").textContent = answer.clock === "capture" ? "From the sender" : "Approximate";
    },
  };
}
