import { Reactor } from "@reactor-team/js-sdk";
import { createBelt, place, SHOWN, type CartonRun } from "./cartons";
import { Chase, WIDE, type Aim, type Judged, type Run, type Sight } from "./chase";
import { createTable, ITEMS, type Item, type Table } from "./checklist";
import { LiveTask, type Job } from "./live-task.ts";
import { CAMERA_STATUS, createLiveVideo, explain, seconds, staleAfter, type Decision, type EventResult } from "./live-video";
import { createLine, ENDINGS, type Grant, type Line } from "./line";
import { createProgram, FPS, moving, type Source } from "./program";
import { loadRecording } from "./recording";
import type { Query } from "./video-query.ts";


export type Demo = "chase" | "checklist" | "cartons" | "camera";
export type Mode = "question" | "event" | "checklist";
interface Session {
  abort: AbortController;
  reactor?: Reactor;
  task?: LiveTask;
  /** The one track this session sends, whichever demo is on. */
  stream?: MediaStream;
  timer?: number;
  /** The connection is up and the track is on it. */
  published?: boolean;
  recoveries: number;
}
interface Config { live: boolean; sessionSeconds: number; ahead: number; retryAfter: number }
interface Moderation { type: string; data?: { action?: string } }
/** A visitor who has asked for a turn, until they get one. The recorded demos go on meanwhile. */
interface Wait {
  abort: AbortController;
  line?: Line;
  place?: number;
  /** When it should be their turn, by the server's estimate. */
  due?: number;
  /** It's their turn, until then. */
  until?: number;
}
interface Verdict { asked?: string; answer?: string; score?: number; note?: string; result?: Result }
/** Whether the model was right, kept apart from what it said, and what the picture really shows. */
interface Result { right: boolean; fact: string }

const ITEM = /^[\p{L}\p{N}](?:[\p{L}\p{N} '-]{0,30}[\p{L}\p{N}])?$/u;
const STALE_MS = 2500;
/** How long to wait for a first answer beyond the window it needs. */
const FIRST_MS = 8000;
/** A camera that stands still this long isn't showing what's happening. */
const STALL_MS = 2000;
const WATCH_MS = 250;
const ANNOUNCE_MS = 5000;
const RECOVERIES = 2;
/** What the answer in view is worth right now, in a word next to it. */
const STATES = { off: "Not live", recorded: "Recorded", waiting: "Waiting", live: "Live", paused: "Paused", stopped: "Stopped" };
const LOST = "The model was given another task. Try again to go back to this one.";
/** The model's own labels, as answers to the question on the page. */
const AIMS: Record<Aim, string> = { left: "Left", right: "Right", fire: "On target", wait: "Not in view" };
const QUESTIONS: Record<Exclude<Demo, "camera">, string> = {
  chase: "Where is the ball?", checklist: "What’s on the table?", cartons: "Is this box intact and closed? Model says:",
};
/** The model's labels for a box, in the words of the question and of the model's own instructions. */
const BOXES: Record<string, string> = { pass: "Intact and closed", reject: "Damaged or open", review: "Can’t tell" };
/** What the belt does with a box after each answer. */
const SORTED: Record<string, string> = { pass: "Boxes kept", reject: "Boxes removed", review: "Set aside" };
const FIRST_RIGHT = "Time to first correct list";
/** Only the camera shows something real, and nothing else may look as if it did. */
const SOURCES: Record<Demo, string> = { chase: "Drawn scene", checklist: "Drawings", cartons: "AI-generated photos", camera: "Your camera" };
/** Every answer the model can pick, for the demos where that's always the same few. */
const CHOICES: Partial<Record<Demo, string[]>> = { chase: Object.values(AIMS), cartons: Object.values(BOXES) };
const INVITES: Record<Demo, [answer: string, note: string]> = {
  chase: ["Throw the ball", "In a live session, the model chases it."],
  checklist: ["", ""], cartons: ["", ""],
  camera: ["Ask your camera", "Pick a question to try on your camera."],
};
const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
/** The model time is next to the answer where there's room, and always under "How this works". */
const showStep = (time: string) => { for (const id of ["live-step", "step-again"]) get(id).textContent = time; };
const title = (text: string) => text[0].toUpperCase() + text.slice(1);
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));
/** For recordings, which have the times in milliseconds. */
const short = (ms: number) => (ms / 1000).toFixed(2) + " s";
/** For what this page times itself. A picture is sent up to a fifteenth of a second after it's drawn,
 * and nothing says when, so more digits would mean nothing. */
const rough = (ms: number) => (ms / 1000).toFixed(1) + " s";
const recordedOn = ({ gpu, recorded }: { gpu: string; recorded: string }) => gpu.replace(/^NVIDIA[ _]/, "") + ", " +
  new Date(recorded.slice(0, 10) + "T12:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });


function readItems(inputs: HTMLInputElement[]) {
  const items = inputs.map(input => input.value.normalize("NFC").trim().replace(/ {2,}/g, " ")).filter(Boolean);
  if (!items.length) throw new Error("Name at least one object.");
  if (items.some(item => !ITEM.test(item))) throw new Error("Use letters, numbers, spaces, hyphens and apostrophes.");
  if (new Set(items.map(item => item.toLowerCase())).size !== items.length) throw new Error("Give each object a different name.");
  return items;
}

function countdown(left: number) {
  if (left >= 3600) return Math.ceil(left / 3600) + " h";
  return Math.floor(left / 60) + ":" + String(left % 60).padStart(2, "0");
}

async function picture(path: string) {
  const image = new Image();
  image.src = path;
  await image.decode();
  return image;
}
/** Runs `load` once, and again only if it failed. */
function once<T>(load: () => Promise<T>) {
  let value: Promise<T> | undefined;
  return () => value ??= load().catch(error => { value = undefined; throw error; });
}
/** A recorded Chase run, which `pnpm smoke --record` saves. The build finds it if it's there. */
const [chaseRun] = Object.values(import.meta.glob<string>("./chase-run.json", { query: "?url", import: "default", eager: true }));
/** Fetched, not imported, because a browser may remember that an import failed and never ask again. */
const loadRun = once(async () => {
  if (!chaseRun) return;
  const response = await fetch(chaseRun);
  if (!response.ok) throw new Error("The recorded run could not be loaded.");
  return await response.json() as Run;
});

/**
 * The stage, its answer and the controls, for every demo. Without a session the demos play recorded
 * answers, or none where there's no recording. A live session covers all of them. The Worker keeps
 * the API key and hands this page a token for one session. The canvas on the stage is the picture
 * the model gets, and changing demos changes that picture and the model's task, not the session.
 */
export function createLive() {
  const canvas = get<HTMLCanvasElement>("program");
  const viewer = get("live-viewer");
  const camera = get<HTMLVideoElement>("camera");
  const start = get<HTMLButtonElement>("start");
  const stop = get<HTMLButtonElement>("stop");
  const retry = get<HTMLButtonElement>("retry");
  const ask = get<HTMLButtonElement>("ask");
  const pause = get<HTMLButtonElement>("pause");
  const status = get("live-status");
  const form = get<HTMLFormElement>("items-form");
  const inputs = [...form.querySelectorAll("input")];
  const modes = [...document.querySelectorAll<HTMLButtonElement>("[data-live]")];
  const items = [...document.querySelectorAll<HTMLButtonElement>("[data-item]")];
  const recent = createLiveVideo(() => void change());
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  let config: Config = { live: false, sessionSeconds: 60, ahead: 0, retryAfter: 0 };
  let session: Session | undefined;
  let waiting: Wait | undefined;
  let line: Line | undefined;
  let granted: ((grant: Grant) => void) | undefined;
  let closing: Promise<unknown> | undefined;
  let openAt = 0;
  /** The server has said whether live sessions are on, or hasn't answered. */
  let checked = false;
  let ticking: number | undefined;

  let demo: Demo = "chase";
  let mode: Mode = "question";
  /** Nothing starts moving by itself. The visitor can still move things. */
  let paused = reduced.matches;
  let visible = true;
  let eyes: MediaStream | undefined;
  let asking = false, askAgain = false;
  /** Set once the model has the video question for this picture, so it can take another in place. */
  let onVideo = false;
  /** Counts changes of picture or task. Work begun for an earlier one stops when it sees a newer one. */
  let step = 0;
  let stale: number | undefined, watcher: number | undefined;
  /** The camera checklist that the model last confirmed for this task. */
  let agreed: string[] | undefined;
  let latest = "", warning = "", saidAt = 0, taggedAt = 0;
  /** For this visit to a demo: answers and how many were right, boxes sorted, and when the table changed. */
  let heard = 0, right = 0, caught: number | undefined;
  let sorted: Record<string, number> = {};
  let now: Table = { mug: true, notebook: true }, changedAt: number | undefined;

  const program = createProgram(canvas, () => visible || !!session?.published, () => {
    // Each Chase picture that's sent gets a tag of its own.
    if (demo !== "chase" || !session?.published || chase.still || performance.now() - taggedAt < 1000 / FPS - 3) return;
    taggedAt = performance.now();
    session.task!.advance();
  });
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }).observe(canvas.parentElement!.parentElement!);

  // ── The demos ───────────────────────────────────────────────────────────

  const chase = new Chase();
  const cameraSource = moving(camera, 640);

  const loadTable = once(async () => {
    const [sheet, recording] = await Promise.all([picture("/kit/frames.png"), loadRecording()]);
    const table = createTable(sheet, recording, {
      onChange(next) {
        now = next;
        // Each button names what it will do, which also says whether the thing is there now.
        for (const button of items) {
          const item = button.dataset.item as Item, words = `${now[item] ? "Remove" : "Add"} ${item}`;
          button.dataset.there = String(now[item]);
          if (button.textContent !== words) button.textContent = words;
        }
        canvas.setAttribute("aria-label", `A drawn table with ${ITEMS.filter(([item]) => now[item]).map(([, name]) => "a " + name.toLowerCase()).join(" and ") || "nothing on it"}`);
        get("stage").style.setProperty("--ground", table.color);
        if (!session?.published) return;
        changedAt = performance.now();
        // The last time was about the last change.
        if (demo === "checklist") tally([[FIRST_RIGHT, "…"]]);
      },
      onShown(shown) {
        const names = ITEMS.map(([, name]) => name);
        renderItems(names, shown?.visible, shown?.unclear);
        if (!shown) return verdict({ note: "" });
        showStep(Math.round(shown.step) + " ms");
        verdict({ answer: shown.unclear ? "Unclear" : listed(names, shown.visible), note: shown.right ? "Matches the picture" : "Doesn’t match the picture" });
        tally([[FIRST_RIGHT, shown.after === undefined ? "…" : short(shown.after)]]);
      },
    });
    return { table, source: recordedOn({ gpu: "B200", recorded: recording.sessions[0].recorded }) };
  });

  const loadBelt = once(async () => {
    const [sheet, run] = await Promise.all([picture("/cartons/photos.webp"), fetch("/cartons/replies.json").then(response => {
      if (!response.ok) throw new Error("The carton run could not be loaded.");
      return response.json() as Promise<CartonRun>;
    })]);
    const buttons = SHOWN.map(index => {
      const button = document.createElement("button"), label = document.createElement("span");
      button.type = "button";
      button.style.setProperty("--photo", place(index));
      label.textContent = run.cartons[index].name;
      button.append(label);
      button.onclick = () => {
        if (!retry.hidden) return void apply();
        belt.send(index);
      };
      return button;
    });
    get("live-boxes").replaceChildren(...buttons);
    const mark = (index: number) => {
      buttons.forEach((button, at) => button.setAttribute("aria-pressed", String(SHOWN[at] === index)));
      canvas.setAttribute("aria-label", `A cardboard box on a belt: ${run.cartons[index].name.toLowerCase()}`);
    };
    let answers: string[] = [];
    const fit = (choice: string, index: number): Result => {
      const { expected, name } = run.cartons[index];
      return { right: choice === expected, fact: `The box is ${expected === "pass" ? "intact and closed" : name.toLowerCase()}` };
    };
    const belt = createBelt(sheet, run, {
      onSend(index) { answers = []; mark(index); clearAnswer(); },
      onArrive() {
        if (!session?.published) return;
        // The new tag goes on now that the whole box is in the picture, so only it is judged.
        const mine = step;
        expect(0);
        void session.task!.look().then(looked => { if (looked.kind === "failed" && mine === step) halt(looked.reason); });
      },
      onReply(look, count) {
        answers.push(look.answer);
        const same = answers.every(answer => answer === look.answer);
        showStep(look.step_ms + " ms");
        verdict({ answer: BOXES[look.answer], result: fit(look.answer, belt.index),
          note: count === 1 ? "Checked once" : `Checked ${count} times, ${same ? "same answer each time" : "with different answers"}` });
      },
      onSorted(answer) {
        sorted[answer] = (sorted[answer] ?? 0) + 1;
        showSorted();
      },
    });
    const all = run.cartons.flatMap(box => box.looks.map(look => look.answer === box.expected));
    get("carton-facts").textContent = `The recorded run had six boxes and ${all.length} answers. ${all.filter(Boolean).length} were right. ` +
      run.cartons.filter(box => box.looks.some(look => look.answer !== box.expected)).map(box =>
        `The ${all.length - all.filter(Boolean).length} wrong ones were all about a ${box.name.toLowerCase()} box, which isn’t one of the four here.`).join(" ");
    return { belt, mark, source: recordedOn(run.source), expected: (index: number) => run.cartons[index].expected, fit };
  });
  let belt: Awaited<ReturnType<typeof loadBelt>> | undefined;
  let table: Awaited<ReturnType<typeof loadTable>> | undefined;

  const showSorted = () => tally(["pass", "reject", "review"].filter(answer => answer !== "review" || sorted.review)
    .map(answer => [SORTED[answer], String(sorted[answer] ?? 0)]));
  const videoKind = () => demo === "camera" && mode !== "checklist" ? mode : undefined;
  const listed = (names: string[], there: string[]) => names.map(item => (there.includes(item) ? "✓ " : "− ") + item).join("   ");

  async function source(): Promise<Source | undefined> {
    if (demo === "chase") return chase.source;
    if (demo === "checklist") return (table = await loadTable()).table.source;
    if (demo === "cartons") return (belt = await loadBelt()).belt.source;
    return eyes && cameraSource;
  }

  function job(): Job {
    if (demo === "chase") return { kind: "arena" };
    if (demo === "cartons") return { kind: "inspection" };
    if (videoKind()) return { kind: "video", ...recent.read() };
    return { kind: "checklist", items: demo === "checklist" ? ITEMS.map(([, name]) => name) : readItems(inputs) };
  }

  /** Starts the scene from rest: for the model, with what was recorded, or held still while a session
   * connects, so that nothing recorded can pass for a live answer. */
  function begin(as: "live" | "recorded" | "held", chosen: boolean) {
    const live = as === "live", moving = !paused && as !== "held", mine = step;
    if (demo === "chase") {
      chase.auto = moving;
      chase.start(live);
      canvas.setAttribute("aria-label", "An orange ball on a dark field, and a white crosshair in the middle");
      if (as === "recorded") void loadRun().then(run => {
        if (!run || mine !== step || session || chase.thrown) return;
        // Held still, it has no answer to show yet, so it isn't called a recording until it has.
        chase.play(run, (sight, judged) => {
          get("live-source").textContent = recordedOn(run.source);
          aimed(sight, judged);
        }, () => { heard = right = 0; }); // Or the count would go past what was recorded.
      }, () => {
        // By now the visitor may be in a session or on another demo, which this has nothing to do with.
        if (mine !== step || session) return;
        get("live-said").textContent = get("verdict-note").textContent = "The recording didn’t load. You can still throw.";
        retry.hidden = false;
        // Trying again took the button away, so give the keyboard its place back.
        if (document.activeElement === status) retry.focus({ preventScroll: true });
      });
    } else if (demo === "checklist") {
      table!.table.start(as !== "recorded", moving && !chosen);
      if (live) tally([[FIRST_RIGHT, "…"]]);
      changedAt = undefined;
    } else if (demo === "cartons") {
      get("stage").style.setProperty("--ground", belt!.belt.color);
      belt!.mark(belt!.belt.index);
      belt!.belt.start(as !== "recorded", moving, reduced.matches);
      showSorted();
    } else canvas.setAttribute("aria-label", "Your camera");
    button();
    if (as === "recorded" && (demo === "checklist" || demo === "cartons")) get("live-source").textContent = (demo === "checklist" ? table! : belt!).source;
  }

  // ── What the visitor sees ───────────────────────────────────────────────

  function stand(state: keyof typeof STATES) {
    get("verdict").dataset.state = state;
    get("verdict-state").textContent = STATES[state];
  }

  /** The answer is one unit with the picture, so they're in view together on any screen. */
  function verdict({ asked, answer, score, note, result }: Verdict) {
    const node = get("verdict-answer");
    get("verdict").dataset.answered = String(!!answer);
    stand(answer ? session?.published ? "live" : "recorded" : session ? "waiting" : "off");
    if (asked !== undefined) get("verdict-asked").textContent = asked;
    const words = answer ?? (session ? "Waiting" : INVITES[demo][0]);
    if (node.textContent !== words) node.textContent = words;
    node.dataset.long = String(words.length > 13);
    light(answer);
    get("verdict-score").textContent = score === undefined ? "" : score.toFixed(2);
    get("verdict-note").textContent = note ?? "";
    const bar = get("verdict-result"), word = !result ? "" : result.right ? "Correct" : "Wrong";
    bar.dataset.right = result ? String(result.right) : "";
    bar.children[0].textContent = word;
    bar.children[1].textContent = result?.fact ?? "";
    const aloud = result ? `${answer}. ${word}. ${result.fact}` : answer;
    if (!aloud || !session || saidAt && performance.now() - saidAt < ANNOUNCE_MS || get("live-said").textContent === aloud) return;
    // Answers arrive several times a second, which is too often to read out.
    get("live-said").textContent = aloud;
    saidAt = performance.now();
  }

  /** Lights the answer the model picked, among all that it could have. */
  function light(answer?: string) {
    const names = CHOICES[demo] ?? [], keys = get("keys");
    if (names.some((name, at) => keys.children[at]?.textContent !== name)) keys.replaceChildren(...names.map(name => {
      const key = document.createElement("span");
      key.textContent = name;
      return key;
    }));
    for (const key of keys.children) key.toggleAttribute("data-lit", key.textContent === answer);
  }

  function tally(facts: string[][]) {
    const list = get("tally");
    if (list.children.length !== facts.length) list.replaceChildren(...facts.map(() => {
      const row = document.createElement("div");
      row.append(document.createElement("dt"), document.createElement("dd"));
      return row;
    }));
    facts.forEach(([name, value], at) => {
      const [term, detail] = list.children[at].children;
      if (term.textContent !== name) term.textContent = name;
      if (detail.textContent !== value) detail.textContent = value;
    });
  }

  function aimed({ choice, probability, inference_ms }: Sight, judged: Judged) {
    heard++;
    if (judged.right) right++;
    if (judged.caught !== undefined) {
      caught = judged.caught;
      get("catch").replaceChildren(document.createElement("i"));
    }
    viewer.dataset.aim = choice;
    latest = AIMS[choice];
    showStep(Math.round(inference_ms) + " ms");
    verdict({ answer: latest, score: probability, note: `${judged.right ? "" : choice === "wait" ? "Wrong, it was in view. " : "Wrong, it wasn’t there. "}About ${rough(judged.elapsed)} after the picture` });
    tally([...(session ? [["Last catch", caught === undefined ? "…" : rough(caught)]] : []), ["Correct answers", `${right} of ${heard}`]]);
  }

  /** What the model will be asked, before it has been. */
  function plan() {
    if (demo !== "camera") return QUESTIONS[demo];
    if (videoKind()) return get<HTMLInputElement>(videoKind() === "event" ? "video-event" : "video-question").value;
    return "What’s in view?";
  }

  function clearAnswer(answer?: string, note?: string) {
    clearTimeout(stale);
    recent.clear();
    latest = "";
    viewer.dataset.aim = "";
    showStep("—");
    get("live-said").textContent = "";
    saidAt = 0;
    renderItems();
    verdict({ note: note ?? (session ? "" : INVITES[demo][1]) });
    if (answer) get("verdict-answer").textContent = answer;
  }

  function renderItems(names?: string[], there?: string[], unclear = false) {
    if (!names) {
      try { names = demo === "camera" ? agreed ?? readItems(inputs) : ITEMS.map(([, name]) => name); } catch { return; /* The form reports it on submit. */ }
    }
    const list = get("live-items");
    if (list.children.length !== names.length) list.replaceChildren(...names.map(() => {
      const row = document.createElement("li"), mark = document.createElement("i");
      mark.setAttribute("aria-hidden", "true");
      row.append(mark, document.createElement("span"), document.createElement("b"));
      return row;
    }));
    names.forEach((item, at) => {
      const row = list.children[at] as HTMLElement, state = !there ? "Not checked" : unclear ? "Unclear" : there.includes(item) ? "In view" : "Missing";
      if (row.children[1].textContent !== item) row.children[1].textContent = item;
      if (row.children[2].textContent !== state) row.children[2].textContent = state;
      row.dataset.state = state.toLowerCase();
    });
  }

  function fresh(ms: number, after: number) {
    showStep(Math.round(ms) + " ms");
    status.textContent = "Live on Reactor";
    retry.hidden = true;
    clearTimeout(stale);
    stale = window.setTimeout(() => {
      clearAnswer(undefined, "Waiting for a fresh answer");
      status.textContent = "Waiting for a fresh answer";
    }, after);
  }

  /** Says so if no answer comes. */
  function expect(ms: number) {
    clearTimeout(stale);
    stale = window.setTimeout(() => {
      status.textContent = "No answer yet. Keep waiting, or try again.";
      retry.hidden = false;
    }, ms + FIRST_MS);
  }

  /** What a video question is waiting for. */
  function waitingFor(query: Query) {
    return query.camera === "mine" && !session?.task?.isSettled
      ? `Watching ${query.windowSeconds} s of the new picture before answering` : CAMERA_STATUS[query.camera];
  }

  /** Paused, Chase has no answer to show: the model is still sent the picture, but nothing counts. */
  function showPaused() {
    clearAnswer("Paused", "Throw the ball or press Play.");
    stand("paused");
    status.textContent = "Paused";
  }
  function goOn() {
    clearAnswer();
    status.textContent = "Waiting for a fresh answer";
    expect(0);
  }

  /** Whether the demo moves by itself, and so whether the button says Pause or Play. */
  const moves = () => !paused && !(demo === "checklist" && table && !table.table.auto);

  const secondsTo = (at: number) => Math.max(0, Math.ceil((at - Date.now()) / 1000));
  const waitSeconds = () => secondsTo(openAt);
  const people = (count: number) => count === 1 ? "1 person" : count + " people";
  const about = (left: number) => left < 45 ? "less than a minute" : left < 90 ? "about a minute" : `about ${Math.round(left / 60)} minutes`;

  /** What the status line says when no session is on. */
  function idle() {
    if (!config.live) return "";
    if (waiting) {
      if (waiting.until) return "It’s your turn. Press Start.";
      if (!waiting.place) return "Joining the line";
      return `${waiting.place === 1 ? "You’re next" : `You’re number ${waiting.place} in line`}, ${about(secondsTo(waiting.due!))}.`;
    }
    if (waitSeconds()) return ENDINGS.full;
    if (config.ahead) return `${people(config.ahead)} ahead of you. Turns last up to ${config.sessionSeconds} seconds.`;
    return `Your turn lasts up to ${config.sessionSeconds} seconds, for all four demos.`;
  }

  const pageTitle = document.title;
  function button() {
    clearTimeout(ticking);
    const wait = waitSeconds(), called = waiting?.until;
    const needsCamera = demo === "camera" && !eyes;
    document.body.dataset.session = String(!!session);
    stop.hidden = !session && !waiting;
    stop.textContent = waiting ? "Leave the line" : "Stop";
    start.hidden = checked && !config.live && !session || !!session && !(needsCamera && session.published) || !!waiting && !called;
    start.disabled = !session && !called && (!config.live || !!closing || wait > 0);
    start.textContent = session ? "Turn on camera" : called ? `Start your turn (${secondsTo(called)})`
      : config.live && wait > 0 ? "Opens in " + countdown(wait) : config.ahead ? "Join the line" : "Test it live";
    start.dataset.called = String(!!called);
    document.title = called ? "Your turn · " + pageTitle : pageTitle;
    get("offline").hidden = !checked || config.live || !!session;
    ask.disabled = !session?.published || asking || needsCamera;
    get("time-left").hidden = !session;
    get("live-empty").hidden = !needsCamera;
    canvas.hidden = needsCamera;
    pause.hidden = demo === "camera";
    pause.textContent = moves() ? "Pause" : "Play";
    if (!session && (wait > 0 || waiting)) ticking = window.setTimeout(() => {
      button();
      if (!session && (waiting || !waitSeconds())) rest();
    }, 500);
  }
  /** Written only when it changes, because a screen reader reads it out each time. */
  function rest() {
    const words = idle();
    if (status.textContent !== words) status.textContent = words;
  }

  // ── Changing the picture or the task ────────────────────────────────────

  /** Stops the picture and its answers but keeps the session, so the visitor can try again. */
  function halt(message: string) {
    step++;
    clearInterval(watcher);
    onVideo = asking = askAgain = false;
    session?.task?.idle();
    chase.stop();
    program.show(undefined);
    // The reason belongs where the visitor is looking. #live-status is what reads it out.
    clearAnswer("No answer", message);
    stand("stopped");
    status.textContent = message;
    retry.hidden = false;
    button();
  }

  /** The canvas goes on sending its last frame if its video stops, so the model would answer about
   * a picture that isn't moving. This can't notice a camera that keeps sending the same picture. */
  function watch(video: HTMLVideoElement) {
    let at = video.currentTime, still = 0;
    clearInterval(watcher);
    watcher = window.setInterval(() => {
      still = video.currentTime === at ? still + 1 : 0;
      at = video.currentTime;
      if (still * WATCH_MS >= STALL_MS) halt("The video stopped moving, so its answers are off. Try again.");
    }, WATCH_MS);
  }

  /**
   * Makes the model work on what's on the page. Answers stop at once. They start again when the
   * model has seen the new picture, has its new task and the wait after a change is over.
   * Without a session, this plays what was recorded. `chosen` leaves the table as the visitor set it.
   */
  async function apply(chosen = false) {
    const mine = ++step;
    clearInterval(watcher);
    onVideo = asking = askAgain = false;
    session?.task?.idle();
    chase.stop();
    program.show(undefined);
    warning = get("video-error").textContent = get("items-error").textContent = "";
    heard = right = 0;
    caught = undefined;
    sorted = {};
    agreed = undefined;
    tally([]);
    clearAnswer();
    get("verdict-asked").textContent = plan();
    get("live-source").textContent = SOURCES[demo];
    get("stage").style.setProperty("--ground", { chase: "#0b0b0a", checklist: "", cartons: "", camera: "#0b0b0a" }[demo]);
    retry.hidden = true;
    button();
    const current = () => mine === step;
    try {
      // What went wrong last time is over as soon as something else is tried.
      if (session?.published && !document.hidden) status.textContent = "Changing the picture";
      const next = await source();
      if (!current()) return;
      if (!next) {
        if (session?.published) status.textContent = "The camera is off";
        return;
      }
      if (!session?.published) {
        program.show(next);
        begin(session ? "held" : "recorded", chosen);
        return;
      }
      if (document.hidden) return;
      let work: Job;
      try { work = job(); } catch (error) {
        // Nothing is sent until there's something to ask.
        if (videoKind()) recent.fix((error as Error).message);
        else get("items-error").textContent = (error as Error).message;
        status.textContent = get("verdict-note").textContent = "Fix the text to go on.";
        stand("stopped");
        return;
      }
      status.textContent = "Showing the model this picture";
      begin("live", chosen);
      program.show(next);
      const { task } = session;
      const started = await task!.start(work);
      if (!current() || started.kind === "replaced") return;
      if (started.kind === "failed") {
        halt(started.reason);
        if (work.kind === "video") recent.fix(warning || started.reason);
        return;
      }
      onVideo = work.kind === "video";
      if (onVideo) status.textContent = waitingFor(task!.active!);
      else if (demo === "chase" && chase.still) showPaused();
      // Tagged answers can come before the command's own reply.
      else if (!latest) { status.textContent = "Waiting for the first answer"; expect(0); }
      if (demo === "camera") watch(camera);
    } catch (error) {
      if (!current()) return;
      if (session) return halt(error instanceof Error ? error.message : "That demo could not start.");
      get("load-error").hidden = false;
    }
  }

  /** The form or a sample changed. Only the question does, so the picture goes on. */
  async function change() {
    if (!session?.published) return preview();
    if (!onVideo) return void apply();
    if (asking) { askAgain = true; return; }
    const mine = step, { task } = session;
    const error = get("video-error");
    asking = true;
    button();
    try {
      do {
        askAgain = false;
        const { command, data } = recent.read();
        warning = "";
        error.textContent = "Asking. Any answer shown is still for the last request.";
        const outcome = await task!.ask(command, data);
        if (mine !== step) return;
        error.textContent = explain(outcome) || warning;
      } while (askAgain);
    } catch (failure) {
      if (mine === step) recent.fix((failure as Error).message);
    } finally {
      if (mine === step) { asking = false; button(); }
    }
  }
  function preview() { clearAnswer(); get("verdict-asked").textContent = plan(); }

  // ── The camera ──────────────────────────────────────────────────────────

  function closeCamera() {
    eyes?.getTracks().forEach(track => track.stop());
    eyes = undefined;
    camera.srcObject = null;
  }

  async function openCamera() {
    status.textContent = "Allow camera access";
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
      });
    } catch (error) {
      throw error instanceof DOMException && error.name === "NotAllowedError"
        ? new Error("Camera access was blocked. Allow it in your browser and try again.") : error;
    }
    // The visitor may have stopped or gone to another demo while the prompt was up.
    if (!session || demo !== "camera") { stream.getTracks().forEach(track => track.stop()); return; }
    closeCamera();
    eyes = stream;
    camera.srcObject = stream;
    void camera.play().catch(() => {});
    // The device or the browser can pause a camera. The canvas would go on sending its last frame.
    const track = stream.getVideoTracks()[0];
    track.addEventListener("mute", () => { if (eyes === stream && session?.published) halt("The camera paused. Answers start again when it’s back."); });
    track.addEventListener("unmute", () => { if (eyes === stream && session?.published && !retry.hidden) void apply(); });
    track.addEventListener("ended", () => {
      if (eyes !== stream) return;
      closeCamera();
      void apply().then(() => { if (session) status.textContent = "The camera stopped"; });
    }, { once: true });
    button();
  }

  // ── The session ─────────────────────────────────────────────────────────

  async function loadConfig() {
    const response = await fetch("/api/config", { cache: "no-store" });
    if (!response.ok) throw new Error("The demo server didn’t answer. Try again.");
    config = await response.json();
    openAt = Date.now() + config.retryAfter * 1000;
  }

  function finish(ending: Session, message: string) {
    if (session !== ending) return;
    session = undefined;
    ending.abort.abort();
    granted = undefined;
    // This is what ends the session and lets the next visitor in, however this one's connection fares.
    line?.leave();
    line = undefined;
    ending.task?.idle();
    clearInterval(ending.timer);
    ending.stream?.getTracks().forEach(track => track.stop());
    closeCamera();
    get("time-left").textContent = "";
    // Start stays off until the connection has closed and the server says who's ahead.
    closing = Promise.race([Promise.resolve(ending.reactor?.disconnect()).catch(() => {}), sleep(10_000)])
      .then(loadConfig).catch(() => {})
      .finally(() => { closing = undefined; button(); });
    void apply();
    status.textContent = message;
  }

  function createTask(owner: Session, reactor: Reactor) {
    const own = () => session === owner;
    return new LiveTask((command, data) => reactor.sendCommand(command, data), {
      mark: turn => {
        if (turn !== undefined && demo === "chase") {
          chase.note(turn);
          // `pnpm smoke --record` listens for these. Nothing on the page does.
          canvas.dispatchEvent(new CustomEvent("sent", { detail: { turn, at: performance.now(), ...chase.state } }));
        }
        program.mark(turn);
      },
      onQuery: next => {
        if (!own()) return;
        retry.hidden = true;
        clearAnswer();
        verdict({ asked: `${next.text} (last ${next.windowSeconds} s)`,
          note: next.camera === "other" || next.camera === "unknown" ? CAMERA_STATUS[next.camera] : undefined });
        status.textContent = waitingFor(next);
        expect(next.windowSeconds * 1000);
        if (!asking) get("video-error").textContent = warning;
      },
      onUnknownQuery: () => { if (own()) halt("The model is answering something this page didn’t ask. Try again to ask yours."); },
      onLost: () => { if (own()) halt(LOST); },
      onSettling: asked => { if (own()) status.textContent = waitingFor(asked); },
      onVideo: (asked, type, answer) => {
        recent.showAnswer(asked, type, answer);
        if (type === "video_decision") {
          const { choice, probabilities } = answer as Decision;
          latest = title(choice);
          verdict({ answer: latest, score: probabilities[choice], note: `${seconds(answer.duration_seconds)} of video` });
        } else {
          const result = answer as EventResult;
          // The model gives times even for an event that never happens, so the estimate comes first.
          latest = result.present_probability.toFixed(2);
          verdict({ answer: latest, note: `Its estimate, from 0 to 1, that it happened. If so: ${recent.interval(result)}` });
        }
        fresh(answer.inference_ms, staleAfter(asked));
      },
      onInspection: result => {
        // While boxes ride in and out, the picture isn't of one box.
        if (!belt?.belt.resting) return;
        belt.belt.hear(result.choice);
        latest = BOXES[result.choice] ?? title(result.choice);
        verdict({ answer: latest, score: result.probability, result: belt.fit(result.choice, belt.belt.index) });
        fresh(result.inference_ms, STALE_MS);
      },
      onAim: (result, turn) => {
        const sight = result as Sight, judged = chase.hear(sight, turn);
        if (!judged) return;
        canvas.dispatchEvent(new CustomEvent("answer", { detail: { turn, at: performance.now(), ...sight, ...judged } }));
        aimed(sight, judged);
        fresh(result.inference_ms, STALE_MS);
      },
      onItems: names => {
        if (demo === "camera") agreed = names;
        renderItems(names);
      },
      onChecklist: ({ items: names, visible: there, unclear, inference_ms }) => {
        if (demo === "camera") agreed = names;
        renderItems(names, there, unclear);
        latest = unclear ? "Unclear" : listed(names, there);
        let note = "";
        if (demo === "checklist") {
          const fits = !unclear && ITEMS.every(([item, name]) => now[item] === there.includes(name));
          note = fits ? "Matches the picture" : "Doesn’t match the picture";
          if (fits && changedAt !== undefined) {
            tally([[FIRST_RIGHT, rough(performance.now() - changedAt)]]);
            changedAt = undefined;
          }
        }
        verdict({ answer: latest, note });
        fresh(inference_ms, STALE_MS);
      },
    });
  }

  /** Sends the stage as the session's video track. */
  async function publish(owner: Session) {
    owner.stream ??= program.stream();
    await owner.reactor!.publishTrack("camera", owner.stream.getVideoTracks()[0]);
    owner.abort.signal.throwIfAborted();
    owner.published = true;
    void apply();
  }

  /** A dropped connection doesn't end the session, so go back to it before giving up. */
  async function recover(owner: Session) {
    const cause = owner.reactor!.getLastError?.()?.code;
    const over = "The connection ended" + (cause ? ` (${cause})` : "");
    if (owner.recoveries++ >= RECOVERIES) return finish(owner, over);
    owner.published = false;
    void apply();
    status.textContent = "The connection dropped. Reconnecting";
    try {
      await Promise.race([owner.reactor!.reconnect(), sleep(15_000).then(() => { throw new Error("timeout"); })]);
      if (session === owner) await publish(owner);
    } catch { finish(owner, over); }
  }

  /** The visitor stops waiting, because their turn has come or because it won't. */
  function endWait(ending: Wait) {
    waiting = undefined;
    ending.abort.abort();
  }
  function leave(ending: Wait, message: string) {
    if (waiting !== ending) return;
    endWait(ending);
    line?.leave();
    line = undefined;
    status.textContent = message;
    button();
    void loadConfig().then(button).catch(() => {});
  }

  /** Asks for a turn. With nobody ahead, it starts at once. */
  async function join() {
    if (session || waiting || closing) return;
    if (!ready()) return;
    const owner: Wait = waiting = { abort: new AbortController() };
    const { signal } = owner.abort;
    button();
    try {
      status.textContent = "Checking the line";
      // Live sessions may have been turned off since this page loaded.
      await loadConfig();
      signal.throwIfAborted();
      if (!config.live || waitSeconds()) { endWait(owner); rest(); return button(); }
      const response = await fetch("/api/join", { method: "POST", signal });
      const { ticket, error } = await response.json() as { ticket?: string; error?: string };
      if (!response.ok || !ticket) throw new Error(error ?? "You couldn’t join the line. Try again.");
      signal.throwIfAborted();
      line = createLine(ticket, {
        onPlace(place, seconds) {
          if (waiting !== owner) return;
          Object.assign(owner, { place, due: Date.now() + seconds * 1000, until: undefined });
          button();
          rest();
        },
        onCalled(seconds) {
          // The connection dropped as they pressed Start, so the server didn't hear it.
          if (granted) return line?.start();
          if (waiting !== owner) return;
          // Someone who has waited may have gone to do something else, so they say when they're ready.
          if (!owner.place) { endWait(owner); return void run(); }
          owner.until = Date.now() + seconds * 1000;
          button();
          rest();
        },
        onStarted: grant => granted?.(grant),
        onEnded(reason) {
          const message = ENDINGS[reason] ?? "Your turn ended.";
          if (waiting === owner) leave(owner, message);
          else if (session) finish(session, message);
        },
      });
    } catch (error) {
      if (waiting === owner) leave(owner, error instanceof Error ? error.message : "You couldn’t join the line. Try again.");
    }
  }

  /** Whether there's something to ask the model. If not, the form says what to fix. */
  function ready() {
    try { job(); return true; } catch (error) {
      if (videoKind()) recent.fix((error as Error).message);
      else get("items-error").textContent = (error as Error).message;
      return false;
    }
  }

  /** The visitor's turn. */
  async function run() {
    const owner: Session = { abort: new AbortController(), recoveries: 0 };
    const { signal } = owner.abort;
    session = owner;
    void apply();
    try {
      // The turn's clock hasn't started, so there's time to allow the camera.
      if (demo === "camera") {
        await openCamera();
        signal.throwIfAborted();
        void apply();
      }
      status.textContent = "Connecting to Reactor";
      const token = await new Promise<Grant>((resolve, reject) => {
        signal.addEventListener("abort", () => reject(new Error("Stopped")), { once: true });
        granted = grant => { granted = undefined; resolve(grant); };
        line!.start();
      });
      const reactor = owner.reactor = new Reactor({ modelName: token.model });
      const task = owner.task = createTask(owner, reactor);
      let ready = false, recovering = false;
      reactor.on("error", error => {
        // Other errors, such as a schema that didn't load, don't mean that the connection is gone.
        // `statusChanged` says when it is, and a failed connect() or publishTrack() throws.
        if (error.operation === "sendCommand") task.fail(error);
      });
      reactor.on("statusChanged", state => {
        if (state === "ready") ready = true;
        if (state !== "disconnected" || !ready || recovering || session !== owner) return;
        recovering = true;
        void recover(owner).finally(() => { recovering = false; });
      });
      reactor.on("message", message => { if (session === owner) task.receive(message); });
      reactor.on("runtimeMessage", message => {
        const { type, data } = message as Moderation;
        if (type !== "moderation" || session !== owner) return;
        if (data?.action === "terminate") finish(owner, "Reactor’s content check ended the session. Change your text and try again.");
        else get(videoKind() ? "video-error" : "items-error").textContent = warning = "Reactor’s content check flagged that text.";
      });
      const deadline = performance.now() + token.sessionSeconds * 1000;
      const count = () => {
        const left = Math.max(0, Math.ceil((deadline - performance.now()) / 1000));
        get("time-left").textContent = countdown(left) + " left";
        if (!left) finish(owner, "Time’s up");
      };
      count();
      owner.timer = window.setInterval(count, 250);
      await reactor.connect(token.jwt, { sessionId: token.sessionId });
      signal.throwIfAborted();
      await publish(owner);
    } catch (error) {
      if (session === owner) finish(owner, error instanceof Error ? error.message : "The live session could not start.");
    }
  }

  // ── Controls ────────────────────────────────────────────────────────────

  function layout() {
    const kind = videoKind(), part = demo !== "camera" ? demo : kind ? "video" : "items";
    for (const node of document.querySelectorAll<HTMLElement>("[data-part]")) node.hidden = !node.dataset.part!.split(" ").includes(part);
    get("live-panel").dataset.demo = demo;
    get("live-panel").dataset.list = String(part === "items" || part === "checklist");
    for (const choice of modes) choice.setAttribute("aria-pressed", String(choice.dataset.live === mode));
    if (kind) recent.choose(kind);
  }

  start.onclick = () => {
    if (!session && waiting?.until) {
      if (!ready()) return;
      endWait(waiting);
      return void run();
    }
    if (!session) return void join();
    const owner = session;
    openCamera().then(() => { if (session === owner && eyes) void apply(); })
      .catch((error: Error) => { if (session === owner && demo === "camera") status.textContent = error.message; });
  };
  stop.onclick = () => {
    if (waiting) leave(waiting, "You left the line");
    else if (session) finish(session, "Stopped");
    // Stop is gone now, so keep the keyboard's place next to it.
    status.focus({ preventScroll: true });
  };
  retry.onclick = () => { void apply(); status.focus({ preventScroll: true }); };
  pause.onclick = () => {
    paused = moves();
    if (demo === "chase") {
      const live = session?.published && retry.hidden;
      if (paused) {
        chase.rest();
        if (live) showPaused();
      } else {
        const rested = chase.still;
        chase.wake();
        if (live && rested) goOn();
      }
    }
    chase.auto = !paused;
    if (table) table.table.auto = !paused && demo === "checklist";
    if (belt) belt.belt.auto = !paused;
    button();
  };
  for (const choice of modes) choice.onclick = () => { mode = choice.dataset.live as Mode; layout(); void apply(); };

  // The ball: drag it, tap where it should go, press an arrow key or use the buttons.
  const mine = () => {
    // In a session, Try again means that everything has stopped. Without one, only the recording is missing.
    if (demo !== "chase" || session && !retry.hidden) return false;
    if (chase.replaying) {
      chase.start(false);
      tally([]);
      clearAnswer();
      get("live-source").textContent = SOURCES.chase;
    }
    if (chase.still && session?.published) goOn();
    return true;
  };
  const spot = (event: PointerEvent) => {
    const box = canvas.getBoundingClientRect(), scale = WIDE / box.width;
    return [(event.clientX - box.left) * scale, (event.clientY - box.top) * scale] as const;
  };
  canvas.onpointerdown = event => {
    if (event.button || !mine()) return;
    canvas.setPointerCapture(event.pointerId);
    chase.press(...spot(event));
  };
  canvas.onpointermove = event => { if (demo === "chase") chase.drag(...spot(event)); };
  canvas.onpointerup = canvas.onpointercancel = () => { if (demo === "chase") chase.release(); };
  for (const push of document.querySelectorAll<HTMLButtonElement>("[data-throw]")) push.onclick = () => { if (mine()) chase.push(Number(push.dataset.throw)); };
  viewer.addEventListener("keydown", event => {
    const side = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!side || demo !== "chase" || !mine()) return;
    event.preventDefault();
    chase.push(side);
  });

  const toggle = (item: Item) => {
    if (demo !== "checklist" || !table) return;
    // The button named a change, so it's made even if everything has to start again.
    const again = !retry.hidden;
    table.table.toggle(item);
    if (again) return void apply(true);
    button();
  };
  for (const button of items) button.onclick = () => toggle(button.dataset.item as Item);
  canvas.onclick = event => {
    if (demo !== "checklist" || !table) return;
    const box = canvas.getBoundingClientRect();
    toggle(table.table.at((event.clientX - box.left) / box.width));
  };

  get<HTMLFormElement>("video-form").onsubmit = event => {
    event.preventDefault();
    if (!ask.disabled) void change();
  };
  inputs.forEach(input => input.addEventListener("input", () => { if (!session) renderItems(); }));
  form.onsubmit = event => {
    event.preventDefault();
    const at = step, error = get("items-error");
    error.textContent = "";
    try {
      const names = readItems(inputs);
      if (!session?.published || !eyes) { renderItems(names); return; }
      if (!retry.hidden) return void apply();
      session.task!.setItems(names).catch((failure: Error) => { if (at === step) error.textContent = failure.message; });
    } catch (failure) { error.textContent = (failure as Error).message; }
  };
  // A hidden page can't keep its pictures moving, so the model's window would have holes in it.
  document.addEventListener("visibilitychange", () => {
    if (!session?.published) return;
    void apply();
    if (document.hidden) status.textContent = "Paused while the page is hidden";
  });
  addEventListener("pagehide", () => {
    if (waiting) leave(waiting, "You left the line");
    if (session) finish(session, "Stopped");
  });
  // What scrolls under the picture and its answer must come out from under them when it's focused. The
  // styles do that for buttons. A browser shows a text field's caret without regard to them.
  get("live-panel").addEventListener("focusin", ({ target }) => {
    const field = target as HTMLElement;
    if (field.matches("input, textarea, select") && !viewer.contains(field)) setTimeout(() => field.scrollIntoView({ block: "nearest" }), 60);
  });
  new ResizeObserver(() => { document.documentElement.style.setProperty("--unit", viewer.offsetHeight + "px"); }).observe(viewer);

  void loadConfig().catch(() => {}).finally(() => { checked = true; if (!session) rest(); button(); });

  return {
    /** Chase has a recorded run to play, so it has answers before a session starts. */
    hasRun: !!chaseRun,
    /** Shows a demo. A session in progress moves to it. */
    show(next: Demo, ask?: Mode) {
      if (next !== "camera") closeCamera();
      demo = next;
      if (ask) mode = ask;
      layout();
      void apply();
      if (!session && checked) rest();
    },
    /** False while the visitor has paused the demos, so the page's decoration can hold still too. */
    get moving() { return !paused; },
  };
}
