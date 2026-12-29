import "@fontsource-variable/host-grotesk";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./style.css";
import { createGrain } from "./grain";
import { createLive, type Demo, type Mode } from "./live";
import { createMeasured } from "./measured";
import { loadRecording } from "./recording";

const demos: Demo[] = ["chase", "checklist", "cartons", "camera"];
/** Links to the page's earlier demos still lead to what they could do. */
const moved: Record<string, [Demo, Mode?]> = {
  direction: ["camera", "question"], event: ["camera", "event"], kit: ["checklist"], compare: ["checklist"],
};
const experience = document.getElementById("experience")!;
const panel = document.getElementById("live-panel")!;
const tabs = [...document.querySelectorAll<HTMLButtonElement>("[role=tab]")];
const live = createLive();

function show(next: Demo, mode?: Mode) {
  experience.dataset.view = next;
  for (const tab of tabs) {
    const chosen = tab.dataset.view === next;
    tab.setAttribute("aria-selected", String(chosen));
    tab.tabIndex = chosen ? 0 : -1;
    if (chosen) panel.setAttribute("aria-labelledby", tab.id);
  }
  live.show(next, mode);
}

function choose(tab: HTMLButtonElement) {
  show(tab.dataset.view as Demo);
  const url = new URL(location.href);
  url.searchParams.set("demo", tab.dataset.view!);
  history.replaceState(null, "", url);
}

tabs.forEach((tab, index) => {
  tab.onclick = () => choose(tab);
  tab.onkeydown = event => {
    const to = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: -1 }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    const next = tabs.at(to % tabs.length)!;
    choose(next);
    next.focus();
  };
});

const examples = [...document.querySelectorAll<HTMLButtonElement>("[data-example]")];
for (const button of examples) button.onclick = () => {
  for (const other of examples) {
    other.setAttribute("aria-pressed", String(other === button));
    document.getElementById("example-" + other.dataset.example)!.hidden = other !== button;
  }
};

const asked = new URLSearchParams(location.search).get("demo") ?? "";
// The page opens on a demo that already has answers from the model.
const [first, mode] = moved[asked] ?? [demos.find(name => name === asked) ?? (live.hasRun ? "chase" : "cartons")];
show(first, mode);

// One arc behind the title and the demo, and a quieter one in each section below.
const intro = document.querySelector<HTMLElement>(".intro")!;
const [speed, build] = document.querySelectorAll<HTMLCanvasElement>("canvas.grain");
/** On a narrow screen there's only room above the words. */
const corner = (wide: number, high: number): [number, number, number, number] => [wide * 1.02, -high * .3, wide * .66, high * 1.1];
createGrain([
  [document.getElementById("backdrop") as HTMLCanvasElement, (wide, high) => ({
    oval: [wide * .4, high * 1.04, Math.max(wide * .74, 400), high * .98], turn: .16, gain: .86,
    words: [wide / 2, intro.offsetTop + intro.offsetHeight / 2, Math.min(wide * .5, 400), intro.offsetHeight / 2],
  })],
  [speed, (wide, high) => wide <= 900 ? { oval: corner(wide, high), paper: true }
    : { oval: [wide * 1.02, -high * .12, wide * .42, high * .74], turn: .2, paper: true }],
  [build, (wide, high) => ({ oval: [wide * .16, high * 1.5, wide * .4, high * 1.2], paper: true })],
], () => live.moving);

try {
  createMeasured(await loadRecording());
  experience.dataset.ready = "true";
} catch {
  document.getElementById("load-error")!.hidden = false;
}
