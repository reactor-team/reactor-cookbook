// The page ⇄ TV choreography. The real Wikipedia page lives in #wtv-page; we
// freeze it in place, then shrink it into the TV screen's rectangle (and back)
// with the Web Animations API, so it works in every modern browser.

const EASE = "cubic-bezier(.77,0,.18,1)";
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function page(): HTMLElement {
  return document.getElementById("wtv-page")!;
}

let frozenAt = 0;

/** Pin the page where it is so it can be animated as one picture. */
export function freezePage() {
  const p = page();
  if (p.dataset.frozen) return;
  frozenAt = window.scrollY;
  p.dataset.frozen = "1";
  p.classList.add("wtv-frozen");
  p.scrollTop = frozenAt;
}

/** Put the page back in the document flow and scroll it to `y` (default: where it was). */
export function unfreezePage(y?: number) {
  const p = page();
  if (!p.dataset.frozen) return;
  delete p.dataset.frozen;
  p.classList.remove("wtv-frozen", "wtv-in-tv", "wtv-hidden");
  p.getAnimations().forEach((a) => a.cancel());
  window.scrollTo({ top: y ?? frozenAt, behavior: "instant" as ScrollBehavior });
}

/** The transform that maps the full-viewport page onto a screen rectangle, cropping like object-fit: cover. */
function fit(rect: DOMRect, radius: number) {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const s = Math.max(rect.width / vw, rect.height / vh);
  const cx = Math.max(0, (vw - rect.width / s) / 2);
  const cy = Math.max(0, (vh - rect.height / s) / 2);
  return {
    transform: `translate(${rect.left - cx * s}px, ${rect.top - cy * s}px) scale(${s})`,
    clipPath: `inset(${cy}px ${cx}px ${cy}px ${cx}px round ${radius / s}px)`,
  };
}

const FULL = { transform: "translate(0px, 0px) scale(1)", clipPath: "inset(0px 0px 0px 0px round 0px)" };

/** Shrink the frozen page into `screen`, then flash it out like a channel change. */
export async function pageIntoScreen(screen: HTMLElement) {
  const p = page();
  freezePage();
  p.classList.add("wtv-in-tv");
  const end = fit(screen.getBoundingClientRect(), 14);
  if (!reduced()) {
    await p.animate(
      [
        { ...FULL, filter: "brightness(1) saturate(1)" },
        { offset: 0.7, filter: "brightness(1.02) saturate(1.05)" },
        { ...end, filter: "brightness(1.08) saturate(1.1)" },
      ],
      { duration: 1000, easing: EASE, fill: "forwards" },
    ).finished;
    await p.animate(
      [
        { ...end, filter: "brightness(1.08)", opacity: 1 },
        { ...end, filter: "brightness(3) contrast(.6) saturate(0)", opacity: 1, offset: 0.35 },
        { ...end, filter: "brightness(3) contrast(.6) saturate(0)", opacity: 0 },
      ],
      { duration: 380, easing: "ease-out", fill: "forwards" },
    ).finished;
  }
  p.getAnimations().forEach((a) => a.cancel());
  p.classList.add("wtv-hidden");
}

/** The reverse: the page reappears in `screen` and grows back to fill the window. */
export async function pageOutOfScreen(screen: HTMLElement, scrollTo?: number) {
  const p = page();
  freezePage();
  if (scrollTo !== undefined) p.scrollTop = scrollTo;
  p.classList.remove("wtv-hidden");
  p.classList.add("wtv-in-tv");
  const start = fit(screen.getBoundingClientRect(), 14);
  if (!reduced()) {
    await p.animate(
      [
        { ...start, opacity: 0, filter: "brightness(2.5) saturate(0)" },
        { ...start, opacity: 1, filter: "brightness(1.4) saturate(.6)", offset: 0.18 },
        { ...FULL, opacity: 1, filter: "brightness(1) saturate(1)" },
      ],
      { duration: 900, easing: EASE, fill: "forwards" },
    ).finished;
  }
  unfreezePage(scrollTo);
}

/** Old-CRT power-off on an element: squash to a line, then to a dot. */
export async function crtOff(el: HTMLElement) {
  if (reduced()) return;
  await el.animate(
    [
      { transform: "scale(1, 1)", filter: "brightness(1)", opacity: 1 },
      { transform: "scale(1, .006)", filter: "brightness(5)", opacity: 1, offset: 0.55 },
      { transform: "scale(.002, .006)", filter: "brightness(8)", opacity: 0 },
    ],
    { duration: 420, easing: "cubic-bezier(.6,0,.4,1)", fill: "forwards" },
  ).finished;
}

/** Old-CRT power-on: a bright line that opens into the picture. */
export function crtOn(el: HTMLElement) {
  if (reduced()) return;
  el.animate(
    [
      { transform: "scale(1, .006)", filter: "brightness(6)" },
      { transform: "scale(1, 1)", filter: "brightness(2)", offset: 0.5 },
      { transform: "scale(1, 1)", filter: "brightness(1)" },
    ],
    { duration: 520, easing: "cubic-bezier(.2,.8,.2,1)" },
  );
}

/** Move an element from one on-screen rectangle to where it is now (FLIP). */
export function flip(el: HTMLElement, from: DOMRect, duration = 520) {
  const to = el.getBoundingClientRect();
  if (reduced() || !to.width || !from.width) return;
  const dx = from.left - to.left;
  const dy = from.top - to.top;
  const sx = from.width / to.width;
  const sy = from.height / to.height;
  el.animate(
    [{ transformOrigin: "0 0", transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` }, { transformOrigin: "0 0", transform: "none" }],
    { duration, easing: EASE },
  );
}

/**
 * The "reading" sweep: a highlighter beam runs down the page while the
 * planner works, and pictures it passes get a camera flash.
 * Returns a stop function that resolves once the current sweep finishes.
 */
export function startReading(): () => Promise<void> {
  const scan = document.createElement("div");
  scan.className = "wtv-scan";
  scan.innerHTML = `<div class="wtv-scan-band"></div><div class="wtv-scan-line"></div>`;
  document.getElementById("wtv-root")!.append(scan);
  const SWEEP = 1700;
  let running = true;
  let sweeps = 0;
  let timers: number[] = [];
  let resolveDone: (() => void) | null = null;
  const done = new Promise<void>((r) => (resolveDone = r));

  const sweep = () => {
    if (!running) {
      scan.classList.add("wtv-scan-out");
      setTimeout(() => {
        scan.remove();
        resolveDone?.();
      }, 350);
      return;
    }
    sweeps += 1;
    scan.style.setProperty("--wtv-sweep", `${SWEEP}ms`);
    scan.classList.remove("wtv-sweeping");
    void scan.offsetWidth; // restart the CSS animation
    scan.classList.add("wtv-sweeping");
    // Flash the pictures the beam passes over.
    const vh = window.innerHeight;
    timers.forEach(clearTimeout);
    timers = [];
    document.querySelectorAll<HTMLElement>("#wtv-page .mw-parser-output img, #wtv-page .mw-parser-output p").forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.bottom < 0 || r.top > vh || r.height < 8) return;
      const at = (Math.max(0, r.top) / vh) * SWEEP;
      timers.push(
        window.setTimeout(() => {
          el.classList.remove("wtv-read", "wtv-snap");
          void el.offsetWidth;
          el.classList.add(el.tagName === "IMG" ? "wtv-snap" : "wtv-read");
        }, at),
      );
    });
    window.setTimeout(sweep, SWEEP);
  };
  sweep();

  return async () => {
    running = false;
    await done;
    timers.forEach(clearTimeout);
    document.querySelectorAll(".wtv-read, .wtv-snap").forEach((el) => el.classList.remove("wtv-read", "wtv-snap"));
    void sweeps;
  };
}

/** Mark the section of the page that is on air, and optionally scroll to it. */
export function highlightSection(heading: string | null, scroll: boolean): number | null {
  document.querySelectorAll(".wtv-airing").forEach((el) => el.classList.remove("wtv-airing", "wtv-airing-head"));
  const root = document.querySelector("#wtv-page .mw-parser-output");
  if (!root) return null;
  const BODY = "p, ul, ol, dl, figure, blockquote, .thumb";
  const outsideTables = (el: Element) => !el.closest("table, .infobox, .navbox, .reflist");
  let head: HTMLElement | null = null;
  if (heading) {
    const id = heading.replace(/ /g, "_");
    const h = document.getElementById(id) ?? [...root.querySelectorAll<HTMLElement>("h2, h3, h4")].find((x) => x.textContent?.trim() === heading.trim()) ?? null;
    head = (h?.closest(".mw-heading") as HTMLElement | null) ?? h;
  }
  const marked: HTMLElement[] = [];
  const mark = (el: Element) => {
    if (!outsideTables(el)) return;
    el.classList.add("wtv-airing");
    marked.push(el as HTMLElement);
  };

  // Wikipedia's mobile (Parsoid) HTML wraps each section, heading included, in <section>.
  const section = head?.parentElement?.matches("section[data-mw-section-id]") ? head.parentElement : null;
  if (head && section) {
    head.classList.add("wtv-airing", "wtv-airing-head");
    section.querySelectorAll(BODY).forEach(mark);
  } else if (head) {
    // Desktop HTML: the section is the siblings up to the next heading of the same level or higher.
    const level = (el: Element) => Number(el.className.match(/mw-heading(\d)/)?.[1] ?? 2);
    head.classList.add("wtv-airing", "wtv-airing-head");
    const lv = level(head);
    let el = head.nextElementSibling as HTMLElement | null;
    while (el && !(el.classList.contains("mw-heading") && level(el) <= lv)) {
      if (el.matches(BODY)) mark(el);
      el = el.nextElementSibling as HTMLElement | null;
    }
  } else {
    // The introduction: paragraphs before the first heading.
    const lead = root.querySelector('section[data-mw-section-id="0"]') ?? root;
    for (const el of lead.children) {
      if (el.classList.contains("mw-heading") || el.matches("section[data-mw-section-id]:not([data-mw-section-id='0'])")) break;
      if (el.matches("p") && el.textContent?.trim()) mark(el);
    }
  }
  const target = head ?? marked[0];
  if (!target) return null;
  const p = page();
  const barH = document.querySelector(".wtv-bar")?.getBoundingClientRect().height ?? 48;
  const y = target.getBoundingClientRect().top + (p.dataset.frozen ? p.scrollTop : window.scrollY) - barH - 24;
  if (scroll && !p.dataset.frozen) window.scrollTo({ top: y, behavior: "smooth" });
  return Math.max(0, y);
}
