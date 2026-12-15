import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { PageData, Vibe } from "../shared/show";
import { vibeParam } from "../shared/vibe-link";
import { signInResult, status as siteStatus, tokenSource, type Status } from "./access";
import { closingBy, setContext, track, type ClosedBy } from "./analytics";
import type { Mode, OnAir } from "./Episode";
import { Intro, introSeen, markIntroSeen } from "./Intro";
import { PoweredBy } from "./PoweredBy";
import { episodeFeed } from "./feed";
import { RemixButton, RemixPanel } from "./Remix";
import { freezePage, hidePageBehind, pageIntoScreen, pageOutOfScreen, unfreezePage } from "./transitions";
import { ACCESS, APP } from "../shared/config";
import { MARK_H, MARK_LINES, MARK_W } from "../shared/mark";

// The TV, the player and the Pika H3 Flex SDK are most of this app's script, and only a visitor who
// presses Watch needs them. They load on their own, shortly after the page has (see App), so every
// Wikipedia page gets a small script and the TV is still there by the time Watch is pressed.
let Episode: (typeof import("./Episode"))["default"] | null = null;
const loadEpisode = () => import("./Episode").then((m) => void (Episode = m.default));

/** Run `fn` once the page is on screen: a tab opened in the background spends nothing until it is looked at. */
function whenVisible(fn: () => void): () => void {
  if (document.visibilityState === "visible") {
    fn();
    return () => {};
  }
  const onChange = () => {
    if (document.visibilityState !== "visible") return;
    document.removeEventListener("visibilitychange", onChange);
    fn();
  };
  document.addEventListener("visibilitychange", onChange);
  return () => document.removeEventListener("visibilitychange", onChange);
}

type Stage = "idle" | Mode;
/** What started an episode, for analytics. */
type Source = "button" | "title" | "key" | "intro" | "link";

// One audio element for the whole page. Mobile Safari only lets an element make
// sound if it was started inside a user gesture, and the episode's audio track
// arrives seconds after the tap, so we start this one silently on the tap itself.
const tvAudio = new Audio();
tvAudio.autoplay = true;
const SILENCE = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
function unlockAudio() {
  tvAudio.srcObject = null;
  tvAudio.src = SILENCE;
  void tvAudio.play().then(() => tvAudio.pause()).catch(() => {});
}

const VIBE_KEY = "wtv_vibe";

/** The show style to start with: the one in the address (a shared link), or else the one picked last time. */
function startVibe(page: PageData): Vibe {
  if (new URLSearchParams(location.search).has("vibe")) return page.vibe;
  try {
    const saved = localStorage.getItem(VIBE_KEY);
    return saved && saved in page.styles ? (saved as Vibe) : page.vibe;
  } catch {
    return page.vibe;
  }
}

/** The history entry Watch adds: the browser's Back button then closes the TV and stays on the article. */
const WATCHING = "wtv-watching";

/** A name with its first letter in upper case, by the language's own rule where the browser knows the language. */
function capital(name: string, lang: string): string {
  try {
    return name.charAt(0).toLocaleUpperCase(lang) + name.slice(1);
  } catch {
    // Some Wikipedia codes ("map-bms") are not language tags a browser accepts.
    return name.charAt(0).toUpperCase() + name.slice(1);
  }
}

/** A language's name in that language ("cs" is "Čeština"), as Wikipedia's own list writes the others. */
function ownName(lang: string): string {
  if (lang === "simple") return "Simple English";
  try {
    return capital(new Intl.DisplayNames([lang], { type: "language" }).of(lang) ?? lang, lang);
  } catch {
    return lang;
  }
}

export function App({ page }: { page: PageData }) {
  const VIBES = page.styles;
  const [stage, setStage] = useState<Stage>("idle");
  const stageRef = useRef(stage);
  stageRef.current = stage;
  const [vibe, setVibe] = useState<Vibe>(() => startVibe(page));
  // Every analytics event says which show style was picked when it happened.
  useEffect(() => setContext({ vibe }), [vibe]);
  const [episode, setEpisode] = useState<{ key: number; jwt: () => Promise<string> } | null>(null);
  const [onAir, setOnAir] = useState<OnAir>(null);
  const [ended, setEnded] = useState(false);
  // Which part of the article's series is on: the next one starts inside the TV, as a new episode.
  const [part, setPart] = useState(page.part);
  const episodePage = useMemo(() => ({ ...page, part }), [page, part]);
  /**
   * Another episode without leaving the TV: a new plan and a new video session, with a new token unless
   * `jwt` is given (a token that opened no session, after no GPU was free: see tokenSource() in access.ts).
   */
  function restart(toPart: number, why: ClosedBy, jwt: () => Promise<string> = tokenSource()) {
    closingBy(why);
    setPart(toPart);
    setOnAir(null);
    setEnded(false);
    setEpisode({ key: Date.now(), jwt });
  }
  /**
   * Part `n` of the article, as an episode of its own. The next part usually plays straight on inside
   * the episode (see joinNext() in Episode.tsx); this is for the strip's last note, which skips ahead,
   * and for a next part that could not be joined on in time.
   */
  function nextPart(n: number) {
    track("next_part_started", { part: n, vibe });
    restart(n, "next_part");
  }
  const [toast, setToast] = useState<string | null>(null);
  // How busy the GPUs are and how many free episodes are left today, said on the bar before Watch is pressed.
  const [access, setAccess] = useState<Status | null>(null);
  useEffect(() => {
    if (stage !== "idle") return;
    return whenVisible(() => void siteStatus().then(setAccess));
  }, [stage]);
  const spent = Boolean(access?.tries && access.tries.left <= 0 && !access.ownKey);
  // The other languages this article is written in, for the language picker: Wikipedia's own list.
  const [languages, setLanguages] = useState<{ lang: string; name: string; title: string }[]>([]);
  useEffect(() => {
    let live = true;
    fetch(`/api/languages?${new URLSearchParams({ slug: page.slug, lang: page.lang })}`)
      .then((r) => r.json() as Promise<{ languages?: typeof languages }>)
      .then((d) => live && setLanguages(d.languages ?? []))
      .catch(() => {}); // the picker then only shows this page's language
    return () => {
      live = false;
    };
  }, [page.slug, page.lang]);
  /** Open this article in another language: its episode is then told in that language. */
  function changeLanguage(lang: string) {
    const to = languages.find((l) => l.lang === lang);
    if (!to) return;
    track("language_changed", { from: page.lang, to: lang });
    const q = new URLSearchParams();
    if (lang !== "en") q.set("lang", lang);
    if (vibe !== "auto") q.set("vibe", vibeParam(VIBES[vibe]));
    // Picked on the TV: the episode starts again in that language.
    if (stage !== "idle") {
      q.set("watch", "1");
      closingBy("language_changed");
    }
    location.href = `/wiki/${encodeURIComponent(to.title.replace(/ /g, "_"))}${q.size ? `?${q}` : ""}`;
  }
  // The same picker on the article's bar and on the TV, where its menu has it too.
  const languageSelect = (
    <select value={page.lang} onChange={(e) => changeLanguage(e.target.value)}>
      <option value={page.lang}>{ownName(page.lang)}</option>
      {languages.map((l) => (
        <option key={l.lang} value={l.lang}>
          {capital(l.name, l.lang)}
        </option>
      ))}
    </select>
  );
  const languagePicker = (
    <label className="wtv-vibe wtv-lang" title="Language: the article, and its episode, in another language">
      <span className="wtv-sr">Language</span>
      <span className="wtv-vibe-emoji" aria-hidden="true">🌐</span>
      {languageSelect}
    </label>
  );
  const screen = useRef<HTMLDivElement | null>(null);
  const [titleSlot, setTitleSlot] = useState<HTMLElement | null>(null);
  // First visit: a one-time welcome that spotlights the Watch button. Not for
  // people who arrived via a "watch" link: they already know, and it starts on its own.
  const [intro, setIntro] = useState(false);
  useEffect(() => {
    if (page.autoWatch) return markIntroSeen();
    if (introSeen()) return;
    const t = setTimeout(() => setIntro(true), 700); // let Wikipedia land first
    return () => clearTimeout(t);
  }, [page.autoWatch]);
  function closeIntro() {
    markIntroSeen();
    setIntro(false);
  }

  // On Wikipedia's Main Page, Watch plays today's featured article.
  const [featured, setFeatured] = useState<{ path: string; title: string } | null>(null);
  useEffect(() => {
    if (!page.mainPage) return;
    document.title = APP.station; // some editions add a tag line the Worker can't tell from an article's name
    const a = document.querySelector<HTMLAnchorElement>("#mp-tfa b a[href], #mp-tfa p > a[href]");
    if (a) setFeatured({ path: new URL(a.href).pathname, title: a.textContent?.trim() || "today's featured article" });
  }, [page.mainPage]);

  // Ask for the episode now, so Watch has it at once: the plan can take half a minute, and the first
  // picture can't come before it. Again when another show style is picked; an episode already made
  // costs nothing.
  useEffect(() => {
    if (page.watchable) return whenVisible(() => void episodeFeed(page, vibe, page.part));
  }, [page, vibe]);
  // On the Main Page, today's featured article, which Watch opens: everyone's first visit plans the same one.
  useEffect(() => {
    if (!featured) return;
    const slug = decodeURIComponent(featured.path.replace(/^\/wiki\//, ""));
    return whenVisible(() => void episodeFeed({ slug, lang: page.lang }, vibe, 1));
  }, [featured, vibe, page.lang]);

  /** Watch was pressed for the featured article: it opens on its own page, and the keys stay, greyed, until then. */
  const [leaving, setLeaving] = useState(false);
  function watchFeatured(source: Source) {
    if (!featured || leaving) return;
    setLeaving(true);
    closeIntro();
    track("featured_watched", { source, vibe });
    const q = new URLSearchParams({ watch: "1" });
    if (vibe !== "auto") q.set("vibe", vibeParam(VIBES[vibe]));
    if (page.lang !== "en") q.set("lang", page.lang);
    location.href = `${featured.path}?${q}`;
  }

  // The static placeholder bar the Worker painted is replaced by ours.
  useEffect(() => {
    document.getElementById("wtv-bar-placeholder")?.remove();
    const h1 = document.getElementById("firstHeading");
    if (h1 && page.watchable) {
      const slot = document.createElement("span");
      slot.className = "wtv-title-slot";
      h1.append(slot);
      setTitleSlot(slot);
      return () => {
        slot.remove();
      };
    }
  }, [page.watchable]);

  // Back from signing in with Reactor (src/worker/signin.ts): note how it went, and take ?signin out of the
  // address, so a reload or a shared link doesn't say it again. The TV says it (see Episode.tsx).
  useEffect(() => {
    if (!signInResult) return;
    track(signInResult === "ok" ? "signed_in" : "signin_failed", signInResult === "ok" ? undefined : { reason: signInResult });
    const url = new URL(location.href);
    url.searchParams.delete("signin");
    history.replaceState(history.state, "", url);
  }, []);

  // A link with a style's old name (?vibe=kids), or one typed another way: the address takes the name the
  // picker shows, so that is what gets copied.
  useEffect(() => {
    const url = new URL(location.href);
    const name = vibeParam(VIBES[page.vibe]);
    if (!url.searchParams.has("vibe") || url.searchParams.get("vibe") === name) return;
    url.searchParams.set("vibe", name);
    history.replaceState(history.state, "", url);
  }, []);

  // Arriving with ?watch: let the page land, then start.
  useEffect(() => {
    // From the end card of another episode (?watch=tv) the article was served out of sight, and the TV comes
    // on at once, without the page shrinking into it. A page that can't be watched is shown after all.
    const direct = document.body.classList.contains("wtv-direct");
    if (!page.autoWatch || !page.watchable) return document.body.classList.remove("wtv-direct");
    // The TV's own entry (its address has ?watch=1), opened again: a reload, Back from another page, or
    // a tab the browser restores (Safari on a phone reloads a tab it put away while another app was
    // open). The TV only comes on from a press, so this shows the article; its episode is still planned
    // as the page lands, for when Watch is pressed.
    const nav = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
    if (history.state === WATCHING || nav?.type === "reload" || nav?.type === "back_forward") {
      document.body.classList.remove("wtv-direct");
      const url = new URL(location.href);
      url.searchParams.delete("watch");
      history.replaceState(null, "", url);
      return;
    }
    // A watch link that was followed (the end card, a shared link): it lands on the article's entry, and
    // Back from the TV should show the article, not start again.
    const url = new URL(location.href);
    url.searchParams.delete("watch");
    url.searchParams.delete("part");
    history.replaceState(null, "", url);
    const t = setTimeout(() => start("link"), direct ? 0 : 700);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Back closes the TV. Without an entry of its own, Back would leave the article as well.
  const hashAtStart = useRef("");
  useEffect(() => {
    // A reload keeps the entry's state, but not its episode (and doesn't start one: see above).
    if (history.state === WATCHING && !page.autoWatch) history.replaceState(null, "");
    const onPop = () => {
      const at = stageRef.current;
      if (history.state === WATCHING) {
        // Forward, onto the entry of an episode that was closed: there is nothing to reopen.
        if (at === "idle") history.replaceState(null, "");
      } else if (location.hash !== hashAtStart.current) {
        // A link to a section of the article, in read-along: not a way out.
      } else if (at === "opening") {
        // The TV can't be closed while it tunes in (its off key is disabled too): keep the entry for later.
        history.pushState(WATCHING, "");
      } else {
        window.dispatchEvent(new Event("wtv-close"));
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  /** The TV is gone by its own key, or by an error: take its history entry with it. */
  function leaveHistory() {
    if (history.state === WATCHING) history.back();
  }

  // W to watch.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable]") || e.metaKey || e.ctrlKey || e.altKey) return;
      if ((e.key === "w" || e.key === "W") && stage === "idle") (featured ? watchFeatured("key") : start("key"));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // Fetch the TV once Wikipedia has landed. If this fails, Watch asks again.
  useEffect(() => {
    if (!page.watchable) return;
    const t = setTimeout(() => void loadEpisode().catch(() => {}), 1500);
    return () => clearTimeout(t);
  }, [page.watchable]);

  // Back to this page from the featured article's (the browser kept it as it was): its keys work again.
  useEffect(() => {
    const back = (e: PageTransitionEvent) => void (e.persisted && setLeaving(false));
    window.addEventListener("pageshow", back);
    return () => window.removeEventListener("pageshow", back);
  }, []);

  function start(source: Source) {
    if (!page.watchable || stage !== "idle") return;
    track("episode_started", { source, vibe });
    unlockAudio();
    closeIntro();
    setToast(null);
    setOnAir(null);
    setEnded(false);
    hashAtStart.current = location.hash;
    // The TV's entry carries the watch link. Opened again (a reload, Back) it shows the article and waits for
    // Watch: see "Arriving with ?watch" above.
    if (history.state !== WATCHING) {
      const url = new URL(location.href);
      url.searchParams.set("watch", "1");
      history.pushState(WATCHING, "", url);
    }
    // Straight to the TV: it tunes in on its own screen, step by step, while the episode is planned.
    setStage("opening");
    const open = async () => {
      setEpisode({ key: Date.now(), jwt: tokenSource() });
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      if (screen.current) await pageIntoScreen(screen.current);
      if (stageRef.current === "opening") setStage("theater");
    };
    // The TV is loaded already, unless Watch was pressed in the page's first moments (or the link opened with it).
    if (Episode) void open();
    else
      loadEpisode().then(open, () => {
        setStage("idle");
        document.body.classList.remove("wtv-direct");
        leaveHistory();
        setToast("The TV could not be loaded. Check your connection and try again.");
      });
  }

  function onMode(next: "theater" | "pip", scrollTo: number | null) {
    track("read_along_toggled", { mode: next === "pip" ? "read_along" : "theater" });
    if (next === "pip") unfreezePage(scrollTo ?? undefined);
    else {
      freezePage();
      hidePageBehind();
    }
    setStage(next);
  }

  async function onClose(scrollTo: number | null) {
    const from = stage;
    setStage("closing");
    leaveHistory();
    if (from !== "pip" && screen.current) await pageOutOfScreen(screen.current, scrollTo ?? undefined);
    else unfreezePage();
    setEpisode(null);
    setOnAir(null);
    setEnded(false);
    setPart(page.part);
    setStage("idle");
    setTimeout(() => document.querySelectorAll(".wtv-airing").forEach((el) => el.classList.remove("wtv-airing", "wtv-airing-head")), 6000);
  }

  function changeVibe(v: Vibe) {
    if (v === vibe) return;
    setVibe(v);
    track("vibe_changed", { vibe: v });
    // Picked on the TV: the episode starts over in the new style. Each style tells the article as
    // its own series, with its own host and parts, so it starts from part 1.
    if (episode) restart(1, "style_changed");
    try {
      localStorage.setItem(VIBE_KEY, v);
    } catch {
      // private mode: the style lasts for this page only
    }
    const url = new URL(location.href);
    if (v === "auto") url.searchParams.delete("vibe");
    else url.searchParams.set("vibe", vibeParam(VIBES[v]));
    history.replaceState(history.state, "", url);
  }

  const live = stage === "theater" || stage === "pip";
  // From Watch until the TV is up, the bar and the Watch keys stay as they were, greyed: nothing in them
  // takes a click (inert), and the TV appears over them.
  const idleBar = stage === "idle" || stage === "opening";
  const busy = stage === "opening" || leaving;

  return (
    <>
      <header className={`wtv-bar wtv-bar-${stage}`}>
        <a className="wtv-bar-logo" href="/" aria-label={`${APP.station} home`}>
          <Mark className="wtv-mark" />
          <span className="wtv-bar-word">{APP.station}</span>
        </a>
        <PoweredBy placement="bar" />

        <div className="wtv-bar-middle">
          {live && ended ? (
            <div className="wtv-bar-status">That&apos;s all, folks</div>
          ) : live && onAir ? (
            <div className="wtv-bar-onair">
              <span className="wtv-rec" /> <b className="wtv-long">LIVE</b>
              <span className="wtv-bar-show">{onAir.show}</span>
              <span className="wtv-bar-ch">Ch {onAir.chapter}/{onAir.total} · {onAir.title}</span>
            </div>
          ) : live && !onAir ? (
            <div className="wtv-bar-status">
              <span className="wtv-spinner" /> Tuning in…
            </div>
          ) : toast ? (
            <div className="wtv-bar-toast" role="alert">{toast}</div>
          ) : (
            <div className={`wtv-bar-tag${access?.busy || spent ? " wtv-bar-note" : ""}`} role={access?.busy || spent ? "status" : undefined}>
              {spent
                ? access?.signIn
                  ? `Today's free episodes are used: sign in with Reactor for ${ACCESS.signedInEpisodes} more`
                  : "Today's free episodes are used: ▶ Watch goes on with a Reactor account"
                : access?.busy
                  ? "Busy right now: an episode may be slow to start"
                  : featured
                ? "Open any article, or watch today's featured one"
                : page.watchable
                  ? "Press ▶ Watch to turn this page into a TV show"
                  : "Open any article, then press ▶ Watch"}
            </div>
          )}
        </div>

        <div className="wtv-bar-actions" inert={busy}>
          {idleBar && (
            <button type="button" className="wtv-help" onClick={() => setIntro(true)} aria-label={`What is ${APP.name}?`} title="What is this?">
              ?
            </button>
          )}
          {idleBar && <RemixButton />}
          {idleBar && (
            <label className="wtv-vibe" title={`Show style: ${VIBES[vibe].label}`}>
              <span className="wtv-sr">Show style</span>
              <span className="wtv-vibe-emoji" aria-hidden="true">{VIBES[vibe].emoji}</span>
              <select value={vibe} onChange={(e) => changeVibe(e.target.value as Vibe)}>
                {(Object.keys(VIBES) as Vibe[]).map((v) => (
                  <option key={v} value={v}>
                    {VIBES[v].emoji} {VIBES[v].label}
                  </option>
                ))}
              </select>
            </label>
          )}
          {idleBar && languagePicker}
          {idleBar && featured ? (
            <button id="wtv-watch-btn" type="button" className="wtv-watch" onClick={() => watchFeatured("button")} disabled={busy} title={`Watch today's featured article: ${featured.title} (W)`}>
              <span className="wtv-watch-icon">▶</span>
              <span className="wtv-long">Watch today&apos;s featured article</span>
              <span className="wtv-short">Watch</span>
            </button>
          ) : idleBar ? (
            <button id="wtv-watch-btn" type="button" className="wtv-watch" onClick={() => start("button")} disabled={busy || !page.watchable} title={page.watchable ? "Watch this article (W)" : "Open an article to watch it"}>
              <span className="wtv-watch-icon">▶</span>
              <span className="wtv-long">{page.watchable ? "Watch this article" : "Pick an article"}</span>
              <span className="wtv-short">{page.watchable ? "Watch" : "—"}</span>
            </button>
          ) : (
            <button type="button" className="wtv-off" onClick={() => window.dispatchEvent(new Event("wtv-close"))} disabled={!live}>
              ⏻<span className="wtv-long"> Turn off</span>
            </button>
          )}
        </div>
      </header>

      <RemixPanel />

      {intro && stage === "idle" && (
        <Intro
          target={
            featured
              ? { label: "Watch today's featured article", title: featured.title }
              : page.watchable
                ? { label: `Watch “${page.title}”`, title: page.title }
                : null
          }
          onWatch={() => (featured ? watchFeatured("intro") : start("intro"))}
          onClose={closeIntro}
        />
      )}

      {titleSlot &&
        idleBar &&
        createPortal(
          <button type="button" className="wtv-title-watch" onClick={() => start("title")} disabled={busy} title="Watch this article as a TV episode (W)">
            ▶ Watch
          </button>,
          titleSlot,
        )}

      {episode && Episode && (
        <Episode
          key={episode.key}
          jwt={episode.jwt}
          page={episodePage}
          onNextPart={nextPart}
          onRetry={(sameToken) => {
            track("episode_retried", { vibe });
            restart(part, "retried", sameToken ? episode.jwt : undefined);
          }}
          languagePicker={languagePicker}
          languageSelect={languageSelect}
          vibe={vibe}
          onVibe={changeVibe}
          audio={tvAudio}
          mode={stage === "idle" ? "closing" : stage}
          onAir={setOnAir}
          onEnded={() => setEnded(true)}
          onMode={onMode}
          onClose={(y) => void onClose(y)}
          screenRef={(el) => (screen.current = el)}
        />
      )}
    </>
  );
}

/** The station mark (src/shared/mark.ts), in the bar's colour. */
function Mark({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox={`0 0 ${MARK_W} ${MARK_H}`} fill="currentColor" aria-hidden="true">
      {MARK_LINES.map((l, i) => (
        <path key={i} transform={`translate(${l.x} ${l.y})`} d={l.d} />
      ))}
    </svg>
  );
}
