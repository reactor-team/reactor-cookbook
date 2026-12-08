import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { MakeYourOwn, PoweredBy } from "./PoweredBy";

const SEEN_KEY = "wv_intro_seen";

export function introSeen(): boolean {
  try {
    return localStorage.getItem(SEEN_KEY) === "1";
  } catch {
    return true;
  }
}

export function markIntroSeen() {
  try {
    localStorage.setItem(SEEN_KEY, "1");
  } catch {
    // private mode: the intro may show again, which is fine
  }
}

/**
 * First-visit welcome. Dims the page, spotlights the real Watch button in the
 * bar, and explains the trick in three lines with a tiny looping demo of it.
 */
export function Intro(props: {
  /** What the primary button will play, e.g. “Octopus” or today's featured article. */
  target: { label: string; title: string } | null;
  onWatch: () => void;
  onClose: () => void;
}) {
  const [spot, setSpot] = useState<DOMRect | null>(null);
  const primary = useRef<HTMLButtonElement>(null);

  // Track the Watch button so the spotlight sits exactly on it.
  useLayoutEffect(() => {
    const measure = () => setSpot(document.getElementById("wv-watch-btn")?.getBoundingClientRect() ?? null);
    measure();
    window.addEventListener("resize", measure);
    const t = setTimeout(measure, 300); // fonts settle
    return () => {
      window.removeEventListener("resize", measure);
      clearTimeout(t);
    };
  }, []);

  useEffect(() => {
    primary.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") props.onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const pad = 6;
  return (
    <div className="wv-intro" role="dialog" aria-modal="true" aria-labelledby="wv-intro-title">
      {spot ? (
        <>
          <div
            className="wv-intro-spot"
            style={{ left: spot.left - pad, top: spot.top - pad, width: spot.width + pad * 2, height: spot.height + pad * 2 }}
            onClick={props.target ? props.onWatch : undefined}
            aria-hidden="true"
          />
          <div className="wv-intro-ring" style={{ left: spot.left - pad, top: spot.top - pad, width: spot.width + pad * 2, height: spot.height + pad * 2 }} aria-hidden="true" />
        </>
      ) : (
        <div className="wv-intro-dim" aria-hidden="true" />
      )}
      <div className="wv-intro-catch" onClick={props.onClose} aria-hidden="true" />

      <div className="wv-intro-card" style={spot ? ({ "--wv-spot-right": `${Math.max(12, window.innerWidth - spot.right)}px` } as React.CSSProperties) : undefined}>
        <div className="wv-intro-pointer" aria-hidden="true" />
        <div className="wv-intro-demo" aria-hidden="true">
          <div className="wv-demo-page">
            <span className="wv-demo-h" />
            <span className="wv-demo-img" />
            <span /><span /><span /><span />
          </div>
          <div className="wv-demo-tv">
            <div className="wv-demo-screen">
              <span className="wv-demo-scene" />
              <span className="wv-demo-cc">“Octopuses have three hearts…”</span>
            </div>
          </div>
        </div>

        <div className="wv-intro-kicker">New channel</div>
        <h2 id="wv-intro-title" className="wv-intro-title">
          This is Wikipedia. <em>It's also a TV.</em>
        </h2>
        <ol className="wv-intro-steps">
          <li><b>Browse</b> any article, exactly like Wikipedia.</li>
          <li><b>Press ▶ Watch</b> up there.</li>
          <li>The page turns into a <b>TV episode</b>, written and filmed by AI live, while you watch. First picture in about 15 seconds.</li>
        </ol>

        <div className="wv-intro-actions">
          {props.target ? (
            <button ref={primary} type="button" className="wv-btn wv-btn-primary wv-intro-go" onClick={props.onWatch}>
              ▶ {props.target.label}
            </button>
          ) : (
            <a className="wv-btn wv-btn-primary wv-intro-go" href="/wiki/Special:Random?watch=1">🎲 Show me a random article</a>
          )}
          <button type="button" className="wv-btn wv-intro-later" onClick={props.onClose}>
            I'll browse first
          </button>
        </div>
        <p className="wv-intro-fine">🔊 Sound on. Pick a show style with the 🎲 menu. Turn it off any time to get the page back.</p>
        <div className="wv-intro-credit">
          <PoweredBy placement="intro" />
          <MakeYourOwn placement="intro" />
        </div>
      </div>
    </div>
  );
}
