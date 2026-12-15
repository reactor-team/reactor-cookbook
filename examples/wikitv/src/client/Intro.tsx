import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { MakeYourOwn, PoweredBy } from "./PoweredBy";

const SEEN_KEY = "wtv_intro_seen";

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
 * bar, shows a frame of what Watch makes, and explains the trick in three lines.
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
    const measure = () => setSpot(document.getElementById("wtv-watch-btn")?.getBoundingClientRect() ?? null);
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
    <div className="wtv-intro" role="dialog" aria-modal="true" aria-labelledby="wtv-intro-title">
      {spot ? (
        <>
          <div
            className="wtv-intro-spot"
            style={{ left: spot.left - pad, top: spot.top - pad, width: spot.width + pad * 2, height: spot.height + pad * 2 }}
            onClick={props.target ? props.onWatch : undefined}
            aria-hidden="true"
          />
          <div className="wtv-intro-ring" style={{ left: spot.left - pad, top: spot.top - pad, width: spot.width + pad * 2, height: spot.height + pad * 2 }} aria-hidden="true" />
        </>
      ) : (
        <div className="wtv-intro-dim" aria-hidden="true" />
      )}
      <div className="wtv-intro-catch" onClick={props.onClose} aria-hidden="true" />

      <div className="wtv-intro-card" style={spot ? ({ "--wtv-spot-right": `${Math.max(12, window.innerWidth - spot.right)}px` } as React.CSSProperties) : undefined}>
        <div className="wtv-intro-pointer" aria-hidden="true" />
        {/* What Watch makes: a frame from a real episode of the Octopus article, its host holding up the
            article's own picture, with the title and the subtitles as the TV sets them. */}
        <div className="wtv-intro-preview" aria-hidden="true">
          <img src="/intro-preview.jpg" alt="" width={800} height={450} />
          <span className="wtv-preview-live">
            <i /> Live
          </span>
          <span className="wtv-preview-now">
            <span className="wtv-preview-title">Octopus</span>
            <span className="wtv-preview-from">From Wikipedia, the free encyclopedia</span>
          </span>
          <span className="wtv-preview-cc">This just in: eight arms, three hearts, and an alibi for every one.</span>
        </div>

        <div className="wtv-intro-kicker">New channel</div>
        <h2 id="wtv-intro-title" className="wtv-intro-title">
          This is Wikipedia. <em>It's also a TV.</em>
        </h2>
        <ol className="wtv-intro-steps">
          <li><b>Browse</b> any article, exactly like Wikipedia.</li>
          <li><b>Press ▶ Watch</b> up there.</li>
          <li>The page turns into a <b>TV episode</b>, written and filmed by AI live, while you watch. First picture in about 15 seconds.</li>
        </ol>

        <div className="wtv-intro-actions">
          {props.target ? (
            <button ref={primary} type="button" className="wtv-btn wtv-btn-primary wtv-intro-go" onClick={props.onWatch}>
              ▶ {props.target.label}
            </button>
          ) : (
            <a className="wtv-btn wtv-btn-primary wtv-intro-go" href="/wiki/Special:Random?watch=1">🎲 Show me a random article</a>
          )}
          <button type="button" className="wtv-btn wtv-intro-later" onClick={props.onClose}>
            I'll browse first
          </button>
        </div>
        <p className="wtv-intro-fine">🔊 Sound on. Pick a show style with the 🎲 menu. Turn it off any time to get the page back.</p>
        <div className="wtv-intro-credit">
          <PoweredBy placement="intro" />
          <MakeYourOwn placement="intro" />
        </div>
      </div>
    </div>
  );
}
