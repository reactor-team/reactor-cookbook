import { useEffect, useRef, useState } from "react";
import { APP, agentPrompt, deployUrl, reactorUrl } from "../shared/config";
import { track } from "./analytics";

const OPEN_EVENT = "wtv-remix";

/** Open the Remix panel from anywhere (the bar button, "Make your own" links). */
export function openRemix() {
  window.dispatchEvent(new Event(OPEN_EVENT));
}

/** The small fork-icon button in the bar. */
export function RemixButton() {
  return (
    <button type="button" className="wtv-remix-btn" onClick={openRemix} aria-label={`Make your own ${APP.name}`} title="Make your own">
      <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
        <path fill="currentColor" d="M5 3.25a.75.75 0 1 1-1.5 0 .75.75 0 0 1 1.5 0Zm0 2.122a2.25 2.25 0 1 0-1.5 0v.878A2.25 2.25 0 0 0 5.75 8.5h1.5v2.128a2.251 2.251 0 1 0 1.5 0V8.5h1.5a2.25 2.25 0 0 0 2.25-2.25v-.878a2.25 2.25 0 1 0-1.5 0v.878a.75.75 0 0 1-.75.75h-4.5A.75.75 0 0 1 5 6.25v-.878Zm3.75 7.378a.75.75 0 1 1-1.5 0 .75.75 0 0 1 1.5 0Zm3-8.75a.75.75 0 1 0 0-1.5.75.75 0 0 0 0 1.5Z" />
      </svg>
      <span className="wtv-long">Remix</span>
    </button>
  );
}

/**
 * "Make your own": copy a prompt for a coding agent, deploy a copy to
 * Cloudflare in one click, or read the code. Small, and only on request.
 */
export function RemixPanel() {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState<string | null>(null);
  const first = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const show = () => {
      setOpen(true);
      track("remix_opened");
    };
    window.addEventListener(OPEN_EVENT, show);
    return () => window.removeEventListener(OPEN_EVENT, show);
  }, []);

  useEffect(() => {
    if (!open) return;
    setCopied(false);
    setManual(null);
    first.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  if (!open) return null;

  async function copyPrompt() {
    track("remix_action", { action: "copy_prompt" });
    const text = agentPrompt(location.origin);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
    } catch {
      // No clipboard permission: show the prompt, selected, to copy by hand.
      setManual(text);
    }
  }

  return (
    <>
      <div className="wtv-remix-catch" onClick={() => setOpen(false)} aria-hidden="true" />
      <div className="wtv-remix" role="dialog" aria-modal="true" aria-labelledby="wtv-remix-title">
        <button type="button" className="wtv-remix-close" onClick={() => setOpen(false)} aria-label="Close">✕</button>
        <div className="wtv-intro-kicker">Open source</div>
        <h2 id="wtv-remix-title" className="wtv-remix-title">Make your own {APP.name}</h2>
        <p className="wtv-remix-lede">Turn it into anything: a news channel for your docs, a cooking show for recipes, a trailer for every movie page.</p>

        <button ref={first} type="button" className="wtv-remix-action" onClick={() => void copyPrompt()}>
          <span className="wtv-remix-icon" aria-hidden="true">🤖</span>
          <span>
            <b>{copied ? "Copied! Paste it into your agent" : "Copy a prompt for your coding agent"}</b>
            <small>Claude Code, Cursor, Codex… It copies the code, sets it up and deploys it with you.</small>
          </span>
        </button>
        {manual && (
          <textarea
            className="wtv-remix-manual"
            readOnly
            value={manual}
            rows={7}
            ref={(el) => el?.select()}
            aria-label="Prompt for your coding agent"
          />
        )}
        <a className="wtv-remix-action" href={deployUrl()} target="_blank" rel="noopener" onClick={() => track("remix_action", { action: "deploy" })}>
          <span className="wtv-remix-icon" aria-hidden="true">☁️</span>
          <span>
            <b>Deploy to Cloudflare</b>
            <small>One click: copies the code into your GitHub and deploys it. You need a Reactor API key.</small>
          </span>
        </a>
        <a className="wtv-remix-action" href={APP.sourceUrl} target="_blank" rel="noopener" onClick={() => track("remix_action", { action: "view_code" })}>
          <span className="wtv-remix-icon" aria-hidden="true">⌥</span>
          <span>
            <b>View the code on GitHub</b>
            <small>Apache-2.0, in the Reactor Cookbook. Start with README.md and AGENTS.md.</small>
          </span>
        </a>
        <p className="wtv-remix-fine">
          Real-time video by{" "}
          <a href={reactorUrl("remix")} target="_blank" rel="noopener" onClick={() => track("reactor_clicked", { placement: "remix" })}>Reactor</a>. Get an API key there to run your own.
        </p>
        <p className="wtv-remix-fine wtv-remix-credits">
          Made by{" "}
          {APP.credits.map((c, i) => (
            <span key={c.url}>
              {i > 0 && (i === APP.credits.length - 1 ? " and " : ", ")}
              <a href={c.url} target="_blank" rel="noopener">{c.name}</a>
            </span>
          ))}
          .
        </p>
      </div>
    </>
  );
}
