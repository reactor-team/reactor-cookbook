// The screens the TV shows when no episode can start: today's free episodes are used up
// (and how to go on, with the visitor's own Reactor account), or every GPU is busy.
// See src/worker/access.ts for the rules, and ACCESS in src/shared/config.ts for the numbers.

import { useEffect, useState } from "react";
import { APP, reactorKeysUrl } from "../shared/config";
import { saveKey, type Refusal } from "./access";
import { track } from "./analytics";
import { MakeYourOwn } from "./PoweredBy";

/**
 * Today's free episodes are used up, or the visitor's own key stopped working: ask for a
 * Reactor API key. With one, `onReady` starts the episode again, on the visitor's account.
 */
export function KeyCard({ reason, message, onReady, onBack }: { reason: Exclude<Refusal, "busy">; message: string; onReady: () => void; onBack: () => void }) {
  const [key, setKey] = useState("");
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => track("gate_shown", { reason }), [reason]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (sending || !key.trim()) return;
    setSending(true);
    setProblem(null);
    const wrong = await saveKey(key.trim());
    if (wrong) {
      setSending(false);
      return setProblem(wrong);
    }
    track("key_added", { reason });
    onReady();
  }

  return (
    <div className="wtv-end-card wtv-gate">
      <div className="wtv-end-kicker">{reason === "limit" ? "That was today's free viewing" : "Your Reactor key"}</div>
      <div className="wtv-end-title">{reason === "limit" ? "Keep watching with a Reactor account" : reason === "funds" ? "Your Reactor account needs funds" : "Your Reactor key stopped working"}</div>
      <p>
        {message} {APP.station} films every episode live on a GPU at Reactor.{" "}
        {reason === "limit"
          ? "To keep watching today, make a Reactor account and add its API key here. Your episodes are then filmed, and billed, on your account."
          : reason === "funds"
            ? "Add funds or raise the key's spending limit in your Reactor dashboard, or add another key."
            : "Make a new key in your Reactor dashboard and add it here."}
      </p>
      <ol className="wtv-gate-steps">
        <li>
          <a href={reactorKeysUrl()} target="_blank" rel="noopener" onClick={() => track("reactor_clicked", { placement: "gate" })}>
            Create a Reactor account ↗
          </a>{" "}
          and make an API key under API Keys. Give it a spending limit.
        </li>
        <li>
          <form className="wtv-gate-form" onSubmit={(e) => void submit(e)}>
            <label className="wtv-sr" htmlFor="wtv-gate-key">Reactor API key</label>
            <input id="wtv-gate-key" type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder="rk_…" autoComplete="off" spellCheck={false} required />
            <button type="submit" className="wtv-btn wtv-btn-primary" disabled={sending || !key.trim()}>{sending ? "Checking…" : "▶ Keep watching"}</button>
          </form>
        </li>
      </ol>
      {problem && <p className="wtv-gate-problem" role="alert">{problem}</p>}
      <p className="wtv-gate-small">
        The key goes to this site&apos;s server, which uses it only to start your episodes. It is kept in a cookie in this browser that the page&apos;s scripts cannot read, and you can remove it from the TV&apos;s ☰ menu.
        {reason === "limit" && " Or come back tomorrow: the free episodes start again each day."}
      </p>
      <div className="wtv-end-actions">
        <button type="button" className="wtv-btn" onClick={onBack}>← Back to the article</button>
        <MakeYourOwn placement="gate" />
      </div>
    </div>
  );
}

/** Every GPU is filming for someone else: wait a little, then offer another try. */
export function BusyCard({ wait, onRetry, onBack }: { wait: number; onRetry: () => void; onBack: () => void }) {
  // Asking again at once would be turned away too, and each try counts against the account's sessions per minute.
  const [left, setLeft] = useState(wait);
  useEffect(() => {
    if (left <= 0) return;
    const t = setTimeout(() => setLeft((s) => s - 1), 1000);
    return () => clearTimeout(t);
  }, [left]);
  return (
    <div className="wtv-end-card wtv-gate">
      <div className="wtv-end-kicker">Heavy traffic</div>
      <div className="wtv-end-title">Every camera is busy</div>
      <p>
        {APP.station} films each episode live on a GPU, and right now they are all filming for other viewers. Try again in a moment.
      </p>
      <div className="wtv-end-actions">
        <button type="button" className="wtv-btn wtv-btn-primary" onClick={onRetry} disabled={left > 0}>
          {left > 0 ? `Try again in ${left} s` : "↻ Try again"}
        </button>
        <button type="button" className="wtv-btn" onClick={onBack}>← Back to the article</button>
      </div>
    </div>
  );
}
