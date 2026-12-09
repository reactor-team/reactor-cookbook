// "Powered by Reactor": the credit and the way back to Reactor, used in the bar,
// on the TV, in the guide, the welcome card and the end card.

import { reactorUrl } from "../shared/config";
import { track } from "./analytics";
import { openRemix } from "./Remix";

export function PoweredBy({ placement, label = "powered by" }: { placement: string; label?: string | null }) {
  return (
    <a className={`wtv-powered wtv-powered-${placement}`} href={reactorUrl(placement)} target="_blank" rel="noopener" title="Real-time video by Reactor" onClick={() => track("reactor_clicked", { placement })}>
      {label && <span className="wtv-powered-label">{label}</span>}
      <img className="wtv-r-symbol" src="/brand/reactor-symbol.svg" alt="" width={18} height={13} />
      <span className="wtv-r-word" role="img" aria-label="Reactor" />
    </a>
  );
}

/** The wordmark alone, as the TV's manufacturer badge. */
export function ReactorBadge() {
  return (
    <a className="wtv-tv-badge" href={reactorUrl("tv")} target="_blank" rel="noopener" title="Real-time video by Reactor" onClick={() => track("reactor_clicked", { placement: "tv" })}>
      <span className="wtv-r-word" role="img" aria-label="Reactor" />
      <span className="wtv-tv-badge-go" aria-hidden="true">↗</span>
    </a>
  );
}

export function MakeYourOwn({ placement }: { placement: string }) {
  return (
    <button type="button" className={`wtv-fork wtv-fork-${placement}`} onClick={openRemix}>
      Make your own ↗
    </button>
  );
}
