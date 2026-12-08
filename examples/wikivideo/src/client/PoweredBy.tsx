// "Powered by Reactor": the credit and the way back to Reactor, used in the bar,
// on the TV, in the guide, the welcome card and the end card.

import { reactorUrl } from "../shared/config";
import { openRemix } from "./Remix";

export function PoweredBy({ placement, label = "powered by" }: { placement: string; label?: string | null }) {
  return (
    <a className={`wv-powered wv-powered-${placement}`} href={reactorUrl(placement)} target="_blank" rel="noopener" title="Real-time video by Reactor">
      {label && <span className="wv-powered-label">{label}</span>}
      <img className="wv-r-symbol" src="/brand/reactor-symbol.svg" alt="" width={18} height={13} />
      <span className="wv-r-word" role="img" aria-label="Reactor" />
    </a>
  );
}

/** The wordmark alone, as the TV's manufacturer badge. */
export function ReactorBadge() {
  return (
    <a className="wv-tv-badge" href={reactorUrl("tv")} target="_blank" rel="noopener" title="Real-time video by Reactor">
      <span className="wv-r-word" role="img" aria-label="Reactor" />
    </a>
  );
}

export function MakeYourOwn({ placement }: { placement: string }) {
  return (
    <button type="button" className={`wv-fork wv-fork-${placement}`} onClick={openRemix}>
      Make your own ↗
    </button>
  );
}
