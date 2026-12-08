// "Powered by Reactor": the credit and the way back to Reactor, used in the bar,
// on the TV, in the guide, the welcome card and the end card.

export const SOURCE_URL = "https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikivideo";

export function reactorUrl(placement: string): string {
  return `https://reactor.inc/?utm_source=wikivideo&utm_medium=app&utm_campaign=powered_by&utm_content=${placement}`;
}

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
    <a className={`wv-fork wv-fork-${placement}`} href={SOURCE_URL} target="_blank" rel="noopener">
      Make your own ↗
    </a>
  );
}
