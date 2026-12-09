import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { APP } from "../shared/config";

// Sharing an episode. The video only exists in this browser (see recorder.ts),
// and a post can't carry a file from a web link, so there are two ways out:
//
//  - The device's own share sheet, with the video file attached. Phones, and
//    Safari and Chrome on desktop, can hand a file to Messages, Instagram,
//    TikTok, WhatsApp and the like.
//  - A post on a network, which carries a link to the article (whoever opens it
//    gets a fresh episode). Because the video can't go with it, posting also
//    saves the video to the device, once, so it is there to attach and isn't
//    lost when the tab is closed.

export type ShareInfo = {
  /** The episode's show name, e.g. "The Emu War: Live at Five". */
  show: string;
  /** The article's title. */
  title: string;
  /** The link a friend can open to watch the article themselves. */
  url: string;
  /** "mp4" or "webm": decides whether the device can share the file. */
  extension: "mp4" | "webm";
  /** A serious topic: the episode was played straight, so the post is too. */
  serious: boolean;
};

/** The link that opens this article on WikiTV and starts an episode. */
export function watchUrl(page: { slug: string; lang: string }, vibe: string): string {
  const url = new URL(`/wiki/${encodeURI(page.slug).replace(/[?#]/g, encodeURIComponent)}`, location.origin);
  url.searchParams.set("watch", "1");
  if (vibe !== "auto") url.searchParams.set("vibe", vibe);
  if (page.lang !== "en") url.searchParams.set("lang", page.lang);
  return url.toString();
}

/** The post's words: what it says, then the ask that leads into the link. */
function caption(info: ShareInfo): { line: string; ask: string } {
  return info.serious
    ? { line: `“${info.show}”: a documentary on Wikipedia's ${info.title} article, filmed live by AI on ${APP.name}.`, ask: "Watch one yourself:" }
    : { line: `I turned Wikipedia's ${info.title} article into a TV show: “${info.show}”. Filmed live by AI on ${APP.name}.`, ask: "Try it yourself:" };
}

const mimeOf = (extension: ShareInfo["extension"]) => (extension === "mp4" ? "video/mp4" : "video/webm");

/** Whether this browser can hand the finished video to a share sheet. */
function canShareFile(extension: ShareInfo["extension"]): boolean {
  if (typeof navigator.share !== "function" || typeof navigator.canShare !== "function") return false;
  try {
    return navigator.canShare({ files: [new File([], `x.${extension}`, { type: mimeOf(extension) })] });
  } catch {
    return false;
  }
}

type Post = { line: string; text: string };
const NETWORKS: { name: string; href: (post: Post, url: string) => string }[] = [
  { name: "X", href: (p, u) => `https://twitter.com/intent/tweet?text=${encodeURIComponent(p.text)}&url=${encodeURIComponent(u)}` },
  { name: "Bluesky", href: (p, u) => `https://bsky.app/intent/compose?text=${encodeURIComponent(`${p.text} ${u}`)}` },
  { name: "Reddit", href: (p, u) => `https://www.reddit.com/submit?url=${encodeURIComponent(u)}&title=${encodeURIComponent(p.line)}` },
  { name: "WhatsApp", href: (p, u) => `https://wa.me/?text=${encodeURIComponent(`${p.text} ${u}`)}` },
  // These two take a link and nothing else: the person writes the post.
  { name: "LinkedIn", href: (_p, u) => `https://www.linkedin.com/sharing/share-offsite/?url=${encodeURIComponent(u)}` },
  { name: "Facebook", href: (_p, u) => `https://www.facebook.com/sharer/sharer.php?u=${encodeURIComponent(u)}` },
];

/**
 * The share panel: the video through the device's share sheet where it can,
 * and posts that save the video as they open.
 */
export function SharePanel(props: {
  info: ShareInfo;
  /** The finished recording as a file (the recorder has stopped by now). */
  file: () => Promise<File | null>;
  /** Save the recording to the device. True if it was saved. */
  onDownload: () => Promise<boolean>;
  onClose: () => void;
}) {
  const { info, onClose } = props;
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState(false);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  // Posting saves the video once; later posts reuse the file.
  const [saved, setSaved] = useState<"no" | "saving" | "yes" | "failed">("no");
  const first = useRef<HTMLElement | null>(null);
  const [native] = useState(() => canShareFile(info.extension));
  const { line, ask } = caption(info);
  const post: Post = { line, text: `${line} ${ask}` };

  useEffect(() => {
    first.current?.focus({ preventScroll: true });
    // Capture phase, so Esc closes only this panel and not the TV under it.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopImmediatePropagation();
      onClose();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  async function shareVideo() {
    if (busy) return;
    setBusy(true);
    setNote(null);
    try {
      const file = await props.file();
      if (!file) return setNote("The recording isn't available.");
      await navigator.share({ files: [file], text: `${post.text} ${info.url}` });
      onClose();
    } catch (e) {
      // Closing the share sheet is not a failure.
      if (!(e instanceof DOMException && e.name === "AbortError")) setNote("Your device wouldn't open its share sheet. Post below instead.");
    } finally {
      setBusy(false);
    }
  }

  /** A post is opening: save the video alongside it, the first time only. */
  async function save() {
    if (saved === "saving" || saved === "yes") return;
    setSaved("saving");
    setSaved((await props.onDownload().catch(() => false)) ? "yes" : "failed");
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(info.url);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    } catch {
      setManual(true);
    }
  }

  return createPortal(
    <>
      <div className="wtv-remix-catch" onClick={onClose} aria-hidden="true" />
      <div className="wtv-remix wtv-share" role="dialog" aria-modal="true" aria-labelledby="wtv-share-title">
        <button type="button" className="wtv-remix-close" onClick={onClose} aria-label="Close">✕</button>
        <div className="wtv-intro-kicker">Share</div>
        <h2 id="wtv-share-title" className="wtv-remix-title">{info.show}</h2>
        <p className="wtv-remix-lede">Your episode of {info.title}.</p>

        {native && (
          <button ref={(el) => void (first.current = el)} type="button" className="wtv-remix-action" onClick={() => void shareVideo()} disabled={busy}>
            <span className="wtv-remix-icon" aria-hidden="true">📤</span>
            <span>
              <b>{busy ? "Opening…" : "Share the video"}</b>
              <small>Opens your device's share sheet with the video attached: Messages, Instagram, TikTok…</small>
            </span>
          </button>
        )}
        {note && <p className="wtv-share-note" role="status">{note}</p>}

        <div className="wtv-share-label">Post about it</div>
        <div className="wtv-share-grid">
          {NETWORKS.map((n, i) => (
            <a key={n.name} ref={!native && i === 0 ? (el) => void (first.current = el) : undefined} className="wtv-btn" href={n.href(post, info.url)} target="_blank" rel="noopener noreferrer" onClick={() => void save()}>
              {n.name}
            </a>
          ))}
        </div>
        {saved === "yes" ? (
          <p className="wtv-share-ok" role="status">✓ Video saved to your device. Attach it to your post.</p>
        ) : saved === "failed" ? (
          <p className="wtv-share-note" role="status">The video didn't save.{" "}
            <button type="button" className="wtv-fork" onClick={() => { setSaved("no"); void save(); }}>Try again</button>
          </p>
        ) : (
          <p className="wtv-remix-fine wtv-share-hint">Posting also saves the video to your device, so you can attach it.</p>
        )}

        <button type="button" className="wtv-remix-action wtv-share-copy" onClick={() => void copyLink()}>
          <span className="wtv-remix-icon" aria-hidden="true">🔗</span>
          <span>
            <b>{copied ? "Link copied" : "Copy the link"}</b>
            <small>Anyone who opens it gets this article as a new episode.</small>
          </span>
        </button>
        {manual && <textarea className="wtv-remix-manual" readOnly value={info.url} rows={2} ref={(el) => el?.select()} aria-label="Link to this episode" />}
        <p className="wtv-remix-fine">
          Just want the file?{" "}
          <button type="button" className="wtv-fork" onClick={() => void props.onDownload()}>Download the video</button>
        </p>
      </div>
    </>,
    document.body,
  );
}
