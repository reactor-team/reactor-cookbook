import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { APP } from "../shared/config";
import { hostEpisode, type EpisodeUpload } from "./hosting";

// Sharing an episode. The video only exists in this browser (see recorder.ts),
// so there are three ways out:
//
//  - The device's own share sheet, with the video file attached. Phones, and
//    Safari and Chrome on desktop, can hand a file to Messages, Instagram,
//    TikTok, WhatsApp and the like. Nothing is uploaded.
//  - A link that plays the video. A post's preview is built from the page its
//    link opens, so this needs the video at a public address: if the person
//    chooses, the browser uploads it (hosting.ts, src/worker/share.ts) and the
//    links below point at its page instead of at the article.
//  - A link to the article that starts a fresh episode for whoever opens it.
//    Web share links can carry text and a link but never a file.

export type ShareInfo = {
  /** The episode's show name, e.g. "The Emu War: Live at Five". */
  show: string;
  /** The article's title. */
  title: string;
  /** The link a friend can open to watch the article themselves. */
  url: string;
  /** "mp4" or "webm": decides whether the device can share the file. */
  extension: "mp4" | "webm";
};

/** The link that opens this article on WikiTV and starts an episode. */
export function watchUrl(page: { slug: string; lang: string }, vibe: string): string {
  const url = new URL(`/wiki/${encodeURI(page.slug).replace(/[?#]/g, encodeURIComponent)}`, location.origin);
  url.searchParams.set("watch", "1");
  if (vibe !== "auto") url.searchParams.set("vibe", vibe);
  if (page.lang !== "en") url.searchParams.set("lang", page.lang);
  return url.toString();
}

/** The post's words. They end where the link goes, so the caller adds it. */
function caption(info: ShareInfo, hosted: boolean): string {
  return `I just watched “${info.show}”: Wikipedia's ${info.title} article, filmed live as a TV episode by AI on ${APP.name}. ${hosted ? "Watch it:" : "Make yours:"}`;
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

const NETWORKS: { name: string; href: (text: string, url: string) => string }[] = [
  { name: "X", href: (t, u) => `https://twitter.com/intent/tweet?text=${encodeURIComponent(t)}&url=${encodeURIComponent(u)}` },
  { name: "Bluesky", href: (t, u) => `https://bsky.app/intent/compose?text=${encodeURIComponent(`${t} ${u}`)}` },
  { name: "Reddit", href: (t, u) => `https://www.reddit.com/submit?url=${encodeURIComponent(u)}&title=${encodeURIComponent(t.replace(/ (Make yours|Watch it):$/, ""))}` },
  { name: "WhatsApp", href: (t, u) => `https://wa.me/?text=${encodeURIComponent(`${t} ${u}`)}` },
  { name: "LinkedIn", href: (_t, u) => `https://www.linkedin.com/sharing/share-offsite/?url=${encodeURIComponent(u)}` },
  { name: "Facebook", href: (_t, u) => `https://www.facebook.com/sharer/sharer.php?u=${encodeURIComponent(u)}` },
];

/**
 * The share panel: the video through the device's share sheet where it can,
 * a download to attach by hand where it can't, and links for the networks.
 */
export function SharePanel(props: {
  info: ShareInfo;
  /** The finished recording as a file (the recorder has stopped by now). */
  file: () => Promise<File | null>;
  /** Everything the server needs to host the recording, or null if there isn't one. */
  upload: () => Promise<EpisodeUpload | null>;
  /** Save the recording to the device. */
  onDownload: () => Promise<void> | void;
  onClose: () => void;
}) {
  const { info, onClose } = props;
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState(false);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const first = useRef<HTMLButtonElement>(null);
  const [native] = useState(() => canShareFile(info.extension));
  // The video on the site, for a link that previews as a video.
  const [hosting, setHosting] = useState<{ phase: "idle" } | { phase: "uploading"; done: number } | { phase: "done"; url: string } | { phase: "error"; message: string }>({ phase: "idle" });
  const link = hosting.phase === "done" ? hosting.url : info.url;
  const text = caption(info, hosting.phase === "done");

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
      if (!file) return setNote("The recording isn't available. Try Download.");
      await navigator.share({ files: [file], text: `${text} ${link}` });
      onClose();
    } catch (e) {
      // Closing the share sheet is not a failure.
      if (!(e instanceof DOMException && e.name === "AbortError")) setNote("Your device wouldn't open its share sheet. Download the video and attach it instead.");
    } finally {
      setBusy(false);
    }
  }

  async function putOnSite() {
    if (hosting.phase === "uploading") return;
    setHosting({ phase: "uploading", done: 0 });
    try {
      const up = await props.upload();
      if (!up) throw new Error("The recording isn't available.");
      const { url } = await hostEpisode(up, (done) => setHosting({ phase: "uploading", done }));
      setHosting({ phase: "done", url });
    } catch (e) {
      setHosting({ phase: "error", message: e instanceof Error && e.message ? e.message : "The upload failed." });
    }
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(link);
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
        <p className="wtv-remix-lede">Your episode of {info.title}. It lives on this device, so the video goes out from here.</p>

        {native ? (
          <button ref={first} type="button" className="wtv-remix-action" onClick={() => void shareVideo()} disabled={busy}>
            <span className="wtv-remix-icon" aria-hidden="true">📤</span>
            <span>
              <b>{busy ? "Opening…" : "Share the video"}</b>
              <small>Opens your device's share sheet with the video attached: Messages, Instagram, TikTok, WhatsApp…</small>
            </span>
          </button>
        ) : (
          <button ref={first} type="button" className="wtv-remix-action" onClick={() => void props.onDownload()}>
            <span className="wtv-remix-icon" aria-hidden="true">⬇</span>
            <span>
              <b>Download the video</b>
              <small>Then attach it to your post. The WikiTV mark is already on it.</small>
            </span>
          </button>
        )}
        {note && <p className="wtv-share-note" role="status">{note}</p>}

        <div className="wtv-share-label">Post a link</div>
        {hosting.phase === "done" ? (
          <p className="wtv-share-ok" role="status">✓ Your video is on the link. Posts show it where the site can.</p>
        ) : (
          <button type="button" className="wtv-remix-action" onClick={() => void putOnSite()} disabled={hosting.phase === "uploading"}>
            <span className="wtv-remix-icon" aria-hidden="true">🎞️</span>
            <span>
              <b>
                {hosting.phase === "uploading"
                  ? `Uploading… ${Math.round(hosting.done * 100)}%`
                  : hosting.phase === "error"
                    ? "Try the upload again"
                    : "Put the video on the link"}
              </b>
              <small>
                {hosting.phase === "error"
                  ? hosting.message
                  : "Uploads it, so the link previews as your video. Anyone with the link can watch it for 30 days."}
              </small>
              {hosting.phase === "uploading" && <progress className="wtv-share-bar" max={1} value={hosting.done} aria-label="Upload progress" />}
            </span>
          </button>
        )}
        <div className="wtv-share-grid">
          {NETWORKS.map((n) => (
            <a key={n.name} className="wtv-btn" href={n.href(text, link)} target="_blank" rel="noopener noreferrer">{n.name}</a>
          ))}
        </div>
        <button type="button" className="wtv-remix-action wtv-share-copy" onClick={() => void copyLink()}>
          <span className="wtv-remix-icon" aria-hidden="true">🔗</span>
          <span>
            <b>{copied ? "Link copied" : "Copy the link"}</b>
            <small>{hosting.phase === "done" ? "Opens a page with your video." : "Anyone who opens it gets this article as a new episode."}</small>
          </span>
        </button>
        {manual && <textarea className="wtv-remix-manual" readOnly value={link} rows={2} ref={(el) => el?.select()} aria-label="Link to this episode" />}
        {native && hosting.phase !== "done" && (
          <p className="wtv-remix-fine">
            Posting to a site from your computer?{" "}
            <button type="button" className="wtv-fork" onClick={() => void props.onDownload()}>Download the video</button> and attach it.
          </p>
        )}
        {!native && hosting.phase !== "done" && <p className="wtv-remix-fine">Without the video on the link, posts carry a link to the article. Add the file you just downloaded to them.</p>}
      </div>
    </>,
    document.body,
  );
}
