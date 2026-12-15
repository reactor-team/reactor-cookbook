import { useRef, useState } from "react";
import { vibeParam } from "../shared/vibe-link";
import { track } from "./analytics";

// Sharing an episode, from the end card. What a friend gets is the link, which
// films the article again for them: the video only exists in this browser (see
// recorder.ts). On a computer the link is copied. On a phone or tablet the
// device's own share sheet opens, with the video attached where the browser can
// hand over a file, so it can go to Messages, Instagram, TikTok and the like.

/** The link that opens this article on WikiTV and starts an episode, in this show style unless it is null. */
export function watchUrl(page: { slug: string; lang: string }, style: { label: string } | null): string {
  const url = new URL(`/wiki/${encodeURI(page.slug).replace(/[?#]/g, encodeURIComponent)}`, location.origin);
  url.searchParams.set("watch", "1");
  if (style) url.searchParams.set("vibe", vibeParam(style));
  if (page.lang !== "en") url.searchParams.set("lang", page.lang);
  return url.toString();
}

/** The words that go with the link in the share sheet. */
const POST = "You can now watch Wikipedia as if it was a TV show, check it out:";

/** Whether this is a touch device with a share sheet: there the end card shares, anywhere else it copies. */
const hasShareSheet = () => typeof navigator.share === "function" && matchMedia("(pointer: coarse)").matches;

/** Whether that share sheet takes the finished video ("mp4" or "webm"). If it does, Share is also how the video is saved. */
export function sharesVideo(extension: "mp4" | "webm"): boolean {
  if (!hasShareSheet() || typeof navigator.canShare !== "function") return false;
  try {
    return navigator.canShare({ files: [new File([], `x.${extension}`, { type: `video/${extension}` })] });
  } catch {
    return false;
  }
}

/** The link to this episode beside its key: Copy link on a computer, Share on a phone. */
export function ShareLink(props: {
  url: string;
  /** The finished recording as a file, when the share sheet takes one (see sharesVideo). */
  video: (() => Promise<File | null>) | null;
}) {
  const [sheet] = useState(hasShareSheet);
  const [copied, setCopied] = useState(false);
  const [busy, setBusy] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  async function copy() {
    try {
      await navigator.clipboard.writeText(props.url);
      track("episode_shared", { method: "copy_link" });
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    } catch {
      // No clipboard here: leave the link selected, ready to copy by hand.
      field.current?.select();
    }
  }

  async function share() {
    setBusy(true);
    try {
      const file = await props.video?.();
      await navigator.share(file ? { files: [file], text: `${POST} ${props.url}` } : { text: POST, url: props.url });
      track("episode_shared", { method: "share_sheet" });
    } catch (e) {
      // Closing the sheet is not a failure. If it never opened, the link is copied instead.
      if (!(e instanceof DOMException && e.name === "AbortError")) await copy();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="wtv-end-link">
      {/* Shown without "https://", so the article's name fits; the key copies the whole link. */}
      <input ref={field} readOnly value={props.url.replace(/^https?:\/\//, "")} aria-label="Link to this episode" onFocus={(e) => e.currentTarget.select()} />
      <button type="button" className="wtv-btn" onClick={() => void (sheet ? share() : copy())} disabled={busy}>
        {copied ? "✓ Copied" : sheet ? "Share" : "Copy link"}
      </button>
      <span className="wtv-sr" role="status">{copied ? "Link copied" : ""}</span>
    </div>
  );
}
