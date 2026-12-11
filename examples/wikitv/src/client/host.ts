// Keeping the host the same. The video model draws the host from the bible's
// words in every clip, so their face drifts from clip to clip. While the host
// is on screen, this samples frames from the playing video, asks /api/face
// where the host's head is and how clear it is, and keeps the clearest square
// crop. Episode.tsx then sends that crop as a reference picture with every
// later clip that shows the host.

/** How often to grab a frame while the host is on screen. */
const SAMPLE_MS = 1500;
/**
 * The most frames one host is looked for in: about fifteen seconds of them on
 * screen. Every frame is a call to a vision model (two when it passes the first
 * look), so without a limit a host who never faces the camera would be asked
 * about for the whole episode.
 */
const MAX_FRAMES = 10;
/** Clarity scores run from 0 to 3 (see FACE_CLARITY in src/shared/show.ts). */
const CLEAR_ENOUGH = 2;
/** A sharp, front-on face: stop looking. */
const FRONT_ON = 3;
/** Smaller heads, in video pixels, make a blurry reference. */
const SMALLEST_HEAD = 90;
/** A head box much taller than wide is usually a whole body or a mistake. */
const TALLEST_HEAD = 1.8;
/** Room around the head in the crop, as a share of the head's size on each side. */
const MARGIN = 0.3;
/** The crop is resized to this many pixels square. */
const CROP_PIXELS = 768;
/** The frame sent to /api/face is at most this wide (the crop uses the full frame). */
const CHECK_WIDTH = 768;

type Box = { top: number; left: number; bottom: number; right: number };
type Answer = { found: boolean; box?: Box; clarity?: number };
export type HostCrop = { blob: Blob; clarity: number; url: string };

/**
 * A canvas as a base64 JPEG. toBlob() encodes between frames; toDataURL() would
 * hold the page still while it works, every sample, and the picture would stutter.
 */
async function jpegBase64(canvas: HTMLCanvasElement, quality: number): Promise<string> {
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) throw new Error("The frame could not be encoded.");
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1] ?? "");
    reader.onerror = () => reject(reader.error ?? new Error("The frame could not be read."));
    reader.readAsDataURL(blob);
  });
}

async function ask(canvas: HTMLCanvasElement, host: string): Promise<Answer> {
  const scale = Math.min(1, CHECK_WIDTH / canvas.width);
  const small = document.createElement("canvas");
  small.width = Math.round(canvas.width * scale);
  small.height = Math.round(canvas.height * scale);
  small.getContext("2d")!.drawImage(canvas, 0, 0, small.width, small.height);
  const image = await jpegBase64(small, 0.85);
  const res = await fetch("/api/face", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image, host }),
  });
  return res.ok ? ((await res.json()) as Answer) : { found: false };
}

/** A square around the head, with a margin, kept inside the frame. */
function squareAround(box: Box, width: number, height: number) {
  const headW = (box.right - box.left) * width;
  const headH = (box.bottom - box.top) * height;
  const side = Math.min(Math.max(headW, headH) * (1 + 2 * MARGIN), width, height);
  const cx = ((box.left + box.right) / 2) * width;
  const cy = ((box.top + box.bottom) / 2) * height;
  const x = Math.min(Math.max(cx - side / 2, 0), width - side);
  const y = Math.min(Math.max(cy - side / 2, 0), height - side);
  return { x, y, side };
}

export class HostCatcher {
  private timer: number | null = null;
  private checking = false;
  private frames = 0;
  private best: HostCrop | null = null;

  constructor(
    /** The host's description from the plan's bible. */
    private readonly host: string,
    /** Called with each crop that beats the previous best. */
    private readonly onCrop: (crop: HostCrop) => void,
  ) {}

  get clarity(): number {
    return this.best?.clarity ?? 0;
  }

  /** Done once there is a sharp, front-on crop, or MAX_FRAMES have been looked at: then the best crop so far stays. */
  get settled(): boolean {
    return this.clarity >= FRONT_ON || this.frames >= MAX_FRAMES;
  }

  /** Start sampling `video` (the host is on screen). */
  watch(video: HTMLVideoElement) {
    if (this.settled) return;
    this.stop();
    this.timer = window.setInterval(() => void this.sample(video), SAMPLE_MS);
  }

  /** Stop sampling (the host's clip ended). */
  stop() {
    if (this.timer !== null) window.clearInterval(this.timer);
    this.timer = null;
  }

  private async sample(video: HTMLVideoElement) {
    if (this.settled) return this.stop();
    if (this.checking || !video.videoWidth || video.paused) return;
    this.checking = true;
    this.frames += 1;
    try {
      const frame = document.createElement("canvas");
      frame.width = video.videoWidth;
      frame.height = video.videoHeight;
      frame.getContext("2d")!.drawImage(video, 0, 0);

      const found = await ask(frame, this.host);
      if (!found.found || !found.box || (found.clarity ?? 0) < CLEAR_ENOUGH) return;
      if ((found.clarity ?? 0) <= this.clarity) return;
      const headW = (found.box.right - found.box.left) * frame.width;
      const headH = (found.box.bottom - found.box.top) * frame.height;
      if (headH < SMALLEST_HEAD || headH > TALLEST_HEAD * headW) return;

      const { x, y, side } = squareAround(found.box, frame.width, frame.height);
      const crop = document.createElement("canvas");
      crop.width = crop.height = CROP_PIXELS;
      crop.getContext("2d")!.drawImage(frame, x, y, side, side, 0, 0, CROP_PIXELS, CROP_PIXELS);

      // Check the crop itself: the host's head should fill a good part of it,
      // near the middle. This catches a confident but wrong box.
      const check = await ask(crop, this.host);
      if (!check.found || !check.box || (check.clarity ?? 0) < CLEAR_ENOUGH) return;
      const b = check.box;
      const share = (b.right - b.left) * (b.bottom - b.top);
      const cx = (b.left + b.right) / 2;
      const cy = (b.top + b.bottom) / 2;
      if (share < 0.12 || Math.abs(cx - 0.5) > 0.25 || Math.abs(cy - 0.5) > 0.25) return;

      const clarity = Math.min(found.clarity ?? 0, check.clarity ?? 0);
      if (clarity <= this.clarity) return;
      const blob = await new Promise<Blob | null>((resolve) => crop.toBlob(resolve, "image/jpeg", 0.92));
      // Another frame may have won while this one was encoding.
      if (!blob || clarity <= this.clarity) return;
      if (this.best) URL.revokeObjectURL(this.best.url);
      this.best = { blob, clarity, url: URL.createObjectURL(blob) };
      this.onCrop(this.best);
      if (this.settled) this.stop();
    } catch {
      // A failed check just skips this frame.
    } finally {
      this.checking = false;
    }
  }
}
