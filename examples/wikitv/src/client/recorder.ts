// Saving an episode. The video model streams the episode live and keeps no
// file, so the browser records what plays: every new frame is drawn onto a
// canvas with the WikiTV bug in the corner, and MediaRecorder encodes that
// canvas and the audio track while they play. The file is ready the moment the
// episode ends: nothing is uploaded, and nothing is encoded twice.
//
// The recorder is paused while the TV waits for a late reel, so the file has
// no frozen gaps. Only the captions and lower thirds stay out: they are page
// elements on top of the video, not part of it.
//
// The file can only be had once recording stops: Chrome's MP4 writer keeps
// everything until then, so a file asked for mid-episode would be empty.
//
// The canvas takes the video's size once and keeps it. An MP4 describes its
// picture size once, at the top, so a canvas that changed size mid-recording
// would make every frame after the change undecodable.

const TYPES = ["video/mp4;codecs=avc1,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"];

/** How far into the episode the picture for a shared link is taken: past the opening fade. */
const POSTER_AFTER_MS = 6000;

const PAPER = "#f7f2e8";
const SCREEN = "#0c0e0d";
const INK = "#171412";
const ACCENT = "#e8472c";
const SERIF = 'Georgia, "Times New Roman", serif';

// Chrome and Edge can read a video track frame by frame on the page. Unlike
// frame callbacks, that keeps going at full rate in a background tab.
type TrackProcessor = new (init: { track: MediaStreamTrack }) => { readable: ReadableStream<VideoFrame> };
const Processor = (globalThis as { MediaStreamTrackProcessor?: TrackProcessor }).MediaStreamTrackProcessor;

type FrameVideo = HTMLVideoElement & { requestVideoFrameCallback?: (cb: () => void) => number; cancelVideoFrameCallback?: (id: number) => void };

export class EpisodeRecorder {
  /** Whether this browser can record a canvas to a file. */
  static supported(): boolean {
    return typeof MediaRecorder !== "undefined" && "captureStream" in HTMLCanvasElement.prototype && TYPES.some((t) => MediaRecorder.isTypeSupported(t));
  }

  /** Start recording once the video knows its size. */
  static async start(video: HTMLVideoElement, audio: MediaStreamTrack | null): Promise<EpisodeRecorder> {
    if (!video.videoWidth) await new Promise((resolve) => video.addEventListener("resize", resolve, { once: true }));
    return new EpisodeRecorder(video, audio);
  }

  /** "mp4" where the browser can write it (Chrome, Safari), otherwise "webm". */
  readonly extension: "mp4" | "webm";
  private readonly type: string;
  private readonly canvas = document.createElement("canvas");
  private readonly ctx = this.canvas.getContext("2d")!;
  private readonly recorder: MediaRecorder;
  private readonly audio: MediaStreamTrack | null;
  private readonly chunks: Blob[] = [];
  private readonly bug: HTMLCanvasElement;
  private frame = 0;
  private running = true;
  private reader: ReadableStreamDefaultReader<VideoFrame> | null = null;
  private source: MediaStreamTrack | null = null;
  private posterData: string | null = null;
  private posterTimer = 0;

  private constructor(
    private readonly video: FrameVideo,
    audio: MediaStreamTrack | null,
  ) {
    this.canvas.width = video.videoWidth;
    this.canvas.height = video.videoHeight;
    this.bug = drawBug(this.canvas.height);
    this.type = TYPES.find((t) => MediaRecorder.isTypeSupported(t))!;
    this.extension = this.type.startsWith("video/mp4") ? "mp4" : "webm";
    this.draw();
    // A clone, so the recorder never stops the track the TV plays.
    this.audio = audio?.clone() ?? null;
    const stream = this.canvas.captureStream(30);
    if (this.audio) stream.addTrack(this.audio);
    this.recorder = new MediaRecorder(stream, { mimeType: this.type, videoBitsPerSecond: 6_000_000 });
    this.recorder.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.recorder.start(1000);
    this.follow();
    // A frame from early in the episode, for the picture a shared link shows.
    this.posterTimer = window.setTimeout(() => (this.posterData = this.snapshot()), POSTER_AFTER_MS);
  }

  /** The picture size, which the file keeps for its whole length. */
  get size(): { width: number; height: number } {
    return { width: this.canvas.width, height: this.canvas.height };
  }

  /** A still from the episode as a JPEG data: URL: the early frame if there was one, else the latest. */
  poster(): string | null {
    return this.posterData ?? this.snapshot();
  }

  /** The frame on the canvas now, at most 1280 px wide. Null if the browser won't make one. */
  private snapshot(): string | null {
    const { width, height } = this.canvas;
    if (!width) return null;
    const scale = Math.min(1, 1280 / width);
    const still = document.createElement("canvas");
    still.width = Math.round(width * scale);
    still.height = Math.round(height * scale);
    still.getContext("2d")!.drawImage(this.canvas, 0, 0, still.width, still.height);
    try {
      const url = still.toDataURL("image/jpeg", 0.82);
      return url.startsWith("data:image/jpeg") ? url : null;
    } catch {
      return null;
    }
  }

  /** Read the video's current track, or fall back to frame callbacks. */
  private follow() {
    const track = this.video.srcObject instanceof MediaStream ? this.video.srcObject.getVideoTracks()[0] : undefined;
    if (track && track.readyState === "live" && Processor) void this.pump(track);
    else this.loop();
  }

  /** Stop recording while nothing new is on screen. */
  pause() {
    if (this.recorder.state === "recording") this.recorder.pause();
  }

  resume() {
    if (this.recorder.state === "paused") this.recorder.resume();
  }

  /** The recording as one file. Stops recording first if it hasn't stopped. */
  async file(): Promise<Blob | null> {
    await this.finish();
    return this.chunks.length ? new Blob(this.chunks, { type: this.type.split(";")[0] }) : null;
  }

  /** The episode is over: stop recording and keep the file for downloading. */
  async finish() {
    this.stopDrawing();
    if (this.recorder.state === "inactive") return;
    await new Promise((resolve) => {
      this.recorder.addEventListener("stop", resolve, { once: true });
      this.recorder.stop();
    });
    this.release();
  }

  /** The episode is gone: drop everything. */
  dispose() {
    this.stopDrawing();
    if (this.recorder.state !== "inactive") this.recorder.stop();
    this.release();
    this.chunks.length = 0;
  }

  private release() {
    this.audio?.stop();
    this.recorder.stream.getTracks().forEach((t) => t.stop());
  }

  private stopDrawing() {
    this.running = false;
    clearTimeout(this.posterTimer);
    void this.reader?.cancel().catch(() => {});
    this.source?.stop();
    if (this.video.cancelVideoFrameCallback) this.video.cancelVideoFrameCallback(this.frame);
    else cancelAnimationFrame(this.frame);
  }

  /** Draw every frame of the track as it arrives. If the track ends mid-episode, follow whatever the video plays now. */
  private async pump(track: MediaStreamTrack) {
    this.source = track.clone();
    this.reader = new Processor!({ track: this.source }).readable.getReader();
    while (this.running) {
      const { value: frame, done } = await this.reader.read().catch(() => ({ value: undefined, done: true as const }));
      if (done || !frame) break;
      this.draw(frame);
      frame.close();
    }
    this.source.stop();
    if (this.running) this.follow();
  }

  /** Elsewhere: draw once per new video frame where the browser says when one arrives, else once per screen refresh. */
  private loop() {
    if (!this.running) return;
    const next = () => {
      this.draw();
      this.loop();
    };
    this.frame = this.video.requestVideoFrameCallback ? this.video.requestVideoFrameCallback(next) : requestAnimationFrame(next);
  }

  private draw(frame?: VideoFrame) {
    const v = this.video;
    const { width: w, height: h } = this.canvas;
    const ctx = this.ctx;
    if (frame) ctx.drawImage(frame, 0, 0, w, h);
    else if (v.readyState >= 2) ctx.drawImage(v, 0, 0, w, h);
    else {
      ctx.fillStyle = SCREEN;
      ctx.fillRect(0, 0, w, h);
    }
    // A station bug, bottom right: present, never loud.
    const margin = Math.round(h * 0.035);
    ctx.globalAlpha = 0.9;
    ctx.drawImage(this.bug, w - this.bug.width - margin, h - this.bug.height - margin);
    ctx.globalAlpha = 1;
  }
}

/** The WikiTV bug, drawn once for a frame of the given height: the little TV, the name, and the site. */
function drawBug(frameHeight: number): HTMLCanvasElement {
  const u = frameHeight / 100;
  const site = location.hostname.replace(/^www\./, "");
  const nameSize = 4.4 * u;
  const siteSize = 2.1 * u;
  const lineGap = 0.7 * u;
  const logoH = 6.2 * u;
  const scale = logoH / 44;
  const logoW = 48 * scale;
  const gap = 1.3 * u;
  const pad = 1.6 * u; // room for the shadow

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  const nameFont = `400 ${nameSize}px ${SERIF}`;
  const tvFont = `italic 400 ${nameSize}px ${SERIF}`;
  const siteFont = `500 ${siteSize}px ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif`;
  ctx.font = nameFont;
  const wikiW = ctx.measureText("Wiki").width;
  ctx.font = tvFont;
  const tvW = ctx.measureText("TV").width;
  ctx.font = siteFont;
  const siteW = ctx.measureText(site).width;
  const textW = Math.max(wikiW + tvW, siteW);
  const textH = nameSize * 0.82 + lineGap + siteSize * 0.75;
  const height = Math.max(logoH, textH);
  canvas.width = Math.ceil(pad * 2 + logoW + gap + textW);
  canvas.height = Math.ceil(pad * 2 + height);

  ctx.shadowColor = "rgba(0,0,0,.5)";
  ctx.shadowBlur = 1.2 * u;
  ctx.shadowOffsetY = 0.2 * u;

  // The TV, the same drawing as the logo (48×44 units).
  ctx.save();
  ctx.translate(pad, pad + (height - logoH) / 2);
  ctx.scale(scale, scale);
  ctx.strokeStyle = PAPER;
  ctx.lineWidth = 2.5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(14, 3);
  ctx.lineTo(24, 11);
  ctx.lineTo(34, 3);
  ctx.stroke();
  ctx.fillStyle = PAPER;
  ctx.beginPath();
  ctx.roundRect(2, 10, 44, 31, 7);
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.fillStyle = SCREEN;
  ctx.beginPath();
  ctx.roundRect(6, 14, 30, 23, 4);
  ctx.fill();
  ctx.fillStyle = PAPER;
  ctx.font = `700 17px ${SERIF}`;
  ctx.textAlign = "center";
  ctx.fillText("W", 21, 31.5);
  ctx.fillStyle = ACCENT;
  ctx.beginPath();
  ctx.arc(41, 19, 2.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = INK;
  ctx.beginPath();
  ctx.arc(41, 27, 2.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // The name, then the site under it.
  const x = pad + logoW + gap;
  const top = pad + (height - textH) / 2;
  const baseline = top + nameSize * 0.82;
  ctx.textAlign = "left";
  ctx.fillStyle = "#fff";
  ctx.font = nameFont;
  ctx.fillText("Wiki", x, baseline);
  ctx.fillStyle = ACCENT;
  ctx.font = tvFont;
  ctx.fillText("TV", x + wikiW, baseline);
  ctx.fillStyle = "rgba(255,255,255,.8)";
  ctx.font = siteFont;
  ctx.fillText(site, x, baseline + lineGap + siteSize * 0.75);
  return canvas;
}
