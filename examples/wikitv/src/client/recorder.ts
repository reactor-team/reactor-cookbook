// Saving an episode. The video model streams the episode live and keeps no
// file, so the browser records what plays: every new frame is drawn onto a
// canvas with the station bug in the corner, and MediaRecorder encodes that
// canvas and the audio track while they play. The file is ready the moment the
// episode ends: nothing is uploaded, and nothing is encoded twice.
//
// The file keeps the article's credit in the bottom left corner (creditLine() in
// src/shared/credit.ts): the episode is adapted from a CC BY-SA article, and a
// shared file has no page around it to say so.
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

import { APP } from "../shared/config";
import { MARK_H, MARK_LINES, MARK_W } from "../shared/mark";

const TYPES = ["video/mp4;codecs=avc1,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"];

const SCREEN = "#030F1B";
const FACE = '"Linux Libertine", Georgia, Times, serif';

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

  /** Start recording once the video knows its size. `credit` is the line in the corner (creditLine()). */
  static async start(video: HTMLVideoElement, audio: MediaStreamTrack | null, credit: string): Promise<EpisodeRecorder> {
    if (!video.videoWidth) await new Promise((resolve) => video.addEventListener("resize", resolve, { once: true }));
    return new EpisodeRecorder(video, audio, credit);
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
  private credit: HTMLCanvasElement;
  private creditText: string;
  private frame = 0;
  private running = true;
  private reader: ReadableStreamDefaultReader<VideoFrame> | null = null;
  private source: MediaStreamTrack | null = null;

  private constructor(
    private readonly video: FrameVideo,
    audio: MediaStreamTrack | null,
    credit: string,
  ) {
    this.canvas.width = video.videoWidth;
    this.canvas.height = video.videoHeight;
    this.bug = drawBug(this.canvas.height);
    this.creditText = credit;
    this.credit = drawCredit(credit, this.canvas.height);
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
    // The article's credit, bottom left, on the bug's last line.
    ctx.drawImage(this.credit, margin, h - this.credit.height - margin);
    ctx.globalAlpha = 1;
  }

  /** Change the credit, if the article on air changes while the part records. */
  setCredit(text: string) {
    if (text === this.creditText) return;
    this.creditText = text;
    this.credit = drawCredit(text, this.canvas.height);
  }
}

/** The article's credit, drawn once for a frame of the given height, in the bug's small type. */
function drawCredit(text: string, frameHeight: number): HTMLCanvasElement {
  const u = frameHeight / 100;
  const size = 2.1 * u;
  const pad = 1.6 * u; // room for the shadow, as the bug has
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  const font = `400 ${size}px ${FACE}`;
  ctx.font = font;
  canvas.width = Math.ceil(pad * 2 + ctx.measureText(text).width);
  canvas.height = Math.ceil(pad * 2 + size);
  ctx.font = font; // a canvas forgets its settings when it is resized
  ctx.shadowColor = "rgba(0,0,0,.5)";
  ctx.shadowBlur = 1.2 * u;
  ctx.shadowOffsetY = 0.2 * u;
  ctx.fillStyle = "rgba(250,252,255,.75)";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, pad, pad + size * 0.8);
  return canvas;
}

/** The station bug, drawn once for a frame of the given height: the mark, the name, and the site. */
function drawBug(frameHeight: number): HTMLCanvasElement {
  const u = frameHeight / 100;
  const site = location.hostname.replace(/^www\./, "");
  const nameSize = 4 * u;
  const siteSize = 2.1 * u;
  const lineGap = 0.8 * u;
  const logoH = 4 * u;
  const scale = logoH / MARK_H;
  const logoW = MARK_W * scale;
  const gap = 1.4 * u;
  const pad = 1.6 * u; // room for the shadow

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  const nameFont = `400 ${nameSize}px ${FACE}`;
  const siteFont = `400 ${siteSize}px ${FACE}`;
  ctx.font = nameFont;
  if ("letterSpacing" in ctx) ctx.letterSpacing = "0px";
  const nameW = ctx.measureText(APP.station).width;
  ctx.font = siteFont;
  if ("letterSpacing" in ctx) ctx.letterSpacing = "0px";
  const siteW = ctx.measureText(site).width;
  const textW = Math.max(nameW, siteW);
  const textH = nameSize * 0.75 + lineGap + siteSize * 0.75;
  const height = Math.max(logoH, textH);
  canvas.width = Math.ceil(pad * 2 + logoW + gap + textW);
  canvas.height = Math.ceil(pad * 2 + height);

  ctx.shadowColor = "rgba(0,0,0,.5)";
  ctx.shadowBlur = 1.2 * u;
  ctx.shadowOffsetY = 0.2 * u;

  // The mark, the same drawing as the logo, beside the name's first line.
  const top = pad + (height - textH) / 2;
  const baseline = top + nameSize * 0.75;
  ctx.save();
  ctx.translate(pad, baseline - nameSize * 0.75 / 2 - logoH / 2);
  ctx.scale(scale, scale);
  ctx.fillStyle = "rgba(250,252,255,.7)";
  for (const l of MARK_LINES) {
    const path = new Path2D(l.d);
    ctx.save();
    ctx.translate(l.x, l.y);
    ctx.fill(path);
    ctx.restore();
  }
  ctx.restore();

  // The name, then the site under it.
  const x = pad + logoW + gap;
  ctx.textAlign = "left";
  ctx.fillStyle = "#FAFCFF";
  ctx.font = nameFont;
  if ("letterSpacing" in ctx) ctx.letterSpacing = "0px";
  ctx.fillText(APP.station, x, baseline);
  if ("letterSpacing" in ctx) ctx.letterSpacing = "0px";
  ctx.fillStyle = "rgba(250,252,255,.75)";
  ctx.font = siteFont;
  ctx.fillText(site, x, baseline + lineGap + siteSize * 0.75);
  return canvas;
}
