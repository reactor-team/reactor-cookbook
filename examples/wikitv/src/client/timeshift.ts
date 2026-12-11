// Pause on a live broadcast. The video model has no pause: a clip that has started
// keeps arriving. So while the viewer is paused, the rest of the clip on air is
// recorded here, and Play shows that recording from where the picture stopped. The
// broadcast itself waits (autoplay is off), and goes on when the recording has played.

type Source = typeof MediaSource;
const Sources: Source | undefined = (globalThis as { ManagedMediaSource?: Source }).ManagedMediaSource ?? globalThis.MediaSource;
// WebM can be played while it is still being recorded (Media Source Extensions);
// MP4 from a MediaRecorder cannot, so there Play waits for the clip to end.
const STREAMED = ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8", "video/webm"];
const WHOLE = ["video/mp4;codecs=avc1,mp4a.40.2", "video/mp4"];
const records = (type: string) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(type);

export class Timeshift {
  static supported(): boolean {
    return [...STREAMED, ...WHOLE].some(records);
  }

  /** The recording can be played while the clip is still arriving. */
  readonly streamed: boolean;
  private type: string;
  private tracks: MediaStreamTrack[];
  private recorder: MediaRecorder;
  private chunks: Blob[] = [];
  private stopped: Promise<void>;
  private finished = false;
  private whole: Promise<void>;
  private wholeDone!: () => void;
  private source: MediaSource | null = null;
  private buffer: SourceBuffer | null = null;
  private appended = 0;
  private appending = false;
  private url: string | null = null;
  private disposed = false;

  /** Record `video` (and `audio`) from now on, to be played in `el`. */
  constructor(private el: HTMLVideoElement, video: MediaStreamTrack, audio: MediaStreamTrack | null) {
    const streamed = Sources ? STREAMED.find((t) => records(t) && Sources.isTypeSupported(t)) : undefined;
    this.streamed = Boolean(streamed);
    this.type = streamed ?? [...STREAMED, ...WHOLE].find(records)!;
    this.tracks = [video.clone(), ...(audio?.readyState === "live" ? [audio.clone()] : [])];
    this.recorder = new MediaRecorder(new MediaStream(this.tracks), { mimeType: this.type, videoBitsPerSecond: 6_000_000 });
    this.recorder.ondataavailable = (e) => {
      if (!e.data.size) return;
      this.chunks.push(e.data);
      void this.append();
    };
    this.stopped = new Promise((done) => this.recorder.addEventListener("stop", () => done(), { once: true }));
    this.whole = new Promise((done) => (this.wholeDone = done));
    this.recorder.start(250);
    el.disableRemotePlayback = true;
    if (streamed && Sources) {
      const source = new Sources();
      this.source = source;
      source.addEventListener("sourceopen", () => {
        if (this.disposed) return;
        this.buffer = source.addSourceBuffer(this.type);
        this.buffer.addEventListener("updateend", () => {
          this.appending = false;
          void this.append();
        });
        void this.append();
      }, { once: true });
      this.url = URL.createObjectURL(source);
      el.src = this.url;
    }
  }

  private async append() {
    const { buffer, source } = this;
    if (!buffer || !source || this.appending || this.disposed || source.readyState !== "open") return;
    if (this.appended < this.chunks.length) {
      this.appending = true;
      const data = await this.chunks[this.appended++].arrayBuffer();
      if (this.disposed || source.readyState !== "open") return;
      try {
        buffer.appendBuffer(data);
      } catch {
        this.appending = false;
      }
    } else if (this.finished && !buffer.updating) source.endOfStream();
  }

  /** The clip has ended: nothing more to record. */
  async finish() {
    if (this.recorder.state !== "inactive") this.recorder.stop();
    await this.stopped;
    this.tracks.forEach((t) => t.stop());
    if (this.disposed || this.finished) return;
    this.finished = true;
    if (this.streamed) void this.append();
    else {
      this.url = URL.createObjectURL(new Blob(this.chunks, { type: this.type.split(";")[0] }));
      this.el.src = this.url;
    }
    this.wholeDone();
  }

  /** Play the recording; resolves when it has played to its end. */
  async play() {
    if (!this.streamed && !this.finished) await this.whole;
    if (this.disposed) return;
    const el = this.el;
    await new Promise<void>((done) => {
      const over = () => {
        el.removeEventListener("ended", over);
        el.removeEventListener("error", over);
        done();
      };
      el.addEventListener("ended", over);
      el.addEventListener("error", over);
      el.play().catch(over);
    });
  }

  /** Pause and resume the recording while it is playing. */
  hold() {
    this.el.pause();
  }
  unhold() {
    void this.el.play().catch(() => {});
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.wholeDone();
    if (this.recorder.state !== "inactive") this.recorder.stop();
    this.tracks.forEach((t) => t.stop());
    this.el.pause();
    this.el.removeAttribute("src");
    this.el.load();
    if (this.url) URL.revokeObjectURL(this.url);
  }
}
