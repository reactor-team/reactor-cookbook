/** Follow the video question the model is really answering, whatever happens to the calls that change it. */

export interface Message { type: string; data?: unknown }

/** A question or event the model has accepted. */
export interface Query {
  revision: number;
  text: string;
  /** What each answer label means. Empty for an event. */
  meanings: Record<string, string>;
  windowSeconds: number;
  camera: Camera;
}

/**
 * Which connection the model's camera frames come from: none yet, this page's, one not known to be
 * this page's, or an unknown one, which the model won't answer from. A connection that switches to
 * another camera looks the same here, so use a new session for each camera.
 */
export type Camera = "waiting" | "mine" | "other" | "unknown";

export interface Answer {
  revision: number; source_id: number; duration_seconds: number; max_gap_seconds: number;
  clock: "capture" | "approximate"; inference_ms: number;
}

export type Outcome =
  | { kind: "accepted" }
  /** The model said no, so its question hasn't changed. */
  | { kind: "refused"; reason: string }
  /** The model may or may not have taken it. */
  | { kind: "unconfirmed"; reason?: string };

interface View {
  /** The model's question or its camera's connection changed. `undefined` means it has no question. */
  onQuery(query: Query | undefined): void;
  /** An answer from this page's own connection. Answers from any other connection are left out. */
  onAnswer(query: Query, type: string, answer: Answer): void;
  /** Answers are arriving for a question this page was never told about. */
  onUnknownQuery(): void;
}

/** Codes `set_video_question` and `set_video_event` refuse with. Any other failure proves nothing. */
const REFUSALS = new Set([
  "no_active_session", "invalid_question", "invalid_options", "invalid_event", "text_too_long",
]);

type Accepted = {
  task?: string; revision: number; question?: string | null; event?: string | null;
  option_descriptions?: Record<string, string> | null; window_seconds: number; blocked_by?: string | null;
  source_id?: number | null; connection_id?: number | null;
};

export class VideoQuery {
  active: Query | undefined;
  /** The newest revision seen. The model only counts up, so anything older is out of date. */
  private newest = 0;
  /** A revision known only from its answers. The model has moved on to it, but hasn't said what it asks. */
  private unknown: number | undefined;
  /** This page's connection id, which the model sends on connect and with each reply. */
  private me: number | undefined;
  /** What the model last said about where its frames come from. It can say so before `me` is known. */
  private source: Pick<Accepted, "source_id" | "blocked_by"> = {};
  private failures: { code: string; message: string }[] = [];
  private readonly send: (command: string, data: Record<string, unknown>) => Promise<Message | undefined>;
  private readonly view: View;
  private readonly timeoutMs: number;

  constructor(
    send: (command: string, data: Record<string, unknown>) => Promise<Message | undefined>,
    view: View,
    timeoutMs = 10_000,
  ) {
    this.send = send;
    this.view = view;
    this.timeoutMs = timeoutMs;
  }

  /**
   * Ask for a new question. The current one stays active until the model confirms the change, and a
   * confirmation that comes after the timeout still counts.
   */
  async ask(command: string, data: Record<string, unknown>): Promise<Outcome> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<Outcome>(resolve => {
      timer = setTimeout(() => resolve({ kind: "unconfirmed" }), this.timeoutMs);
    });
    try {
      return await Promise.race([this.send(command, data).then(reply => this.settle(reply)), timeout]);
    } finally {
      clearTimeout(timer);
    }
  }

  /** Pass on each `error` event with `operation === "sendCommand"`. It comes just before its call resolves. */
  fail(error: { code: string; message: string }): void {
    this.failures.push(error);
  }

  /** Pass on every message from the model. */
  receive({ type, data }: Message): void {
    if (type === "connection_info") {
      this.identify((data as { connection_id: number }).connection_id);
    } else if (type === "state_update") {
      const state = data as Accepted;
      if (state.task === "video") this.adopt(state);
      else if (this.active || this.unknown !== undefined) {
        this.active = this.unknown = undefined;
        this.view.onQuery(undefined);
      }
    } else if (type === "video_decision" || type === "video_event_result") {
      const answer = data as Answer;
      if (this.active?.revision === answer.revision) {
        // The last answer from one connection can arrive after another has taken over. The id in the
        // answer itself says which connection it came from, so don't rely on the latest state_update.
        // Once the model has named another connection, a late answer from this one is out of date too.
        const { camera } = this.active;
        if (answer.source_id === this.me && (camera === "mine" || camera === "waiting")) {
          this.view.onAnswer(this.active, type, answer);
        }
      } else if (answer.revision > this.newest) {
        // The question on the page is over, so its late answers mustn't come back.
        this.active = undefined;
        this.newest = this.unknown = answer.revision;
        this.view.onUnknownQuery();
      }
    }
  }

  private settle(reply: Message | undefined): Outcome {
    if (reply?.type === "video_question_set" || reply?.type === "video_event_set") {
      const accepted = reply.data as Accepted;
      this.identify(accepted.connection_id);
      // The broadcast normally comes first and says more, such as whether the camera is blocked.
      if (accepted.revision > this.newest || accepted.revision === this.unknown) this.adopt(accepted);
      return { kind: "accepted" };
    }
    const failure = reply ? undefined : this.failures.shift();
    if (failure && REFUSALS.has(failure.code)) {
      return { kind: "refused", reason: failure.message.replace(/^command '[^']*' failed \([^)]*\): /, "") };
    }
    return { kind: "unconfirmed", reason: failure?.message };
  }

  /** Learn this page's connection id, and look again at whether the model's frames come from it. */
  private identify(id: number | null | undefined): void {
    if (id == null || id === this.me) return;
    const changed = this.me !== undefined;
    this.me = id;
    if (!this.active) return;
    const camera = this.camera();
    // Answers shown under an earlier id aren't this page's any more, even if `camera` reads the same.
    if (!changed && this.active.camera === camera) return;
    this.active = { ...this.active, camera };
    this.view.onQuery(this.active);
  }

  private adopt(accepted: Accepted): void {
    if (accepted.revision < this.newest) return;
    // Kept even when nothing changes on the page, for when `me` is learned later.
    this.source = { source_id: accepted.source_id, blocked_by: accepted.blocked_by };
    const camera = this.camera();
    // Asking the active question again changes nothing, so its answers stay on the page.
    if (this.active?.revision === accepted.revision && this.active.camera === camera) return;
    this.newest = accepted.revision;
    this.unknown = undefined;
    this.active = {
      revision: accepted.revision,
      text: accepted.question ?? accepted.event ?? "",
      meanings: accepted.option_descriptions ?? {},
      windowSeconds: accepted.window_seconds,
      camera,
    };
    this.view.onQuery(this.active);
  }

  private camera(): Camera {
    const { blocked_by, source_id } = this.source;
    if (blocked_by === "unknown_sender") return "unknown";
    if (source_id == null) return "waiting";
    return source_id === this.me ? "mine" : "other";
  }
}
