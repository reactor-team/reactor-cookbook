// The line for the live demo. One Durable Object keeps it, so every visitor sees the same one. It calls
// the next visitor, starts their Reactor session, and ends it when their turn is over. The GPU is then
// free for whoever is next.
import { DurableObject } from "cloudflare:workers";
import { enabled, json, type Env } from "./worker.ts";

const API = "https://api.reactor.inc";
/** How long a called visitor has to press Start before the next one is called. */
const CALL = 30_000;
/** How long someone whose connection drops keeps their place, or their turn. */
const AWAY = { waiting: 60_000, called: CALL, playing: 10_000, closing: Infinity };
/** Opening a session can take this long. The visitor's turn starts after it. */
const OPENING = 30_000;
/** Reactor ends a session this long after its turn, if this object somehow didn't. */
const MARGIN = 15_000;
const RETRY = 5_000;
/** Between two turns, for the wait that the page shows. */
const GAP = 8_000;
const LONGEST = 50;
/** So one person can't fill the line. An office can share an address, so it's more than one. */
const PER_ADDRESS = 5;
const DAY = 86_400_000;

interface Visitor {
  ticket: string;
  address?: string;
  state: "waiting" | "called" | "playing" | "closing";
  /** How long their turn is, in seconds. */
  seconds: number;
  /** When this state ends by itself. Waiting doesn't. */
  until?: number;
  /** Since when their page hasn't been connected. */
  gone?: number;
  session?: string;
  jwt?: string;
}
type Ending = "time" | "missed" | "failed" | "full" | "offline" | "unknown";

/** No session was opened, so the GPU is free. Any other failure might have left one. */
class Refused extends Error {}

const whole = (value: string | undefined, fallback: number) => {
  const number = Number(value);
  return Number.isInteger(number) && number > 0 ? number : fallback;
};

export class Admission extends DurableObject<Env> {
  /** Sessions being ended right now. */
  #ending = new Set<string>();

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    // Answered without waking this object, which keeps a waiting page's connection open.
    ctx.setWebSocketAutoResponse(new WebSocketRequestResponsePair("ping", "pong"));
  }

  #line() { return this.ctx.storage.kv.get<Visitor[]>("line") ?? []; }

  #turnsLeft(now: number) {
    const used = this.ctx.storage.kv.get<{ day: number; turns: number }>("today");
    return whole(this.env.DAILY_TURNS, 60) - (used?.day === Math.floor(now / DAY) ? used.turns : 0);
  }

  #useTurn(now: number) {
    const day = Math.floor(now / DAY), used = this.ctx.storage.kv.get<{ day: number; turns: number }>("today");
    this.ctx.storage.kv.put("today", { day, turns: (used?.day === day ? used.turns : 0) + 1 });
  }

  /** What the page needs before it asks for anything: who's ahead, and when turns open again today. */
  status() {
    const now = Date.now(), line = this.#line();
    // Everyone in line who hasn't started will use one of today's turns.
    const promised = line.filter(({ state }) => state === "waiting" || state === "called").length;
    return {
      ahead: line.filter(({ state }) => state !== "closing").length,
      retryAfter: this.#turnsLeft(now) > promised ? 0 : Math.ceil(((Math.floor(now / DAY) + 1) * DAY - now) / 1000),
    };
  }

  /** Puts a visitor at the end of the line. Their page then connects with the ticket. */
  join(seconds: number, address?: string) {
    if (!enabled(this.env)) return json({ error: "Live sessions are offline." }, 503);
    const now = Date.now(), line = this.#line(), { retryAfter } = this.status();
    if (retryAfter) return json({ error: "Today’s live turns are used up. The recorded demos still work." }, 429, retryAfter);
    if (line.length >= LONGEST) return json({ error: "The line is full. Try again in a few minutes." }, 429, 120);
    if (address && line.filter(visitor => visitor.address === address).length >= PER_ADDRESS) {
      return json({ error: "Several people on your network are already in line. Try again in a few minutes." }, 429, 120);
    }
    const ticket = crypto.randomUUID();
    line.push({ ticket, address, state: "waiting", seconds, gone: now });
    this.#move(line);
    return json({ ticket });
  }

  /** The page's connection. It says who it is in its first message. */
  override fetch() {
    const { 0: page, 1: server } = new WebSocketPair();
    this.ctx.acceptWebSocket(server);
    return new Response(null, { status: 101, webSocket: page });
  }

  override async webSocketMessage(socket: WebSocket, text: string | ArrayBuffer) {
    let message: { type?: unknown; ticket?: unknown };
    try { message = JSON.parse(String(text)) ?? {}; } catch { return socket.close(1003); }
    const line = this.#line();
    if (message.type === "hello") {
      const visitor = line.find(({ ticket, state }) => ticket === message.ticket && state !== "closing");
      if (!visitor) return this.#dismiss(socket, "unknown");
      for (const old of this.#sockets(visitor.ticket)) old.close(1000);
      socket.serializeAttachment(visitor.ticket);
      delete visitor.gone;
      const { state } = visitor;
      this.#move(line);
      // Whoever comes back in their turn needs to hear about it again.
      if (state !== "waiting") this.#tell(visitor);
      return;
    }
    const visitor = line.find(({ ticket }) => ticket === socket.deserializeAttachment());
    if (!visitor) return socket.close(1008);
    if (message.type === "leave") {
      this.#finish(line, visitor);
      this.#move(line);
      socket.close(1000);
    } else if (message.type === "start" && visitor.state === "called") {
      await this.#start(line, visitor);
    }
  }

  override webSocketClose(socket: WebSocket) {
    socket.close();
    const ticket = socket.deserializeAttachment(), line = this.#line();
    const visitor = line.find(visitor => visitor.ticket === ticket);
    if (!visitor || this.#sockets(visitor.ticket).some(other => other !== socket)) return;
    visitor.gone = Date.now();
    this.#move(line);
  }
  override webSocketError(socket: WebSocket) { this.webSocketClose(socket); }

  override alarm() { this.#move(this.#line()); }

  #sockets(ticket: string) {
    return this.ctx.getWebSockets().filter(socket => socket.readyState === WebSocket.OPEN && socket.deserializeAttachment() === ticket);
  }

  #say(ticket: string, message: object) {
    for (const socket of this.#sockets(ticket)) socket.send(JSON.stringify(message));
  }

  #dismiss(socket: WebSocket, reason: Ending) {
    socket.send(JSON.stringify({ type: "ended", reason }));
    socket.close(1000);
  }

  #tell({ ticket, state, until, jwt, session }: Visitor) {
    const seconds = Math.max(0, Math.ceil((until! - Date.now()) / 1000));
    if (state === "called") this.#say(ticket, { type: "called", seconds });
    if (state === "playing" && jwt) this.#say(ticket, { type: "started", jwt, sessionId: session, model: this.env.REACTOR_MODEL, sessionSeconds: seconds });
  }

  /** Takes a visitor out. One who may have a session keeps the GPU until that session is known to be over. */
  #finish(line: Visitor[], visitor: Visitor, reason?: Ending) {
    if (reason) for (const socket of this.#sockets(visitor.ticket)) this.#dismiss(socket, reason);
    if (visitor.state === "playing") {
      visitor.state = "closing";
      visitor.until! += MARGIN;
      delete visitor.jwt;
    } else if (visitor.state !== "closing") line.splice(line.indexOf(visitor), 1);
  }

  /**
   * Brings the line up to date and saves it: ends what has run out, calls whoever is next, tells the
   * others their place, and sets the alarm for the next change. Everything that changes the line ends
   * here, and nothing in here waits, so no two changes can mix.
   */
  #move(line: Visitor[]) {
    const now = Date.now(), open = enabled(this.env);
    for (const visitor of [...line]) {
      const { state, until = Infinity, gone = Infinity } = visitor;
      if (state === "closing") { if (until <= now) line.splice(line.indexOf(visitor), 1); }
      else if (!open) this.#finish(line, visitor, "offline");
      else if (until <= now) this.#finish(line, visitor, state === "playing" ? "time" : "missed");
      else if (gone + AWAY[state] <= now) this.#finish(line, visitor);
    }

    const waiting = () => line.filter(({ state }) => state === "waiting");
    const active = () => line.filter(({ state }) => state !== "waiting");
    const left = this.#turnsLeft(now) - active().filter(({ state }) => state === "called").length;
    if (left <= 0) for (const visitor of waiting()) this.#finish(line, visitor, "full");
    // Someone who's away for a moment is passed over, but keeps their place.
    const seats = whole(this.env.LIVE_SEATS, 1);
    const next = waiting().filter(({ gone }) => gone === undefined).slice(0, Math.max(0, Math.min(left, seats - active().length)));
    for (const visitor of next) {
      visitor.state = "called";
      visitor.until = now + CALL;
      this.#tell(visitor);
    }

    // When each GPU should next be free, soonest first.
    const free = active().map(({ state, until, seconds }) => state === "closing" ? GAP
      : until! - now + GAP + (state === "called" ? seconds * 1000 : 0)).sort((a, b) => a - b);
    waiting().forEach(({ ticket }, at) => {
      const wait = free.shift() ?? 0;
      this.#say(ticket, { type: "waiting", place: at + 1, seconds: Math.round(wait / 1000) });
      free.push(wait + line.find(visitor => visitor.ticket === ticket)!.seconds * 1000 + GAP);
      free.sort((a, b) => a - b);
    });

    this.ctx.storage.kv.put("line", line);
    const changes = line.flatMap(({ state, until, gone, session }) => [until ?? Infinity,
      (gone ?? Infinity) + AWAY[state], state === "closing" && session ? now + RETRY : Infinity]);
    const soonest = Math.min(...changes);
    void (soonest < Infinity ? this.ctx.storage.setAlarm(Math.max(soonest, now + 50)) : this.ctx.storage.deleteAlarm());
    for (const { state, session } of line) if (state === "closing" && session) this.ctx.waitUntil(this.#end(session));
  }

  async #start(line: Visitor[], visitor: Visitor) {
    const { ticket, seconds } = visitor;
    visitor.state = "playing";
    visitor.until = Date.now() + OPENING + seconds * 1000;
    this.#useTurn(Date.now());
    this.#move(line);
    let opened: { jwt: string; session: string } | undefined, failure: unknown;
    try { opened = await this.#open(seconds); } catch (error) { failure = error; }

    // The line has moved on meanwhile, and this visitor may have left.
    line = this.#line();
    const after = line.find(visitor => visitor.ticket === ticket);
    if (!after) return opened && this.#end(opened.session);
    if (opened) {
      after.session = opened.session;
      after.until = Date.now() + seconds * 1000 + (after.state === "closing" ? MARGIN : 0);
      if (after.state === "playing") {
        after.jwt = opened.jwt;
        this.#tell(after);
      }
    } else {
      this.#finish(line, after, "failed");
      if (failure instanceof Refused) line.splice(line.indexOf(after), 1);
    }
    this.#move(line);
  }

  /** A token for one session of this length, and the session, opened with that token so that it can
   * reach nothing else. The page gets both. The API key never leaves this object. */
  async #open(seconds: number) {
    const token = await fetch(API + "/tokens", {
      method: "POST",
      headers: { "Reactor-API-Key": this.env.REACTOR_API_KEY!, "Content-Type": "application/json" },
      body: JSON.stringify({
        expires_after: seconds + 120,
        authorization_details: [{
          type: "session",
          resources: { models: { match: [this.env.REACTOR_MODEL] } },
          constraints: { max_sessions: 1, max_session_duration_seconds: seconds + MARGIN / 1000 },
        }],
      }),
      signal: AbortSignal.timeout(8000),
    }).catch(() => undefined);
    const { jwt } = token?.ok ? await token.json<{ jwt?: string }>() : {};
    // Nobody has the token, so no session can come of it.
    if (!jwt) throw new Refused();
    // The last visitor's session can take a moment to leave the GPU.
    for (let tries = 5; ; tries--) {
      const reply = await fetch(API + "/sessions", {
        method: "POST",
        headers: { Authorization: "Bearer " + jwt, "Content-Type": "application/json" },
        body: JSON.stringify({ model: { name: this.env.REACTOR_MODEL } }),
        signal: AbortSignal.timeout(8000),
      });
      if (reply.ok) return { jwt, session: (await reply.json<{ session_id: string }>()).session_id };
      if (reply.status !== 429 || tries <= 1) {
        console.error(`Reactor refused a session: ${reply.status}`);
        throw reply.status < 500 ? new Refused() : new Error("unknown");
      }
      await reply.body?.cancel();
      await scheduler.wait(1500);
    }
  }

  /** Ends a session, and frees its GPU only once Reactor confirms it. The alarm tries again if not. */
  async #end(session: string) {
    if (this.#ending.has(session)) return;
    this.#ending.add(session);
    try {
      const reply = await fetch(`${API}/sessions/${session}`, {
        method: "DELETE",
        headers: { Authorization: "Bearer " + this.env.REACTOR_API_KEY },
        signal: AbortSignal.timeout(8000),
      });
      if (!reply.ok) return console.error(`Reactor didn't end a session: ${reply.status}`);
      this.#move(this.#line().filter(visitor => visitor.session !== session));
    } catch {
      console.error("Reactor didn't answer when asked to end a session.");
    } finally {
      this.#ending.delete(session);
    }
  }
}
