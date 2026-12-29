/** The page's place in the line for a live turn. queue.ts keeps the line. This holds the connection to
 * it, and comes back to the same place if that drops. */

export interface Grant { jwt: string; sessionId: string; model: string; sessionSeconds: number }
interface Events {
  /** Where the visitor is, counting from 1, and about how long is left. */
  onPlace(place: number, seconds: number): void;
  /** It's their turn, if they say so within this many seconds. */
  onCalled(seconds: number): void;
  onStarted(grant: Grant): void;
  /** The line is done with this visitor. Nothing comes after it. */
  onEnded(reason: string): void;
}
export type Line = ReturnType<typeof createLine>;

const PING_MS = 25_000;

export const ENDINGS: Record<string, string> = {
  time: "Time’s up",
  missed: "Your turn went to the next person. Join again when you’re ready.",
  failed: "The model didn’t start. Try again in a minute.",
  full: "Today’s live turns are used up. The recorded demos still work.",
  offline: "Live sessions have just been turned off.",
  unknown: "You lost your place in line. Join again to get a new one.",
};

export function createLine(ticket: string, events: Events) {
  let socket: WebSocket | undefined, again: number | undefined, tries = 0, over = false;
  const send = (type: string) => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type, ticket })); };
  const beat = window.setInterval(() => { if (socket?.readyState === WebSocket.OPEN) socket.send("ping"); }, PING_MS);
  function close() {
    over = true;
    clearTimeout(again);
    clearInterval(beat);
    removeEventListener("online", connect);
    socket?.close();
  }
  function connect() {
    clearTimeout(again);
    if (over || socket && socket.readyState < WebSocket.CLOSING) return;
    const mine = socket = new WebSocket(new URL("/api/line", location.href.replace(/^http/, "ws")));
    mine.onopen = () => { send("hello"); };
    mine.onmessage = ({ data }) => {
      if (over || mine !== socket || data === "pong") return;
      tries = 0;
      const message = JSON.parse(data);
      if (message.type === "waiting") events.onPlace(message.place, message.seconds);
      else if (message.type === "called") events.onCalled(message.seconds);
      else if (message.type === "started") events.onStarted(message);
      else if (message.type === "ended") { close(); events.onEnded(message.reason); }
    };
    mine.onclose = () => {
      if (over || mine !== socket) return;
      // Spread out, so that a full line doesn't come back all at once.
      again = window.setTimeout(connect, Math.min(8000, 500 * 2 ** tries++) * (.5 + Math.random() / 2));
    };
  }
  addEventListener("online", connect);
  connect();
  return {
    start: () => send("start"),
    /** Gives up the place, or the rest of the turn, so the next visitor can go. */
    leave() {
      if (over) return;
      send("leave");
      close();
    },
  };
}
