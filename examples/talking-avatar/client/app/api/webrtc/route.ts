import { NextResponse } from "next/server";

import { readCallForm } from "@/lib/call-form";
import { type AvatarSession, startWebrtcSession, stopAvatar } from "@/lib/reactor";

export const runtime = "nodejs";

/** The OpenAI Realtime model the browser talks to, the voice agent's default. */
const REALTIME_MODEL = "gpt-realtime";

const DEFAULT_INSTRUCTIONS =
  "You are a friendly presenter on a video call. Always speak English, unless the user explicitly asks " +
  "you to switch language. Keep answers short and conversational, two or three sentences at most.";

/**
 * Start a WebRTC call: start the avatar's session, on the runtime you serve or on Reactor, with the portrait as its
 * starting input, and mint a short-lived OpenAI Realtime key for the browser. The browser then connects to both itself: to OpenAI for
 * the conversation, and to the avatar over the runtime's WebRTC transport, through `/api/webrtc/<path>`.
 */
export async function POST(request: Request) {
  if (!process.env.OPENAI_API_KEY?.trim()) {
    return NextResponse.json({ error: "set OPENAI_API_KEY in .env.local for the WebRTC mode" }, { status: 500 });
  }
  let form;
  try {
    form = await readCallForm(await request.formData());
  } catch (error) {
    return NextResponse.json({ error: (error as Error).message }, { status: 400 });
  }
  const session = {
    type: "realtime",
    model: REALTIME_MODEL,
    instructions: form.instructions ?? DEFAULT_INSTRUCTIONS,
    audio: {
      input: {
        format: { type: "audio/pcm", rate: 24000 },
        turn_detection: { type: "server_vad" },
        transcription: { model: "gpt-4o-mini-transcribe" },
      },
      output: { format: { type: "audio/pcm", rate: 24000 }, voice: form.voice ?? "marin" },
    },
  };
  try {
    const minted = await fetch("https://api.openai.com/v1/realtime/client_secrets", {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.OPENAI_API_KEY.trim()}`, "Content-Type": "application/json" },
      body: JSON.stringify({ session }),
    });
    const secret = await minted.json();
    if (!minted.ok) throw new Error(`OpenAI refused the session: ${secret.error?.message ?? minted.status}`);
    const avatar = await startWebrtcSession(form.portrait);
    console.log(JSON.stringify({ message: "webrtc call started", ...avatar }));
    return NextResponse.json({ session: avatar.sessionId, openai: { secret: secret.value, model: REALTIME_MODEL, config: session } });
  } catch (error) {
    console.error(JSON.stringify({ message: "webrtc call failed", error: (error as Error).message }));
    return NextResponse.json({ error: (error as Error).message }, { status: 502 });
  }
}

/** End a WebRTC call: stop the avatar's session, `?session=<id>`. */
export async function DELETE(request: Request) {
  const sessionId = new URL(request.url).searchParams.get("session") ?? "";
  const backend: AvatarSession["backend"] = process.env.REACTOR_RUNTIME_URL?.trim() ? "runtime" : "reactor";
  await stopAvatar({ backend, sessionId }).catch(() => undefined);
  console.log(JSON.stringify({ message: "webrtc call stopped", session: sessionId }));
  return new NextResponse(null, { status: 204 });
}
