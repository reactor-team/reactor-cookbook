import { NextResponse } from "next/server";

import { readCallForm } from "@/lib/call-form";
import { calls } from "@/lib/calls";
import { createRoom, deleteRoom, dispatchAgent, mintAvatarToken, mintUserToken, roomUrl } from "@/lib/livekit";
import { startAvatar } from "@/lib/reactor";

export const runtime = "nodejs";

/**
 * Start a call: create a room, bring the voice agent in, start the avatar model's session with the portrait and have
 * it join, then hand the browser its own token. The avatar is in the room before the user.
 *
 * Form fields, all optional: `preset` (one of the portraits in `assets/`) or `portrait` (an uploaded image); without
 * either, the model's default portrait. `voice` (an OpenAI Realtime voice) and `instructions` (the agent's system
 * prompt).
 */
export async function POST(request: Request) {
  let form;
  try {
    form = await readCallForm(await request.formData());
  } catch (error) {
    return NextResponse.json({ error: (error as Error).message }, { status: 400 });
  }
  const { portrait } = form;
  const metadata: Record<string, string> = {};
  if (form.voice) metadata.voice = form.voice;
  if (form.instructions) metadata.instructions = form.instructions;

  let room: string | null = null;
  const started = Date.now();
  try {
    room = await createRoom();
    const agent = await dispatchAgent(room, metadata);
    const session = await startAvatar({
      roomUrl: roomUrl(),
      avatarToken: await mintAvatarToken(room, agent),
      portrait,
    });
    calls.set(room, session);
    const user = await mintUserToken(room);
    console.log(JSON.stringify({ message: "call started", room, session: session.sessionId, ms: Date.now() - started }));
    return NextResponse.json({ room, ...user });
  } catch (error) {
    console.error(JSON.stringify({ message: "call failed", room, error: (error as Error).message }));
    if (room) await deleteRoom(room).catch(() => undefined);
    return NextResponse.json({ error: (error as Error).message }, { status: 502 });
  }
}
