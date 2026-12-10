import { NextResponse } from "next/server";

import { webrtcRoute } from "@/lib/reactor";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const ALLOWED = /^(connections|ice_servers|connections\/\d+\/(sdp_params|ice_candidates))$/;

/**
 * Forward the browser's WebRTC signalling to the avatar's session: `/api/webrtc/<path>?session=<id>` becomes
 * `/sessions/<id>/transport/webrtc/<path>` on the runtime you serve, or on the Reactor API for a deployed model.
 */
async function forward(request: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  const joined = path.join("/");
  const session = new URL(request.url).searchParams.get("session") ?? "";
  if (!ALLOWED.test(joined) || !/^[\w-]+$/.test(session)) {
    return NextResponse.json({ error: "not a signalling route" }, { status: 404 });
  }
  const body = request.method === "GET" ? undefined : await request.text();
  const target = webrtcRoute(session, joined);
  const resp = await fetch(target.url, {
    method: request.method,
    headers: { ...target.headers, ...(body ? { "Content-Type": "application/json" } : {}) },
    body,
  });
  return new NextResponse(await resp.text(), {
    status: resp.status,
    headers: { "Content-Type": resp.headers.get("Content-Type") ?? "application/json" },
  });
}

export { forward as GET, forward as POST, forward as PUT };
