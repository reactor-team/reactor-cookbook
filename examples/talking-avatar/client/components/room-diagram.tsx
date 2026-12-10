"use client";

import type React from "react";
import { useEffect, useRef, useState } from "react";

/** Who is in the room and what is flowing right now; drives the highlights. */
export interface RoomView {
  connected: boolean;
  you: boolean;
  agent: boolean;
  avatar: boolean;
  youSpeaking: boolean;
  avatarSpeaking: boolean;
  /** WebRTC mode: a reply is arriving from OpenAI and streaming to the avatar. */
  replying?: boolean;
}

interface Node {
  x: number;
  y: number;
  title: string;
  detail: string;
  on: boolean;
}

const W = 112;
const H = 46;

/**
 * The LiveKit room of a call: you, the voice agent and the avatar, and what each sends the others.
 *
 * Your microphone reaches the agent; the agent sends its speech to the avatar as byte streams and interrupts it with
 * an RPC; the avatar reports playback back; and the avatar publishes the video and the voice you see and hear, on the
 * agent's behalf. The language model sits outside the room, with the agent.
 */
export function RoomDiagram({ view }: { view: RoomView }) {
  const you: Node = { x: 66, y: 60, title: "You", detail: "browser", on: view.you };
  const agent: Node = { x: 294, y: 60, title: "Agent", detail: "voice agent", on: view.agent };
  const avatar: Node = { x: 180, y: 214, title: "Avatar", detail: "Reactor", on: view.avatar };
  return (
    <svg className="room-diagram" viewBox="0 0 360 262" role="img" aria-label="The LiveKit room of the call">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0,0 L10,5 L0,10 z" className="arrow-head" />
        </marker>
      </defs>

      <Line x1={you.x + W / 2} y1={you.y} x2={agent.x - W / 2} y2={agent.y} active={view.youSpeaking} />
      <Label x={180} y={you.y - 8} text="your voice" active={view.youSpeaking} />

      <Line x1={agent.x - 22} y1={agent.y + H / 2} x2={avatar.x + 30} y2={avatar.y - H / 2} active={view.avatarSpeaking} />
      <Line x1={avatar.x + 48} y1={avatar.y - H / 2} x2={agent.x - 4} y2={agent.y + H / 2} muted />
      <Label x={272} y={142} text="speech" active={view.avatarSpeaking} anchor="start" />
      <Label x={272} y={158} text="playback" anchor="start" />

      <Line x1={avatar.x - 30} y1={avatar.y - H / 2} x2={you.x + 10} y2={you.y + H / 2} active={view.avatarSpeaking} />
      <Label x={88} y={150} text="video + voice" active={view.avatarSpeaking} anchor="end" />

      {[you, agent, avatar].map((n) => (
        <g key={n.title} className={`node ${n.on ? "is-on" : ""}`} transform={`translate(${n.x}, ${n.y})`}>
          <rect x={-W / 2} y={-H / 2} width={W} height={H} rx={12} />
          <text y={-2} textAnchor="middle" className="node-title">
            {n.title}
          </text>
          <text y={14} textAnchor="middle" className="node-detail">
            {n.detail}
          </text>
        </g>
      ))}
    </svg>
  );
}

/**
 * A WebRTC call: no room and no voice agent. The page sends your voice to OpenAI Realtime and gets each reply back as
 * audio; it pushes the reply to the avatar as a stream on `agent_audio`, and interrupts it with `clear_buffer`; the
 * avatar sends its video and voice, and its playback reports, back on the same WebRTC connection.
 *
 * The page sits between the two, so the three are a column, spread over the whole panel at the panel's own scale.
 */
export function WebrtcDiagram({ view }: { view: RoomView }) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 268, height: 320 });
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) setSize({ width, height });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const { width, height } = size;
  if (height < 260) return <WebrtcRow view={view} box={box} width={width} height={height} />;
  const w = Math.min(150, width - 120);
  const h = height < 240 ? 40 : 56;
  const gap = Math.min(150, Math.max(10, (height - 3 * h - 16) / 2));
  const first = (height - (3 * h + 2 * gap)) / 2 + h / 2;
  const x = width / 2;
  const nodes = [
    { y: first, title: "OpenAI", detail: "Realtime", on: view.connected },
    { y: first + h + gap, title: "You", detail: "this page", on: view.connected },
    { y: first + 2 * (h + gap), title: "Avatar", detail: "Reactor", on: view.avatar },
  ];
  const [openai, you, avatar] = nodes;
  const up = x - 16;
  const down = x + 16;
  const top = (n: { y: number }) => n.y - h / 2;
  const bottom = (n: { y: number }) => n.y + h / 2;
  const between = (a: { y: number }, b: { y: number }) => (bottom(a) + top(b)) / 2;
  const twoLines = gap >= 34;
  return (
    <div ref={box} className="webrtc-diagram">
      <svg className="room-diagram is-tall" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="The connections of a WebRTC call">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" className="arrow-head" />
          </marker>
        </defs>

        <Line x1={up} y1={top(you)} x2={up} y2={bottom(openai)} active={view.youSpeaking} />
        <Label x={up - 12} y={between(openai, you) + 4} text="your voice" active={view.youSpeaking} anchor="end" />
        <Line x1={down} y1={bottom(openai)} x2={down} y2={top(you)} active={view.replying} />
        <Label x={down + 12} y={between(openai, you) + 4} text="reply, as audio" active={view.replying} anchor="start" />

        <Line x1={down} y1={bottom(you)} x2={down} y2={top(avatar)} active={view.replying} />
        <Line x1={up} y1={top(avatar)} x2={up} y2={bottom(you)} active={view.avatarSpeaking} />
        {twoLines ? (
          <>
            <Label x={down + 12} y={between(you, avatar) - 4} text="speech stream" active={view.replying} anchor="start" />
            <Label x={down + 12} y={between(you, avatar) + 12} text="clear_buffer" anchor="start" />
            <Label x={up - 12} y={between(you, avatar) - 4} text="video + voice" active={view.avatarSpeaking} anchor="end" />
            <Label x={up - 12} y={between(you, avatar) + 12} text="playback" anchor="end" />
          </>
        ) : (
          <>
            <Label x={down + 12} y={between(you, avatar) + 4} text="speech stream" active={view.replying} anchor="start" />
            <Label x={up - 12} y={between(you, avatar) + 4} text="video + voice" active={view.avatarSpeaking} anchor="end" />
          </>
        )}

        {nodes.map((n) => (
          <g key={n.title} className={`node ${n.on ? "is-on" : ""}`} transform={`translate(${x}, ${n.y})`}>
            <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={12} />
            <text y={h < 56 ? 4 : -2} textAnchor="middle" className="node-title">
              {n.title}
            </text>
            {h >= 56 && (
              <text y={15} textAnchor="middle" className="node-detail">
                {n.detail}
              </text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
}

/** The same call as a row, OpenAI, you and the avatar left to right, for a panel too short for the column. */
function WebrtcRow({
  view,
  box,
  width,
  height,
}: {
  view: RoomView;
  box: React.RefObject<HTMLDivElement | null>;
  width: number;
  height: number;
}) {
  const w = Math.min(78, (width - 60) / 3);
  const h = 40;
  const y = height / 2;
  const gap = (width - 3 * w) / 2;
  const nodes = [
    { x: w / 2, title: "OpenAI", on: view.connected },
    { x: w + gap + w / 2, title: "You", on: view.connected },
    { x: width - w / 2, title: "Avatar", on: view.avatar },
  ];
  const [openai, you, avatar] = nodes;
  const right = (n: { x: number }) => n.x + w / 2;
  const left = (n: { x: number }) => n.x - w / 2;
  const mid = (a: { x: number }, b: { x: number }) => (right(a) + left(b)) / 2;
  return (
    <div ref={box} className="webrtc-diagram">
      <svg className="room-diagram is-tall" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="The connections of a WebRTC call">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" className="arrow-head" />
          </marker>
        </defs>

        <Line x1={left(you)} y1={y - 7} x2={right(openai)} y2={y - 7} active={view.youSpeaking} />
        <Label x={mid(openai, you)} y={y - h / 2 - 8} text="your voice" active={view.youSpeaking} />
        <Line x1={right(openai)} y1={y + 7} x2={left(you)} y2={y + 7} active={view.replying} />
        <Label x={mid(openai, you)} y={y + h / 2 + 18} text="reply, as audio" active={view.replying} />

        <Line x1={right(you)} y1={y - 7} x2={left(avatar)} y2={y - 7} active={view.replying} />
        <Label x={mid(you, avatar)} y={y - h / 2 - 8} text="speech stream" active={view.replying} />
        <Line x1={left(avatar)} y1={y + 7} x2={right(you)} y2={y + 7} active={view.avatarSpeaking} />
        <Label x={mid(you, avatar)} y={y + h / 2 + 18} text="video + voice" active={view.avatarSpeaking} />

        {nodes.map((n) => (
          <g key={n.title} className={`node ${n.on ? "is-on" : ""}`} transform={`translate(${n.x}, ${y})`}>
            <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={10} />
            <text y={5} textAnchor="middle" className="node-title">
              {n.title}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function Line({
  x1,
  y1,
  x2,
  y2,
  active = false,
  muted = false,
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  active?: boolean;
  muted?: boolean;
}) {
  return (
    <line
      x1={x1}
      y1={y1}
      x2={x2}
      y2={y2}
      className={`link ${active ? "is-active" : ""} ${muted ? "is-muted" : ""}`}
      markerEnd="url(#arrow)"
    />
  );
}

function Label({
  x,
  y,
  text,
  active = false,
  anchor = "middle",
}: {
  x: number;
  y: number;
  text: string;
  active?: boolean;
  anchor?: "start" | "middle" | "end";
}) {
  return (
    <text x={x} y={y} textAnchor={anchor} className={`link-label ${active ? "is-active" : ""}`}>
      {text}
    </text>
  );
}
