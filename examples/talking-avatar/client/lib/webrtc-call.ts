/**
 * A call over the runtime's WebRTC transport, with no LiveKit room: the browser holds the conversation with OpenAI
 * Realtime itself and pushes each reply to the avatar as a stream on `agent_audio`.
 *
 * - OpenAI Realtime (WebSocket): the microphone goes in as 24 kHz PCM; each reply comes back as 24 kHz PCM deltas of
 *   one item, which becomes one stream (`stream_id` = the item id), ended when the item's audio is done.
 * - The avatar (WebRTC, signalled through the page's server): its video and voice come back on `main_video` and
 *   `main_audio`. When the user starts talking, the page sends `clear_buffer` and `user_speaking_state`; each
 *   `playback_finished` that says a reply was cut truncates that item at OpenAI to what the user heard.
 */

import { command, ping, pushSpeech, readServerMessage, resumeTrack } from "./wire";

const RATE = 24000;
const GREETING = "Greet the user in one short sentence.";

export interface Caption {
  id: string;
  who: "you" | "avatar";
  text: string;
  final: boolean;
}

export interface WebrtcCallEvents {
  video(stream: MediaStream): void;
  audio(stream: MediaStream): void;
  speaking(who: { you: boolean; avatar: boolean; replying: boolean }): void;
  caption(caption: Caption): void;
  error(message: string): void;
  closed(): void;
}

interface Started {
  session: string;
  openai: { secret: string; model: string; config: Record<string, unknown> };
}

export class WebrtcCall {
  private pc: RTCPeerConnection | null = null;
  private data: RTCDataChannel | null = null;
  private control: RTCDataChannel | null = null;
  private ws: WebSocket | null = null;
  private mic: MediaStream | null = null;
  private audioContext: AudioContext | null = null;
  private pinger: ReturnType<typeof setInterval> | undefined;
  private session = "";
  // The items pushed to the avatar, oldest first, until their playback_finished comes back.
  private playing: string[] = [];
  private open = new Set<string>();
  private you = false;
  private avatar = false;
  private captions = new Map<string, string>();
  private stopped = false;

  constructor(private events: WebrtcCallEvents) {}

  /** Start the call: the avatar's session, the WebRTC connection to it, then OpenAI and the microphone. */
  async start(form: FormData): Promise<void> {
    const resp = await fetch("/api/webrtc", { method: "POST", body: form });
    const started = (await resp.json()) as Started & { error?: string };
    if (!resp.ok) throw new Error(started.error ?? `HTTP ${resp.status}`);
    this.session = started.session;
    await this.connectAvatar();
    await this.connectOpenAI(started.openai);
  }

  setMuted(muted: boolean): void {
    for (const track of this.mic?.getAudioTracks() ?? []) track.enabled = !muted;
  }

  async stop(): Promise<void> {
    if (this.stopped) return;
    this.stopped = true;
    clearInterval(this.pinger);
    this.ws?.close();
    for (const track of this.mic?.getTracks() ?? []) track.stop();
    await this.audioContext?.close().catch(() => undefined);
    this.pc?.close();
    await fetch(`/api/webrtc?session=${encodeURIComponent(this.session)}`, { method: "DELETE" }).catch(() => undefined);
    this.events.closed();
  }

  // -- the avatar ----------------------------------------------------------------------------------------------------

  private route(path: string): string {
    return `/api/webrtc/${path}?session=${encodeURIComponent(this.session)}`;
  }

  private async connectAvatar(): Promise<void> {
    const ice = (await (await fetch(this.route("ice_servers"))).json()) as {
      ice_servers: { uris: string[]; credentials?: { username: string; password: string } }[];
    };
    const pc = new RTCPeerConnection({
      iceServers: ice.ice_servers.map((s) => ({
        urls: s.uris,
        username: s.credentials?.username,
        credential: s.credentials?.password,
      })),
    });
    this.pc = pc;
    const video = pc.addTransceiver("video", { direction: "recvonly" });
    const audio = pc.addTransceiver("audio", { direction: "recvonly" });
    const data = pc.createDataChannel("data");
    const control = pc.createDataChannel("control");
    data.binaryType = control.binaryType = "arraybuffer";
    this.data = data;
    this.control = control;
    pc.ontrack = (e) => {
      const stream = new MediaStream([e.track]);
      if (e.track.kind === "video") this.events.video(stream);
      else this.events.audio(stream);
    };
    pc.onconnectionstatechange = () => {
      if (pc.connectionState === "failed") this.events.error("the WebRTC connection to the avatar failed");
      if (pc.connectionState === "failed" || pc.connectionState === "closed") void this.stop();
    };
    data.onmessage = (e) => this.onAvatarMessage(new Uint8Array(e.data as ArrayBuffer));

    const registered = await fetch(this.route("connections"), { method: "POST" });
    if (!registered.ok) throw new Error(`the runtime refused the connection: HTTP ${registered.status}`);
    const cid = ((await registered.json()) as { connection_id: number }).connection_id;
    const pending: RTCIceCandidate[] = [];
    let flushing = Promise.resolve();
    const flush = () => {
      const batch = pending.splice(0);
      if (!batch.length) return;
      flushing = flushing.then(async () => {
        await fetch(this.route(`connections/${cid}/ice_candidates`), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            candidates: batch.map((c) => ({ candidate: c.candidate, sdp_mid: c.sdpMid, sdp_mline_index: c.sdpMLineIndex })),
          }),
        });
      });
    };
    pc.onicecandidate = (e) => {
      if (e.candidate) {
        pending.push(e.candidate);
        flush();
      }
    };

    await pc.setLocalDescription(await pc.createOffer());
    const offered = await fetch(this.route(`connections/${cid}/sdp_params`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp_offer: pc.localDescription!.sdp,
        track_mapping: [
          { mid: video.mid, name: "main_video", kind: "video", direction: "recvonly" },
          { mid: audio.mid, name: "main_audio", kind: "audio", direction: "recvonly" },
        ],
      }),
    });
    if (offered.status !== 202) throw new Error(`the runtime refused the offer: ${await offered.text()}`);
    let answer: Response;
    for (;;) {
      answer = await fetch(this.route(`connections/${cid}/sdp_params`));
      if (answer.status !== 202) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    if (!answer.ok) throw new Error(`the runtime did not answer the offer: ${await answer.text()}`);
    const { sdp_answer } = (await answer.json()) as { sdp_answer: string };
    await pc.setRemoteDescription({ type: "answer", sdp: sdp_answer });

    await Promise.all([opened(data), opened(control)]);
    control.send(resumeTrack("main_video"));
    control.send(resumeTrack("main_audio"));
    control.send(ping());
    this.pinger = setInterval(() => control.readyState === "open" && control.send(ping()), 5000);
  }

  private onAvatarMessage(buf: Uint8Array): void {
    const msg = readServerMessage(buf);
    if (msg.kind === "error") {
      this.events.error(`the avatar refused ${msg.streamId ? `stream ${msg.streamId}` : "a message"}: ${msg.message}`);
      return;
    }
    if (msg.kind !== "message") return;
    if (msg.type === "playback_started") this.setSpeaking({ avatar: true });
    else if (msg.type === "playback_finished") {
      const item = this.playing.shift();
      const position = Number(msg.data.playback_position ?? 0);
      if (item && msg.data.interrupted) {
        // What the user heard of the cut reply, so OpenAI's history matches it.
        this.sendOpenAI({ type: "conversation.item.truncate", item_id: item, content_index: 0, audio_end_ms: Math.round(position * 1000) });
      }
      if (!this.playing.length) this.setSpeaking({ avatar: false });
    } else if (msg.type === "avatar_failed") this.events.error(`the avatar failed: ${String(msg.data.reason ?? "")}`);
  }

  private send(channel: RTCDataChannel | null, bytes: Uint8Array<ArrayBuffer>): void {
    if (channel?.readyState === "open") channel.send(bytes);
  }

  // -- OpenAI Realtime -----------------------------------------------------------------------------------------------

  private async connectOpenAI(openai: Started["openai"]): Promise<void> {
    const ws = new WebSocket(`wss://api.openai.com/v1/realtime?model=${encodeURIComponent(openai.model)}`, [
      "realtime",
      `openai-insecure-api-key.${openai.secret}`,
    ]);
    this.ws = ws;
    await new Promise<void>((resolve, reject) => {
      ws.onopen = () => resolve();
      ws.onerror = () => reject(new Error("could not connect to OpenAI Realtime"));
    });
    ws.onmessage = (e) => this.onOpenAIEvent(JSON.parse(String(e.data)));
    ws.onclose = () => void this.stop();
    const { model: _model, ...config } = openai.config;
    this.sendOpenAI({ type: "session.update", session: config });
    await this.startMicrophone();
    this.sendOpenAI({ type: "response.create", response: { instructions: GREETING } });
  }

  private sendOpenAI(event: Record<string, unknown>): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(event));
  }

  private onOpenAIEvent(event: Record<string, any>): void {
    switch (event.type) {
      case "response.output_audio.delta":
      case "response.audio.delta": {
        const item = String(event.item_id);
        if (!this.open.has(item)) {
          this.open.add(item);
          this.playing.push(item);
          this.setSpeaking({});
        }
        this.send(this.data, pushSpeech("agent_audio", item, fromBase64(event.delta)));
        break;
      }
      case "response.output_audio.done":
      case "response.audio.done": {
        const item = String(event.item_id);
        if (this.open.delete(item)) this.send(this.data, pushSpeech("agent_audio", item, null));
        this.setSpeaking({});
        break;
      }
      case "input_audio_buffer.speech_started":
        this.setSpeaking({ you: true });
        this.send(this.data, command("user_speaking_state", { state: "speaking" }));
        if (this.avatar || this.open.size) this.send(this.data, command("clear_buffer"));
        break;
      case "input_audio_buffer.speech_stopped":
        this.setSpeaking({ you: false });
        this.send(this.data, command("user_speaking_state", { state: "idle" }));
        break;
      case "response.output_audio_transcript.delta":
      case "response.audio_transcript.delta": {
        const id = String(event.item_id);
        const text = (this.captions.get(id) ?? "") + event.delta;
        this.captions.set(id, text);
        this.events.caption({ id, who: "avatar", text, final: false });
        break;
      }
      case "conversation.item.input_audio_transcription.completed":
        this.events.caption({ id: String(event.item_id), who: "you", text: String(event.transcript ?? ""), final: true });
        break;
      case "error":
        this.events.error(`OpenAI: ${event.error?.message ?? "error"}`);
        break;
    }
  }

  private async startMicrophone(): Promise<void> {
    this.mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = new AudioContext();
    this.audioContext = ctx;
    const worklet = `
      class Mic extends AudioWorkletProcessor {
        process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; }
      }
      registerProcessor("mic", Mic);`;
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([worklet], { type: "text/javascript" })));
    const node = new AudioWorkletNode(ctx, "mic");
    ctx.createMediaStreamSource(this.mic).connect(node);
    // A node with no path to the output may not be processed; this one plays nothing.
    const silent = ctx.createGain();
    silent.gain.value = 0;
    node.connect(silent).connect(ctx.destination);
    const step = ctx.sampleRate / RATE;
    let carry: number[] = [];
    let phase = 0;
    node.port.onmessage = (e) => {
      const input = e.data as Float32Array;
      for (; phase < input.length; phase += step) carry.push(input[Math.floor(phase)]);
      phase -= input.length;
      if (carry.length >= RATE / 10) {
        const pcm = new Int16Array(carry.length);
        carry.forEach((s, i) => (pcm[i] = Math.max(-1, Math.min(1, s)) * 0x7fff));
        carry = [];
        this.sendOpenAI({ type: "input_audio_buffer.append", audio: toBase64(pcm) });
      }
    };
  }

  private setSpeaking(who: { you?: boolean; avatar?: boolean }): void {
    if (who.you !== undefined) this.you = who.you;
    if (who.avatar !== undefined) this.avatar = who.avatar;
    this.events.speaking({ you: this.you, avatar: this.avatar, replying: this.open.size > 0 });
  }
}

function opened(channel: RTCDataChannel): Promise<void> {
  if (channel.readyState === "open") return Promise.resolve();
  return new Promise((resolve, reject) => {
    channel.addEventListener("open", () => resolve(), { once: true });
    setTimeout(() => reject(new Error(`the ${channel.label} channel to the avatar did not open`)), 30_000);
  });
}

function fromBase64(b64: string): Int16Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Int16Array(bytes.buffer, 0, bytes.length >> 1);
}

function toBase64(pcm: Int16Array): string {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}
