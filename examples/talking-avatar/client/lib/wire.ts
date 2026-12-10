/**
 * The few Reactor wire-protocol messages (`reactor_wire.v1`) the WebRTC mode sends and reads, encoded by hand.
 *
 * The page pushes the agent's speech to the avatar as streams (`TrackFrames.stream_id`), which the client SDKs do not
 * send yet, so it speaks the protocol itself: commands and stream pushes on the `data` channel, track and liveness
 * notifications on the `control` channel, and the model's messages back on `data`.
 */

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

const REQUEST = 1;
const NOTIFICATION = 3;
const FRAME_ENCODING_RAW = 1;
const TRACK_KIND_AUDIO = 2;

class Writer {
  private parts: number[] = [];

  /** Every number the page writes (tags, lengths, enums, sample counts) fits in 32 bits. */
  varint(value: number): this {
    let v = value >>> 0;
    while (v > 0x7f) {
      this.parts.push((v & 0x7f) | 0x80);
      v >>>= 7;
    }
    this.parts.push(v);
    return this;
  }

  tag(field: number, wire: number): this {
    return this.varint((field << 3) | wire);
  }

  uint(field: number, value: number): this {
    return value ? this.tag(field, 0).varint(value) : this;
  }

  bool(field: number, value: boolean): this {
    return value ? this.tag(field, 0).varint(1) : this;
  }

  bytes(field: number, value: Uint8Array): this {
    this.tag(field, 2).varint(value.length);
    for (const b of value) this.parts.push(b);
    return this;
  }

  string(field: number, value: string): this {
    return value ? this.bytes(field, new TextEncoder().encode(value)) : this;
  }

  message(field: number, value: Writer): this {
    return this.bytes(field, value.finish());
  }

  double(field: number, value: number): this {
    const buf = new Uint8Array(8);
    new DataView(buf.buffer).setFloat64(0, value, true);
    this.tag(field, 1);
    for (const b of buf) this.parts.push(b);
    return this;
  }

  packed(field: number, values: number[]): this {
    const inner = new Writer();
    for (const v of values) inner.varint(v);
    return this.message(field, inner);
  }

  finish(): Uint8Array<ArrayBuffer> {
    return Uint8Array.from(this.parts);
  }
}

function value(v: Json): Writer {
  const w = new Writer();
  if (v === null) return w.uint(1, 0);
  if (typeof v === "number") return w.double(2, v);
  if (typeof v === "string") return w.bytes(3, new TextEncoder().encode(v));
  if (typeof v === "boolean") return w.tag(4, 0).varint(v ? 1 : 0);
  if (Array.isArray(v)) {
    const list = new Writer();
    for (const item of v) list.message(1, value(item));
    return w.message(6, list);
  }
  return w.message(5, struct(v));
}

function struct(fields: { [key: string]: Json }): Writer {
  const w = new Writer();
  for (const [key, v] of Object.entries(fields)) w.message(1, new Writer().string(1, key).message(2, value(v)));
  return w;
}

/** A command on the `data` channel: `DataClientMessage.command`. */
export function command(type: string, data: { [key: string]: Json } = {}, requestId = crypto.randomUUID()): Uint8Array<ArrayBuffer> {
  const cmd = new Writer().string(1, type).message(2, struct(data));
  return new Writer().string(1, requestId).uint(2, REQUEST).message(10, cmd).finish();
}

/** Part of a stream of 24 kHz mono speech to `track`, or its end: `DataClientMessage.push_frames`. */
export function pushSpeech(track: string, streamId: string, samples: Int16Array | null, rate = 24000): Uint8Array<ArrayBuffer> {
  const entry = new Writer().string(1, track).uint(2, TRACK_KIND_AUDIO);
  if (samples && samples.length) {
    const frame = new Writer()
      .uint(1, FRAME_ENCODING_RAW)
      .string(2, "int16")
      .packed(3, [1, samples.length])
      .bytes(4, new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength));
    entry.message(3, frame).double(4, rate);
  }
  entry.string(5, streamId).bool(6, samples === null);
  const push = new Writer().message(1, entry);
  return new Writer().uint(2, NOTIFICATION).message(12, push).finish();
}

/** `ControlClientMessage.resume_track`: start receiving one of the model's output tracks. */
export function resumeTrack(name: string): Uint8Array<ArrayBuffer> {
  return new Writer().uint(2, NOTIFICATION).message(17, new Writer().string(1, name)).finish();
}

/** `ControlClientMessage.ping`: the runtime closes a connection that sends none for 20 s. */
export function ping(): Uint8Array<ArrayBuffer> {
  return new Writer().uint(2, NOTIFICATION).message(10, new Writer()).finish();
}

// -- reading ---------------------------------------------------------------------------------------------------------

class Reader {
  pos = 0;
  constructor(private buf: Uint8Array) {}

  get done(): boolean {
    return this.pos >= this.buf.length;
  }

  varint(): number {
    let result = 0;
    let shift = 0;
    for (;;) {
      const b = this.buf[this.pos++];
      result += (b & 0x7f) * 2 ** shift;
      if (b < 0x80) return result;
      shift += 7;
    }
  }

  bytes(): Uint8Array {
    const n = this.varint();
    const out = this.buf.subarray(this.pos, this.pos + n);
    this.pos += n;
    return out;
  }

  double(): number {
    const v = new DataView(this.buf.buffer, this.buf.byteOffset + this.pos, 8).getFloat64(0, true);
    this.pos += 8;
    return v;
  }

  skip(wire: number): void {
    if (wire === 0) this.varint();
    else if (wire === 1) this.pos += 8;
    else if (wire === 2) this.bytes();
    else if (wire === 5) this.pos += 4;
  }

  /** Each field as `[number, wire type]`, with the reader at its value. */
  *fields(): Generator<[number, number]> {
    while (!this.done) {
      const key = this.varint();
      const start = this.pos;
      yield [key >>> 3, key & 7];
      if (this.pos === start) this.skip(key & 7);
    }
  }
}

const text = (b: Uint8Array) => new TextDecoder().decode(b);

function readValue(buf: Uint8Array): Json {
  const r = new Reader(buf);
  let out: Json = null;
  for (const [field, wire] of r.fields()) {
    if (field === 2 && wire === 1) out = r.double();
    else if (field === 3) out = text(r.bytes());
    else if (field === 4) out = r.varint() !== 0;
    else if (field === 5) out = readStruct(r.bytes());
    else if (field === 6) {
      const list: Json[] = [];
      const lr = new Reader(r.bytes());
      for (const [f] of lr.fields()) if (f === 1) list.push(readValue(lr.bytes()));
      out = list;
    }
  }
  return out;
}

function readStruct(buf: Uint8Array): { [key: string]: Json } {
  const out: { [key: string]: Json } = {};
  const r = new Reader(buf);
  for (const [field] of r.fields()) {
    if (field !== 1) continue;
    const entry = new Reader(r.bytes());
    let key = "";
    let v: Json = null;
    for (const [f] of entry.fields()) {
      if (f === 1) key = text(entry.bytes());
      else if (f === 2) v = readValue(entry.bytes());
    }
    out[key] = v;
  }
  return out;
}

export type ServerMessage =
  | { kind: "message"; type: string; data: { [key: string]: Json } }
  | { kind: "error"; code: string; message: string; streamId?: string }
  | { kind: "other" };

/** Read a `DataServerMessage`: a model message, an error notification, or something the page ignores. */
export function readServerMessage(buf: Uint8Array): ServerMessage {
  const r = new Reader(buf);
  for (const [field] of r.fields()) {
    if (field === 10) {
      const m = new Reader(r.bytes());
      let type = "";
      let data: { [key: string]: Json } = {};
      for (const [f] of m.fields()) {
        if (f === 1) type = text(m.bytes());
        else if (f === 2) data = readStruct(m.bytes());
      }
      return { kind: "message", type, data };
    }
    if (field === 40) {
      const e = new Reader(r.bytes());
      const out = { kind: "error" as const, code: "", message: "", streamId: undefined as string | undefined };
      for (const [f] of e.fields()) {
        if (f === 1) out.code = text(e.bytes());
        else if (f === 2) out.message = text(e.bytes());
        else if (f === 4) out.streamId = text(e.bytes());
      }
      return out;
    }
  }
  return { kind: "other" };
}
