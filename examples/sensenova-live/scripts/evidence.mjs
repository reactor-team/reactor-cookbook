// Reads the recorded benchmark in ../benchmark and checks it as it goes.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { crc32, deflateSync } from "node:zlib";

export const WIDTH = 448, HEIGHT = 336;
export const benchmark = new URL("../benchmark/", import.meta.url);
export const read = path => readFileSync(new URL(path, benchmark), "utf8");
export const sha256 = (data, encoding = "hex") => createHash("sha256").update(data).digest(encoding);

export const captures = ["start-01-b200", "start-02-rtx", "start-03-b200", "start-04-rtx"]
  .map(start => ({ start, ...JSON.parse(read(`captures/${start}/capture.json`)) }));
export const names = Object.keys(captures[0].fixtures).sort();
assert.equal(names.length, 32);
// The hash of the protocol as it was fixed. The copy here leaves out where each GPU ran, so its own hash differs.
const protocol = JSON.parse(read("results/verification.json")).protocol_sha256;
for (const capture of captures) assert.equal(capture.protocol_sha256, protocol, `${capture.start} used another protocol`);

/** The RGB pixels that were sent to the model, checked against every capture. */
export function pixels(name) {
  assert.ok(names.includes(name), `Unknown frame ${name}`);
  const rgb = execFileSync("unzip", ["-p", fileURLToPath(new URL("fixtures-rgb.zip", benchmark)), `${name}.rgb`],
    { maxBuffer: 1 << 24 });
  assert.equal(rgb.length, WIDTH * HEIGHT * 3);
  for (const capture of captures) {
    assert.equal(capture.fixtures[name].sha256, sha256(rgb), `${name} differs from ${capture.start}`);
  }
  return rgb;
}

/** RGB rows with the filter byte PNG puts in front of each one. */
export function pngRows(width, height, rgb) {
  const rows = Buffer.alloc(height * (width * 3 + 1));
  for (let y = 0; y < height; y++) rgb.copy(rows, y * (width * 3 + 1) + 1, y * width * 3, (y + 1) * width * 3);
  return rows;
}

export function png(width, height, rgb, level) {
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const framed = Buffer.alloc(body.length + 8);
    framed.writeUInt32BE(data.length, 0);
    body.copy(framed, 4);
    framed.writeUInt32BE(crc32(body), body.length + 4);
    return framed;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"), chunk("IHDR", header),
    chunk("IDAT", deflateSync(pngRows(width, height, rgb), { level })), chunk("IEND", Buffer.alloc(0))]);
}
