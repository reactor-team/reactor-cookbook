// The show style in a link (src/shared/vibe-link.ts): ?vibe= takes the name the picker shows, and the
// links people shared before it did still open in their style.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { VIBES } from "../src/shared/show.ts";
import { vibeFromParam, vibeParam } from "../src/shared/vibe-link.ts";

const keys = Object.keys(VIBES);

test("every style's link value is its name in the picker, in lower case, and opens that style", () => {
  for (const key of keys) {
    assert.equal(vibeParam(VIBES[key]), VIBES[key].label.toLowerCase());
    const link = new URL(`https://wikitv.test/wiki/Octopus?${new URLSearchParams({ vibe: vibeParam(VIBES[key]) })}`);
    assert.equal(vibeFromParam(link.searchParams.get("vibe"), VIBES), key);
  }
  assert.equal(new Set(keys.map((k) => vibeParam(VIBES[k]))).size, keys.length, "two styles share a name");
});

test("the links shared before the names still work", () => {
  for (const key of keys) assert.equal(vibeFromParam(key, VIBES), key);
});

test("capitals, spaces and hyphens don't matter, and an unknown name is no style", () => {
  for (const typed of ["Nature doc", "nature-doc", "NATURE_DOC", " naturedoc "]) assert.equal(vibeFromParam(typed, VIBES), "documentary");
  for (const typed of [null, "", "--", "nonsense", "constructor"]) assert.equal(vibeFromParam(typed, VIBES), null);
});

test("llms.txt lists every style by its link value", () => {
  const listed = readFileSync(new URL("../public/llms.txt", import.meta.url), "utf8").match(/\?vibe=(\S+)/)?.[1].split("|");
  assert.deepEqual(listed, keys.map((k) => new URLSearchParams({ v: vibeParam(VIBES[k]) }).toString().slice(2)));
});
