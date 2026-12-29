// The recording that `pnpm smoke --record` makes of Chase: what it holds, and when it may be saved.
import assert from "node:assert/strict";
import { rename, rm, writeFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { fits, RULES } from "../src/chase.ts";

/** The GPU and version come from whoever runs the script. This checks how they're written, not that they're true. */
export function describeSource(gpu, version, recorded = new Date()) {
  assert.match(gpu ?? "", /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$/, "Give the GPU's name, such as B200.");
  assert.match(version ?? "", /^\d+\.\d+\.\d+$/, "Give the model package's version, such as 0.7.0.");
  return { gpu, model_package: version, recorded: recorded.toISOString(),
    note: "Whoever made the recording typed in the GPU and model package version. The script didn't check them." };
}

/** Throws unless the run is whole, and each score is the one its own bounds give. Wrong answers are fine. */
export function checkRun({ frames, answers }) {
  assert.ok(frames.length > 1 && answers.length, "The run is empty");
  frames.forEach((frame, at) => {
    assert.ok(frame.length === 3 && frame.every(Number.isFinite) && (!at || frame[0] >= frames[at - 1][0]), `Frame ${at} is broken`);
  });
  answers.forEach(({ at, frame, choice, probability, inference_ms, right, elapsed, from, to }, index) => {
    const where = `Answer ${index}`;
    assert.ok([at, probability, inference_ms, elapsed, from, to].every(Number.isFinite) && ["left", "right", "fire", "wait"].includes(choice), `${where} is broken`);
    assert.ok(frames[frame] && at >= frames[frame][0] && from <= to && (!index || at >= answers[index - 1].at), `${where} doesn't fit its frame`);
    assert.equal(right, fits(choice, from, to), `${where} has a score that its own bounds don't give`);
  });
}

/** Closes the session however the visit went, and saves only if both went well. The first failure is the one that's thrown. */
export async function visitThenSave(visit, close, save) {
  let run, failure;
  try { run = await visit(); } catch (error) { failure = { error }; }
  try { await close(); } catch (error) {
    if (!failure) throw error;
    console.error("The session may still be open. Closing it failed too: " + error.message);
  }
  if (failure) throw failure.error;
  await save(run);
}

/** Puts the whole file in place at once, so a build never finds half of one. */
export async function saveRun(file, source, run) {
  checkRun(run);
  const draft = join(dirname(file), `.${basename(file)}.${process.pid}`);
  try {
    await writeFile(draft, JSON.stringify({ source, rules: RULES, ...run }) + "\n");
    await rename(draft, file);
  } finally { await rm(draft, { force: true }); }
}
