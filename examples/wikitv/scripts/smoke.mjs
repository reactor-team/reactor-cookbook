// Check that a running WikiTV works end to end, without opening a browser.
//   npm run smoke                          # http://localhost:5173 (npm run dev)
//   npm run smoke -- https://your.workers.dev
// Exit code 0 means every check passed. It opens no video session (no GPU time),
// but it does mint one session token and run the planner and the director once.

const base = (process.argv[2] ?? "http://localhost:5173").replace(/\/$/, "");
let failed = 0;

async function check(name, fn) {
  const started = Date.now();
  try {
    const note = await fn();
    console.log(`ok    ${name} (${((Date.now() - started) / 1000).toFixed(1)}s)${note ? ` - ${note}` : ""}`);
    return true;
  } catch (error) {
    failed += 1;
    console.log(`FAIL  ${name}: ${error instanceof Error ? error.message : error}`);
    return false;
  }
}

function expect(condition, message) {
  if (!condition) throw new Error(message);
}

let plan = null;

await check("root opens Wikipedia's Main Page", async () => {
  const res = await fetch(`${base}/`, { redirect: "manual" });
  expect(res.status === 302, `expected 302, got ${res.status}`);
  expect((res.headers.get("location") ?? "").includes("/wiki/Main_Page"), `redirects to ${res.headers.get("location")}`);
});

await check("article page is proxied with the client injected", async () => {
  const html = await (await fetch(`${base}/wiki/Octopus`)).text();
  expect(html.includes('id="wtv-data"'), "no #wtv-data block: the Worker did not rewrite the page");
  expect(/"watchable":true/.test(html), "the page is not marked watchable");
  expect(/<script type="module" src="[^"]*(wtv-client\.js|main\.tsx)">/.test(html), "the client script is not injected");
});

await check("session token (REACTOR_API_KEY)", async () => {
  const res = await fetch(`${base}/api/token`);
  const data = await res.json();
  expect(res.ok && typeof data.jwt === "string", data.error ?? `status ${res.status}`);
});

await check("planner (/api/plan)", async () => {
  const res = await fetch(`${base}/api/plan`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ slug: "Octopus", vibe: "documentary" }),
  });
  const data = await res.json();
  expect(res.ok && data.plan?.chapters?.length >= 3, data.error ?? `status ${res.status}`);
  plan = data.plan;
  const fallback = data.model === "@cf/openai/gpt-oss-20b" ? " (the Workers AI fallback: see README, Change the LLM)" : "";
  const kept = data.cached ? " (from the cache: the planner was not called)" : "";
  return `"${plan.show}", ${plan.chapters.length} chapters, written by ${data.model}${fallback}${kept}`;
});

if (plan) {
  await check("director (/api/director)", async () => {
    const chapter = plan.chapters[0];
    const res = await fetch(`${base}/api/director`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        title: "Octopus",
        show: plan.show,
        format: plan.format,
        bible: plan.bible,
        voice: plan.voice,
        chapter,
        number: 1,
        total: plan.chapters.length,
        recent: [],
        clip: { kind: "t2va" },
      }),
    });
    const data = await res.json();
    expect(res.ok && typeof data.prompt === "string", data.error ?? `status ${res.status}`);
    expect(data.prompt.includes("<d>[English]"), "the prompt has no spoken line");
    expect(typeof plan.voice === "string", "the plan has no voice");
    expect(data.prompt.includes(plan.voice.trim().replace(/[.,;:\s]+$/, "")), "the prompt does not repeat the plan's voice");
    if (!chapter.host) expect(data.prompt.includes("says in an off-screen voiceover"), "an off-screen line is not marked as a voiceover");
  });
}

if (plan) {
  await check("script editor (/api/script)", async () => {
    const res = await fetch(`${base}/api/script`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        title: "Octopus",
        serious: false,
        vibe: "documentary",
        show: plan.show,
        format: plan.format,
        voice: plan.voice,
        story: plan.story,
        chapters: plan.chapters.map((c, i) => ({ title: c.title, beat: c.beat, line: c.line, dark: c.dark, host: c.host, fact: plan.facts?.[i] })),
      }),
    });
    const data = await res.json();
    expect(res.ok && Array.isArray(data.order) && data.order.length === plan.chapters.length, data.error ?? `status ${res.status}`);
    expect(data.order[0] === 0 && data.lines[0] === plan.chapters[0].line, "chapter 1 moved or changed");
    return `${(data.ms / 1000).toFixed(1)}s on ${data.model}`;
  });
}

console.log(failed ? `\n${failed} check(s) failed against ${base}` : `\nAll checks passed against ${base}`);
process.exit(failed ? 1 : 0);
