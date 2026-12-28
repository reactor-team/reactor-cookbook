// Checks the Worker on this machine.
//
//   pnpm smoke              mock Reactor, no key or GPU
//   pnpm smoke --live       one real session, through every demo, against a deployment that's ready
//   pnpm smoke --record <GPU> <model package version>
//                           the same. If all of it worked and the session closed, this saves what Chase
//                           got in src/chase-run.json, right or wrong, in place of any earlier one. The
//                           page then plays it when there's no session. The GPU and version go in as you
//                           typed them. Nothing here can check them, so compare them with your deployment.
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fetch as forward } from "miniflare";
import { fakeCamera, launch } from "./browser.mjs";
import { describeSource, saveRun, visitThenSave } from "./chase-run.mjs";
import { tour } from "./live-tour.mjs";
import { bundleWorker, startWorker } from "./local-worker.mjs";

const [option, gpu, version] = process.argv.slice(2);
assert.ok([undefined, "--live", "--record"].includes(option), "Use --live, --record or no option.");
assert.equal(process.argv.length, option === "--record" ? 5 : option ? 3 : 2, "--record needs the GPU and the model package's version, such as B200 0.7.0. Nothing else takes a value.");
// Checked before a session is spent on a mistake.
const source = option === "--record" ? describeSource(gpu, version) : undefined;
const real = Boolean(option);
const model = real ? process.env.REACTOR_MODEL?.trim() : "test/sensenova-decision-4b";
const key = real ? process.env.REACTOR_API_KEY : "mock-key";
assert.match(model ?? "", /^[a-z0-9][a-z0-9_-]*\/[a-z0-9][a-z0-9_-]*$/, "Set REACTOR_MODEL to the owner/name to test.");
assert.ok(key, "Set REACTOR_API_KEY in this process's environment.");

const bundle = await mkdtemp(join(tmpdir(), "sensenova-worker-"));

async function withWorker({ enabled = true, seconds, mock }, check) {
  const runtime = await startWorker(bundle, {
    bindings: {
      LIVE_ENABLED: String(enabled),
      REACTOR_MODEL: model,
      REACTOR_API_KEY: key,
      ...(seconds && { PRIVATE_SESSION_SECONDS: String(seconds) }),
    },
    outboundService: mock,
  });
  try {
    const url = new URL(await runtime.ready);
    url.hostname = "localhost";
    return await check(url);
  } finally {
    await runtime.dispose();
  }
}

const post = (url, origin = url.origin) => fetch(new URL("/api/join", url), {
  method: "POST", headers: { Origin: origin, "Sec-Fetch-Site": "same-origin" },
});

/** A visitor's connection to the line. `next` waits for a message of that type. */
async function connect(url, ticket, origin = url.origin) {
  const socket = new WebSocket(new URL("/api/line", url.href.replace("http", "ws")), { headers: { Origin: origin } });
  const heard = [];
  let wake = () => {};
  socket.onmessage = ({ data }) => { heard.push(data === "pong" ? { type: "pong" } : JSON.parse(data)); wake(); };
  await new Promise((done, fail) => { socket.onopen = done; socket.onerror = () => fail(new Error("Refused")); });
  const send = type => socket.send(JSON.stringify({ type, ticket }));
  send("hello");
  return { socket, send, async next(type) {
    const late = Date.now() + 8000;
    for (;;) {
      const at = heard.findIndex(message => message.type === type);
      if (at >= 0) return heard.splice(0, at + 1).at(-1);
      assert.ok(Date.now() < late, `No "${type}" from the line, only ${JSON.stringify(heard)}`);
      await Promise.race([new Promise(done => { wake = done; }), new Promise(done => setTimeout(done, 500))]);
    }
  } };
}

async function checkAdmission() {
  const open = new Set();
  let made = 0, most = 0;
  const mock = async request => {
    const { origin, pathname } = new URL(request.url);
    assert.equal(origin, "https://api.reactor.inc");
    if (pathname === "/tokens") {
      assert.equal(request.headers.get("Reactor-API-Key"), "mock-key");
      assert.deepEqual((await request.json()).authorization_details, [{
        type: "session",
        resources: { models: { match: [model] } },
        constraints: { max_sessions: 1, max_session_duration_seconds: 75 },
      }]);
      return Response.json({ jwt: "mock-token" });
    }
    if (request.method === "DELETE") {
      assert.equal(request.headers.get("Authorization"), "Bearer mock-key");
      open.delete(pathname.split("/").at(-1));
      return new Response(null, { status: 200 });
    }
    assert.deepEqual([pathname, request.headers.get("Authorization")], ["/sessions", "Bearer mock-token"]);
    open.add("session-" + ++made);
    most = Math.max(most, open.size);
    return Response.json({ session_id: "session-" + made }, { status: 201 });
  };
  await withWorker({ mock }, async url => {
    assert.equal((await post(url, "https://other.example")).status, 403);
    await assert.rejects(connect(url, "none", "https://other.example"), "Another site's page could connect to the line");
    const replies = await Promise.all(Array.from({ length: 3 }, () => post(url)));
    for (const reply of replies) assert.deepEqual([reply.status, reply.headers.get("Cache-Control")], [200, "no-store"]);
    const visitors = [];
    for (const reply of replies) visitors.push(await connect(url, (await reply.json()).ticket));
    const [first, second, third] = visitors;
    assert.equal((await first.next("called")).seconds, 30);
    assert.equal((await second.next("waiting")).place, 1);
    assert.equal((await third.next("waiting")).place, 2);
    first.socket.send("ping");
    await first.next("pong");
    assert.equal((await (await fetch(new URL("/api/config", url))).json()).ahead, 3);
    first.send("start");
    assert.deepEqual(await first.next("started"), { type: "started", jwt: "mock-token", sessionId: "session-1", model, sessionSeconds: 60 });
    first.send("leave");
    await second.next("called");
    assert.equal(open.size, 0, "The next visitor was called before the session ended");
    // This one's browser closes. Nothing is said, and the turn still passes on.
    second.send("start");
    await second.next("started");
    second.socket.close();
    await new Promise(done => setTimeout(done, 7000));
    await third.next("called");
    assert.deepEqual([made, most, open.size], [2, 1, 0]);
    third.send("leave");
  });
  await withWorker({ enabled: false }, async url => {
    assert.equal((await (await fetch(new URL("/api/config", url))).json()).live, false);
    assert.equal((await post(url)).status, 503);
    await assert.rejects(connect(url, "none"));
    for (const path of ["/", "/cookbook", "/benchmark", "/kit/replies.json", "/video/results.jsonl", "/cartons/replies.json", "/sensenova-cookbook.zip"]) {
      const response = await fetch(new URL(path, url));
      assert.equal(response.status, 200, path);
      assert.ok(!Buffer.from(await response.arrayBuffer()).includes(key), "The key reached a public file");
    }
  });
  console.log("Passed origin, the line, turns, a closed browser, offline and public file checks.");
}

async function checkLive() {
  const browser = await launch();
  try {
    let confirm;
    const closed = new Promise(done => { confirm = done; });
    // The Worker's own requests, passed on as they are, to see Reactor confirm the end of the session.
    const pass = async request => {
      const ends = request.method === "DELETE" && new URL(request.url).pathname.startsWith("/sessions/");
      const response = await forward(request);
      if (ends && response.ok) confirm(true);
      return response;
    };
    await withWorker({ seconds: 240, mock: pass }, async url => {
      const page = await browser.newPage();
      await page.addInitScript(fakeCamera);
      await page.goto(url.href + "?demo=camera");
      if (source) console.log(`Recording as ${source.gpu} with model package ${source.model_package}. That's what you typed, and this script can't check it.`);
      await visitThenSave(async () => {
        try { return await tour(page); } catch (error) {
          const shot = join(tmpdir(), `sensenova-smoke-${Date.now()}.png`);
          await page.screenshot({ path: shot }).then(() => console.log("The page as it was: " + shot), () => {});
          throw error;
        }
      }, async () => {
        if (await page.locator("#stop").isVisible()) await page.locator("#stop").click();
        await page.locator("#start:enabled").waitFor({ timeout: 15_000 });
        assert.ok(await Promise.race([closed, new Promise(done => setTimeout(done, 5000, false))]), "Reactor did not confirm that the session closed.");
      }, async run => {
        if (!source) return;
        await saveRun("src/chase-run.json", source, run);
        console.log("Saved src/chase-run.json. Build the page again to see it.");
      });
    });
    console.log("Passed a hosted session. The deployment is still running, so scale it to zero if you've finished with it.");
  } finally {
    await browser.close();
  }
}

try {
  bundleWorker(bundle);
  if (option === "--live" || option === "--record") await checkLive();
  else await checkAdmission();
} finally {
  await rm(bundle, { recursive: true, force: true });
}
