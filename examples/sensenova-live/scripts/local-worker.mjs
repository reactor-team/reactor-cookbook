// Runs worker.ts on this machine in Cloudflare's own runtime.
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Miniflare, convertV4MiniflareOptions } from "miniflare";

export const app = fileURLToPath(new URL("../", import.meta.url));

/** Builds the Worker into `folder` without signing in or deploying. */
export function bundleWorker(folder) {
  const require = createRequire(import.meta.url);
  const wrangler = require.resolve("wrangler/package.json");
  const { REACTOR_API_KEY: _, ...env } = process.env;
  execFileSync(process.execPath, [join(dirname(wrangler), require(wrangler).bin.wrangler), "deploy", "--dry-run", "--outdir", folder], {
    cwd: app, env: { ...env, WRANGLER_SEND_METRICS: "false", WRANGLER_LOG_PATH: join(folder, "wrangler.log") }, stdio: "pipe",
  });
}

/** The runtime's options for a built Worker, on a free loopback port. Without
 * `storage`, it forgets its session limits when it stops. */
export async function workerOptions(folder, { bindings, outboundService, storage }) {
  return {
    ...convertV4MiniflareOptions({
      name: "sensenova-local",
      host: "127.0.0.1",
      modules: true,
      script: await readFile(join(folder, "worker.js"), "utf8"),
      compatibilityDate: "2026-12-24",
      durableObjects: { ADMISSION: { className: "Admission", useSQLite: true } },
      assets: { directory: join(app, "dist"), binding: "ASSETS", run_worker_first: ["/api/*"], routerConfig: { has_user_worker: true } },
      bindings,
      ...(outboundService ? { outboundService } : {}),
    }),
    ...(storage ? { resourcePersistencePath: storage } : {}),
  };
}

export const startWorker = async (folder, options) => new Miniflare(await workerOptions(folder, options));
