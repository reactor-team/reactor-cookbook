// Packs this folder's source into dist/sensenova-cookbook.zip. It reads nothing
// outside the folder, so a copy of the app builds the same download. The model
// isn't included, so the zip can't hold an old copy of it.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync } from "node:fs";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import { brokenLinks } from "./links.mjs";

const app = fileURLToPath(new URL("../", import.meta.url));
const output = join(app, "dist");
const folders = ["benchmark", "docs", "public", "scripts", "src"];
// Named one by one, so a private file such as .dev.vars can't slip in.
const files = [
  ".dev.vars.example", ".gitignore", "LICENSE", "NOTICE", "README.md", "index.html", "mise.toml", "package.json",
  "pnpm-lock.yaml", "pnpm-workspace.yaml", "queue.ts", "tsconfig.json", "tsconfig.worker.json", "worker.ts", "wrangler.jsonc",
];

mkdirSync(output, { recursive: true });
const temporary = mkdtempSync(join(output, ".cookbook-download-"));
const staged = join(temporary, "sensenova-live");

try {
  mkdirSync(staged);
  // A missing file stops the build here.
  for (const file of files) cpSync(join(app, file), join(staged, file));
  for (const folder of folders) {
    cpSync(join(app, folder), join(staged, folder), { recursive: true, filter: path =>
      basename(path) === ".assetsignore" || !(basename(path).startsWith(".") || basename(path) === "__pycache__") });
  }
  // Compiled Python holds the path of the folder it was built in.
  assert.ok(!readdirSync(staged, { recursive: true }).some(file => file.endsWith(".pyc")), "Compiled Python in the download");
  const pages = readdirSync(staged, { recursive: true }).filter(file => file.endsWith(".md"));
  assert.ok(pages.includes("README.md") && pages.includes(join("benchmark", "README.md")));
  assert.deepEqual(brokenLinks(staged, pages), [], "Broken links in the download");

  const zip = join(temporary, "download.zip");
  execFileSync("zip", ["-q", "-X", "-r", zip, "sensenova-live"], { cwd: temporary });
  renameSync(zip, join(output, "sensenova-cookbook.zip"));
  console.log("Created dist/sensenova-cookbook.zip");
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
