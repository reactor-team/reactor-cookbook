// Checks that relative links in Markdown files lead to a file inside `root`,
// and that a link to a heading finds that heading.
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";

const slug = heading => heading.trim().toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, "").replace(/\s/g, "-");

export function brokenLinks(root, files) {
  const broken = [];
  for (const file of files) {
    const text = readFileSync(join(root, file), "utf8").replace(/^```[\s\S]*?^ *```/gm, "");
    for (const [, target] of text.matchAll(/\]\(([^)\s]+)\)/g)) {
      if (/^[a-z]+:/i.test(target)) continue;
      const [path, anchor] = target.split("#");
      const destination = path ? resolve(root, dirname(file), path) : join(root, file);
      const outside = relative(root, destination).startsWith("..");
      const found = !outside && existsSync(destination) && (!anchor || !destination.endsWith(".md") ||
        [...readFileSync(destination, "utf8").matchAll(/^#+ (.+)$/gm)].some(([, heading]) => slug(heading) === anchor));
      if (!found) broken.push(`${file}: ${target}`);
    }
  }
  return broken;
}
