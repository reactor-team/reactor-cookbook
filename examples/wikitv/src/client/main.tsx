import { createRoot } from "react-dom/client";
import type { PageData } from "../shared/show";
import { App } from "./App";
import { startAnalytics } from "./analytics";
import css from "./client.css?inline";
import vt323 from "@fontsource/vt323/index.css?inline";
import geist from "@fontsource-variable/geist/index.css?inline";
import geistMono from "@fontsource-variable/geist-mono/index.css?inline";
import newsreader from "@fontsource-variable/newsreader/index.css?inline";
import caveat from "@fontsource-variable/caveat/index.css?inline";

const font = vt323 + geist + geistMono + newsreader + caveat;

const style = document.createElement("style");
style.id = "wtv-style";
style.textContent = font + css;
document.head.append(style);

// In `npm run dev`, a style edit swaps in place instead of reloading the page,
// so an episode on screen keeps playing.
if (import.meta.hot) {
  import.meta.hot.accept("./client.css?inline", (mod) => {
    if (mod) style.textContent = font + (mod.default as string);
  });
}

const data = JSON.parse(document.getElementById("wtv-data")?.textContent ?? "null") as PageData | null;
const root = document.getElementById("wtv-root");
if (data) startAnalytics(data);
if (data && root) createRoot(root).render(<App page={data} />);
