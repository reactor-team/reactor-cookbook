import { createRoot } from "react-dom/client";
import type { Analytics, PageData } from "../shared/show";
import { App } from "./App";
import { startAnalytics } from "./analytics";
import css from "./client.css?inline";

// No web fonts: like Wikipedia, the app sets its type in the reader's own system faces
// (Georgia for headings, the system sans for everything else; see client.css).
const style = document.createElement("style");
style.id = "wtv-style";
style.textContent = css;
document.head.append(style);

// In `npm run dev`, a style edit swaps in place instead of reloading the page,
// so an episode on screen keeps playing.
if (import.meta.hot) {
  import.meta.hot.accept("./client.css?inline", (mod) => {
    if (mod) style.textContent = mod.default as string;
  });
}

const data = JSON.parse(document.getElementById("wtv-data")?.textContent ?? "null") as PageData | null;
const root = document.getElementById("wtv-root");
if (data) startAnalytics(data.analytics, { page_kind: data.watchable ? "article" : "wiki", article: data.watchable ? data.title : null, lang: data.lang, mobile_view: data.mobile });
// The home page has no app on it, only this: its visits are counted too (src/worker/home.ts).
const home = JSON.parse(document.getElementById("wtv-home-data")?.textContent ?? "null") as { analytics: Analytics | null } | null;
if (home) startAnalytics(home.analytics, { page_kind: "home", article: null });
if (data && root) createRoot(root).render(<App page={data} />);
