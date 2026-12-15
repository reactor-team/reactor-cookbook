import { createRoot } from "react-dom/client";
import type { PageData } from "../shared/show";
import { App } from "./App";
import { startAnalytics } from "./analytics";

// The script the Worker adds to every Wikipedia page. The app's styles are not in it: client.css is a
// stylesheet of its own, linked from the page's head (headTags() in src/worker/wiki.ts), so the page is
// drawn right the first time, before this has run.

const data = JSON.parse(document.getElementById("wtv-data")?.textContent ?? "null") as PageData | null;
const root = document.getElementById("wtv-root");
if (data) startAnalytics(data.analytics, { page_kind: data.watchable ? "article" : "wiki", article: data.watchable ? data.title : null, lang: data.lang, mobile_view: data.mobile });
if (data && root) createRoot(root).render(<App page={data} />);
