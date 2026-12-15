// The home page's script, and all of it: the page is written by the Worker (src/worker/home.ts) and
// styled by the stylesheet, so this only counts the visit. The Worker adds it to the page only when
// analytics are on (a POSTHOG_KEY secret); without one the home page runs no script at all.

import type { Analytics } from "../shared/show";
import { startAnalytics } from "./analytics";

const home = JSON.parse(document.getElementById("wtv-home-data")?.textContent ?? "null") as { analytics: Analytics | null } | null;
if (home) startAnalytics(home.analytics, { page_kind: "home", article: null });
