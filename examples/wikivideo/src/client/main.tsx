import { createRoot } from "react-dom/client";
import type { PageData } from "../shared/show";
import { App } from "./App";
import css from "./client.css?inline";
import font from "@fontsource/vt323/index.css?inline";

const style = document.createElement("style");
style.id = "wv-style";
style.textContent = font + css;
document.head.append(style);

const data = JSON.parse(document.getElementById("wv-data")?.textContent ?? "null") as PageData | null;
const root = document.getElementById("wv-root");
if (data && root) createRoot(root).render(<App page={data} />);
