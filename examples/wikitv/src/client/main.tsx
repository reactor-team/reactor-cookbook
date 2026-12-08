import { createRoot } from "react-dom/client";
import type { PageData } from "../shared/show";
import { App } from "./App";
import css from "./client.css?inline";
import font from "@fontsource/vt323/index.css?inline";

const style = document.createElement("style");
style.id = "wtv-style";
style.textContent = font + css;
document.head.append(style);

const data = JSON.parse(document.getElementById("wtv-data")?.textContent ?? "null") as PageData | null;
const root = document.getElementById("wtv-root");
if (data && root) createRoot(root).render(<App page={data} />);
