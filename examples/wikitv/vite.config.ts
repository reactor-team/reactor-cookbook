import { defineConfig } from "vite";
import { cloudflare } from "@cloudflare/vite-plugin";

// One build: the Worker (proxy + API) and what the browser loads. The Worker writes the pages, so the
// files it links to have fixed names: the script it adds to Wikipedia's pages (wtv-client.js), the home
// page's (wtv-home.js) and the stylesheet both kinds of page share (wtv-client.css).
const FIXED = ["wtv-client", "wtv-home"];
export default defineConfig({
  plugins: [cloudflare()],
  environments: {
    client: {
      build: {
        rollupOptions: {
          input: { "wtv-client": "src/client/main.tsx", "wtv-home": "src/client/home.ts", "wtv-styles": "src/client/client.css" },
          output: {
            entryFileNames: (chunk) => (FIXED.includes(chunk.name) ? "assets/[name].js" : "assets/[name]-[hash].js"),
            assetFileNames: (asset) => (asset.names.some((n) => n === "wtv-styles.css") ? "assets/wtv-client.css" : "assets/[name]-[hash][extname]"),
          },
        },
      },
    },
  },
});
