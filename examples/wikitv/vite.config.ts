import { defineConfig } from "vite";
import { cloudflare } from "@cloudflare/vite-plugin";

// One build: the Worker (proxy + API) and the browser bundles. The client
// that gets injected into Wikipedia pages has a fixed name so the Worker can
// reference it; the landing page is a normal Vite entry.
export default defineConfig({
  plugins: [cloudflare()],
  environments: {
    client: {
      build: {
        rollupOptions: {
          input: { landing: "tonight.html", client: "src/client/main.tsx" },
          output: {
            entryFileNames: (chunk) => (chunk.name === "client" ? "assets/wtv-client.js" : "assets/[name]-[hash].js"),
          },
        },
      },
    },
  },
});
