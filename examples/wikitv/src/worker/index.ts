import { director, face, image, plan, token } from "./api";
import { serveShare, shareApi, sweepShares } from "./share";
import { proxyWiki } from "./wiki";

export default {
  async fetch(req, env): Promise<Response> {
    const url = new URL(req.url);
    const { pathname } = url;
    // Optional: with your own domain, send page visits on any other host (workers.dev, www.) there.
    const canonical = (env as Env & { CANONICAL_HOST?: string }).CANONICAL_HOST;
    if (canonical && url.hostname !== canonical && !import.meta.env.DEV && (req.method === "GET" || req.method === "HEAD")) {
      return Response.redirect(`https://${canonical}${pathname}${url.search}`, 301);
    }
    // Wikipedia's search form submits to /w/index.php; everything else under /wiki/ is a page.
    if (pathname.startsWith("/wiki/") || pathname === "/w/index.php") {
      if (req.method !== "GET" && req.method !== "HEAD") return new Response("Method not allowed", { status: 405 });
      return proxyWiki(req, url, import.meta.env.DEV);
    }
    // The site opens on Wikipedia's own front page, so it is Wikipedia from the first screen.
    if (pathname === "/" || pathname === "/wiki") return Response.redirect(new URL(`/wiki/Main_Page${url.search}`, url).toString(), 302);
    if (pathname === "/api/token") return token(req, env);
    if (pathname === "/api/plan" && req.method === "POST") return plan(req, env);
    if (pathname === "/api/director" && req.method === "POST") return director(req, env);
    if (pathname === "/api/image") return image(url);
    if (pathname === "/api/face" && req.method === "POST") return face(req, env);
    if (pathname === "/api/share" || pathname.startsWith("/api/share/")) return shareApi(req, env, url);
    // A shared episode: its page, video and poster picture.
    if (pathname.startsWith("/s/")) return serveShare(req, env, url);
    if (pathname.startsWith("/w/")) {
      // Other MediaWiki paths (edit, history, load.php) belong on Wikipedia itself.
      return Response.redirect(`https://${url.searchParams.get("lang") ?? "en"}.wikipedia.org${pathname}${url.search}`, 302);
    }
    return env.ASSETS.fetch(req);
  },
  /** The daily cron: delete shared episodes after their 30 days. */
  async scheduled(_controller, env, ctx): Promise<void> {
    ctx.waitUntil(sweepShares(env));
  },
} satisfies ExportedHandler<Env>;
