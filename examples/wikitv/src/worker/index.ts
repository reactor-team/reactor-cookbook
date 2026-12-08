import { director, face, image, plan, token } from "./api";
import { proxyWiki } from "./wiki";

export default {
  async fetch(req, env): Promise<Response> {
    const url = new URL(req.url);
    const { pathname } = url;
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
    if (pathname.startsWith("/w/")) {
      // Other MediaWiki paths (edit, history, load.php) belong on Wikipedia itself.
      return Response.redirect(`https://${url.searchParams.get("lang") ?? "en"}.wikipedia.org${pathname}${url.search}`, 302);
    }
    return env.ASSETS.fetch(req);
  },
} satisfies ExportedHandler<Env>;
