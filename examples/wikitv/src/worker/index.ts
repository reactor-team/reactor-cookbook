import { analyticsConfig, ingest } from "./analytics";
import { forgetKey, saveKey, status, token } from "./access";
import { report } from "./capacity";
import { card, episode, face, guard, image, languages, still } from "./api";
import { cleanLang } from "./article";
import { home } from "./home";
import { finishSignIn, signOut, startSignIn } from "./signin";
import { proxyWiki } from "./wiki";

export default {
  async fetch(req, env, ctx): Promise<Response> {
    const url = new URL(req.url);
    const { pathname } = url;
    // Optional: with your own domain, send page visits on any other host (workers.dev, www.) there.
    const canonical = (env as Env & { CANONICAL_HOST?: string }).CANONICAL_HOST;
    if (canonical && url.hostname !== canonical && !import.meta.env.DEV && (req.method === "GET" || req.method === "HEAD")) {
      return Response.redirect(`https://${canonical}${pathname}${url.search}`, 301);
    }
    // Wikipedia's search form submits to /w/index.php; everything else under /wiki/ is a page.
    // Only a search is shown here: /w/index.php is also Wikipedia's edit, history and log-in forms,
    // which post back to it, and those belong on Wikipedia (see the /w/ redirect below).
    if (pathname.startsWith("/wiki/") || (pathname === "/w/index.php" && url.searchParams.has("search"))) {
      if (req.method !== "GET" && req.method !== "HEAD") return new Response("Method not allowed", { status: 405 });
      return proxyWiki(req, url, import.meta.env.DEV, analyticsConfig(env));
    }
    // The site opens on its home page: ten articles worth watching, and a search for any other.
    if (pathname === "/") return home(url, import.meta.env.DEV, env, analyticsConfig(env));
    if (pathname === "/wiki") return Response.redirect(new URL(`/wiki/Main_Page${url.search}`, url).toString(), 302);
    // Who gets a video session (src/worker/access.ts), and whether a GPU is free (src/worker/capacity.ts).
    if (pathname === "/api/token") return token(req, env, ctx);
    if (pathname === "/api/status") return status(req, env);
    if (pathname === "/api/key" && req.method === "DELETE") return forgetKey();
    // Signing in with Reactor, for more free episodes (src/worker/signin.ts).
    if (pathname === "/api/signin") return req.method === "DELETE" ? signOut() : startSignIn(url, env);
    if (pathname === "/api/signin/back") return finishSignIn(req, url, env, ctx);
    if (pathname === "/api/languages") return languages(url);
    if (pathname === "/api/image") return image(url);
    if (pathname === "/api/card") return card(req, url, env, ctx);
    // The routes that run a language model, take a key or move a count: only for this site's own pages, and not without limit.
    if (pathname.startsWith("/api/") && req.method === "POST") {
      const refused = await guard(req, url, env);
      if (refused) return refused;
      if (pathname === "/api/episode") return episode(req, env, ctx);
      if (pathname === "/api/face") return face(req, env);
      if (pathname === "/api/still") return still(req, env, ctx);
      if (pathname === "/api/key") return saveKey(req);
      if (pathname === "/api/report") return report(req, env, ctx);
    }
    // Usage analytics, on their way to PostHog (only with POSTHOG_KEY; see src/worker/analytics.ts).
    if (pathname.startsWith("/ingest/")) return ingest(req, url, env);
    if (pathname.startsWith("/w/")) {
      // Other MediaWiki paths (edit, history, load.php) belong on Wikipedia itself.
      // cleanLang() keeps the host on wikipedia.org: `lang` is the visitor's text, and
      // "evil.example/" in its place would make this a redirect to any site.
      return Response.redirect(`https://${cleanLang(url.searchParams.get("lang"))}.wikipedia.org${pathname}${url.search}`, 302);
    }
    return env.ASSETS.fetch(req);
  },
} satisfies ExportedHandler<Env>;
