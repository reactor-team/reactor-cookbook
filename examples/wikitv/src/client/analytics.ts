// Usage analytics with PostHog, only when the Worker has a POSTHOG_KEY (see
// src/worker/analytics.ts). Without one, posthog-js is never downloaded and
// track() does nothing.
//
// Each page is a full page load, so the pageview PostHog sends on load is the
// visit: the home page too, which has no other events. Everything else is a
// named event from track():
//
//   episode_started     Watch was pressed            { source, vibe }
//   episode_on_air      the first picture is up      { seconds_to_picture, chapters, serious }
//   episode_ended       the last chapter played      { chapters, seconds }
//   episode_failed      planning or the signal broke { message, stage }
//   episode_refused     no episode could start       { reason: signin | limit | busy | key | funds }
//   episode_retried     Try again after a refusal, or Keep watching with a key  { vibe }
//   gate_shown          the TV asked the viewer to sign in, or for their own Reactor key  { reason }
//   signin_started      Sign in with Reactor was pressed
//   signed_in           the viewer came back from Reactor signed in (never who they are)
//   signin_failed       the viewer came back from Reactor not signed in  { reason: denied | failed }
//   signed_out          Sign out of Reactor, in the TV's menu
//   key_added           the viewer added their Reactor key (never the key itself)  { reason }
//   episode_closed      the TV went off: once for each episode it tuned in (the one episode_started opened, and each
//                       one started in its place by a new style, the next part or another try)  { by, on_air, ended, chapters_aired, chapters, seconds }
//                         by: off_key           the TV's off key, Esc or Back
//                             next_episode      a topic or the next article was picked on the TV
//                             next_part         skipped ahead to the article's next part
//                             style_changed     another show style was picked on the TV
//                             language_changed  another language was picked on the TV
//                             retried           Try again, or Keep watching with a key, after a refusal
//                             link              a link in the article was followed in read-along
//                             left_page         the tab was closed or reloaded, or the address changed
//                         on_air: a picture was shown; ended: the last chapter had played
//   episode_paused      Pause was pressed            { chapter }
//   read_along_toggled  big screen ⇄ read along      { mode }
//   episode_downloaded  the video was saved
//   episode_shared      a way to share was used      { method }
//   vibe_changed        the show style was picked    { vibe }
//   language_changed    another language was picked  { from, to }
//   next_part_joined    the next part is planned, waiting for Continue        { part, vibe }
//   next_part_started   a part starts as an episode of its own (skipped to, or Continue after the session closed)  { part, vibe }
//   next_article_joined after the last part, a related article is planned, waiting for Continue  { vibe, serious }
//   part_ended          a part ended and the TV asks whether to go on       { part, vibe }
//   part_continued      Continue at the break, in the same session          { part, next_article, vibe }
//   break_timed_out     nobody answered at the break: the session closed    { part, vibe }
//   featured_watched    Watch on the Main Page
//   remix_opened / remix_action                      { action }
//   reactor_clicked     a "powered by Reactor" link  { placement }
//
// Every event also carries the page it happened on (page_kind: home | article | wiki, and on
// Wikipedia's pages article, lang, mobile_view) and the show style picked at the time (vibe).

import type { Analytics } from "../shared/show";

type PostHog = (typeof import("posthog-js"))["default"];

let client: Promise<PostHog | null> = Promise.resolve(null);

/** `config`: where PostHog is, or null when analytics are off. `context` goes on every event from this page. */
export function startAnalytics(config: Analytics | null | undefined, context: Record<string, unknown>) {
  if (!config) return;
  client = import("posthog-js")
    .then(({ default: posthog }) => {
      posthog.init(config.key, {
        api_host: config.apiHost,
        ui_host: config.uiHost,
        defaults: "2026-08-30",
        // One pageview per page load. Removing ?watch with replaceState is not a new page.
        capture_pageview: true,
        // Anonymous visitors only, so no person profiles. Signing in with Reactor doesn't change that:
        // analytics are never told who a visitor is.
        person_profiles: "identified_only",
        respect_dnt: true,
        // The named events above say what people do. Click autocapture on a
        // Wikipedia page is mostly article links, which the pageviews already show.
        autocapture: false,
        capture_dead_clicks: false,
        // A Wikipedia page is a large DOM and the episode is a live video:
        // recordings would be heavy and show little. Remove this to allow them.
        disable_session_recording: true,
      });
      // Before the pageview goes out (PostHog sends it a moment after init), so it carries these too.
      posthog.register(context);
      return posthog;
    })
    .catch(() => null);
}

/** Why an episode closed, as analytics name it. */
export type ClosedBy = "off_key" | "next_episode" | "next_part" | "style_changed" | "language_changed" | "retried" | "link" | "left_page";

// The TV is about to go off for a reason the code that ends it knows: App.tsx starting it again,
// a link the viewer pressed. Episode.tsx reads it when the TV does go off, within a few seconds.
let closingReason: { by: ClosedBy; at: number } | null = null;
export function closingBy(by: ClosedBy) {
  closingReason = { by, at: Date.now() };
}
export function takeClosingBy(): ClosedBy | null {
  const reason = closingReason;
  closingReason = null;
  return reason && Date.now() - reason.at < 5000 ? reason.by : null;
}

/** Put `context` on every event from now on: the show style, which the viewer can change. */
export function setContext(context: Record<string, unknown>) {
  void client.then((posthog) => posthog?.register(context));
}

/**
 * Send one event. Never throws and never waits: analytics must not get in the episode's way.
 * `leaving`: the page is going away, so the event is handed to the browser to send after it has gone.
 */
export function track(event: string, properties?: Record<string, unknown>, leaving = false) {
  // In `npm run dev` every event is also written to the console, with or without a PostHog key.
  if (import.meta.env.DEV) console.debug(`track ${event} ${JSON.stringify(properties ?? {})}`);
  void client.then((posthog) => posthog?.capture(event, properties, leaving ? { transport: "sendBeacon" } : undefined));
}
