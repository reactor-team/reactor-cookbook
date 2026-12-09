// Usage analytics with PostHog, only when the Worker has a POSTHOG_KEY (see
// src/worker/analytics.ts). Without one, posthog-js is never downloaded and
// track() does nothing.
//
// Each Wikipedia page is a full page load, so the pageview PostHog sends on
// load is the visit. Everything else is a named event from track():
//
//   episode_started     Watch was pressed            { source, vibe }
//   episode_on_air      the first picture is up      { seconds_to_picture, chapters, serious }
//   episode_ended       the last chapter played      { chapters, seconds }
//   episode_failed      planning or the signal broke { message, stage }
//   episode_closed      the viewer turned it off     { chapters_aired, chapters, seconds, ended }
//   read_along_toggled  big screen ⇄ read along      { mode }
//   episode_downloaded  the video was saved
//   episode_shared      a way to share was used      { method }
//   vibe_changed        the show style was picked    { vibe }
//   featured_watched    Watch on the Main Page
//   remix_opened / remix_action                      { action }
//   reactor_clicked     a "powered by Reactor" link  { placement }
//
// Every event also carries the page it happened on: article, lang, mobile_view.

import type { PageData } from "../shared/show";

type PostHog = (typeof import("posthog-js"))["default"];

let client: Promise<PostHog | null> = Promise.resolve(null);

export function startAnalytics(page: PageData) {
  const config = page.analytics;
  if (!config) return;
  client = import("posthog-js")
    .then(({ default: posthog }) => {
      posthog.init(config.key, {
        api_host: config.apiHost,
        ui_host: config.uiHost,
        defaults: "2026-08-30",
        // One pageview per page load. Removing ?watch with replaceState is not a new page.
        capture_pageview: true,
        // Anonymous visitors only: nobody signs in, so no person profiles.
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
      posthog.register({ article: page.watchable ? page.title : null, lang: page.lang, mobile_view: page.mobile });
      return posthog;
    })
    .catch(() => null);
}

/** Send one event. Never throws and never waits: analytics must not get in the episode's way. */
export function track(event: string, properties?: Record<string, unknown>) {
  void client.then((posthog) => posthog?.capture(event, properties));
}
