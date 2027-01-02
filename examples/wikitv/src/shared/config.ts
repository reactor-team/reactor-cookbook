// The settings a fork changes first. Everything here is read by both the
// Worker (src/worker/) and the browser client (src/client/), so keep it plain
// data: no secrets, nothing that only exists in one of the two runtimes.

export const APP = {
  /** The app's name: in the footer credit, the Remix panel and a downloaded episode's file name. */
  name: "WikiTV",
  /**
   * The station's name, spelled out beside the mark: in the bar, the header logo and
   * the corner of a downloaded episode (which also prints the site's address under it, so a
   * shared video says where to watch more). It also ends every tab's title. The mark itself is
   * drawn in src/shared/mark.ts. A copy puts its own name here.
   */
  station: "WikiTV",
  /** Where "View the code" and the agent prompt point. Change it to your fork. */
  sourceUrl: "https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikitv",
  /** `npx degit <this> my-app` copies just this example out of the cookbook. */
  degitPath: "reactor-team/reactor-cookbook/examples/wikitv",
  /**
   * Wikimedia asks every client to identify itself with a contact URL.
   * Change this to your own site or repository before you deploy.
   */
  userAgent: "WikiTV/1.0 (https://television.wiki; https://github.com/reactor-team/reactor-cookbook/tree/main/examples/wikitv)",
  /** Who made it. Shown at the bottom of the Remix panel. A fork adds its own names. */
  credits: [
    { name: "Alberto Taiuti", url: "https://github.com/snowzurfer" },
    { name: "Tom Krcha", url: "https://github.com/tomkrcha0" },
  ],
} as const;

/** Pacing of an episode. See docs/EPISODES.md for how these interact. */
export const EPISODE = {
  /**
   * Fewest and most chapters in an episode. Each chapter is one clip, as long
   * as its line takes to say (`clipSeconds()` in src/shared/show.ts, usually 12
   * to 15 seconds), so an episode is 60 to 90 seconds: short enough to watch to
   * the end and send to a friend. With more room the planner stops telling one
   * story and tours the article's sections.
   */
  minChapters: 5,
  maxChapters: 6,
  /**
   * Most parts an article is told in. An episode is one short story; when the
   * planner finds another whole story in the article, the end card offers it as
   * the next part, planned and filmed as an episode (and video session) of its own.
   */
  maxParts: 3,
  /** Clips kept queued (being built or built) ahead of the one on air. */
  clipsAhead: 2,
  /** How many of the latest prompts the director sees, for continuity. */
  recentPrompts: 3,
} as const;

/**
 * Two separate things. Who gets a video session: `freeEpisodes` to `keyDays` (src/worker/access.ts).
 * And what a viewer who is let in sees when Reactor has no GPU free: the rest (src/worker/capacity.ts,
 * and openSession() in src/client/Episode.tsx).
 */
export const ACCESS = {
  /**
   * Episodes a visitor may start a day on your account. After that the TV asks for their own
   * Reactor API key, and their episodes run on their account. 0 for no limit. The Worker's
   * FREE_EPISODES variable overrides it (and turns the limit on in local dev, where it is off).
   */
  freeEpisodes: 5,
  /**
   * Episodes one address (an IPv4 address, or an IPv6 network) may start a day on your account, whatever
   * its cookies say. A visitor's own count is a cookie, which a script can leave out; this one is kept
   * by the Worker, in the EPISODES store. Several people share an address (a home, an office, a phone
   * network), so it is higher than `freeEpisodes`: set it to the same number for a strict limit.
   */
  freeEpisodesPerAddress: 100,
  /**
   * More free episodes a day, on your account, for a visitor who signs in with Reactor (or makes a
   * Reactor account, which is free). They come after the free ones, and are counted per person in the
   * EPISODES store, whatever their cookies or address say (src/worker/signin.ts). Signing in also
   * needs the SIGN_IN_CLIENT_ID and SIGN_IN_CLIENT_SECRET secrets. 0 turns it off.
   */
  signedInEpisodes: 10,
  /** How long a sign-in lasts in the visitor's browser. */
  signInDays: 30,
  /** How long pages say the site is busy after Reactor last had no GPU free. */
  busySeconds: 180,
  /**
   * With no GPU free, the TV waits this many seconds and asks again, once per entry, before it gives up.
   * Each attempt counts against the account's sessions per minute, so keep the list short and the waits long.
   */
  retrySeconds: [10, 20],
  /** A GPU usually comes in a few seconds. After this many the TV says it is waiting for one, and after `giveUpSeconds` it gives up. */
  slowSeconds: 20,
  giveUpSeconds: 90,
  /**
   * The longest a free video session (one on your account) may stay open, in minutes. Reactor closes it
   * then, whatever the page is doing: a tab left open on Pause would otherwise hold its GPUs, at your
   * cost, for hours. Someone still watching loses the signal and can start again. A visitor who is signed
   * in with Reactor gets `signedInSessionMinutes`; one on their own key pays for it, and has no limit here.
   */
  freeSessionMinutes: 10,
  signedInSessionMinutes: 60,
  /** How long a visitor's own Reactor key is kept in their browser. */
  keyDays: 90,
} as const;

/** Links back to Reactor, tagged so Reactor can see where visits come from. */
export function reactorUrl(placement: string): string {
  return `https://reactor.inc/?utm_source=wikitv&utm_medium=app&utm_campaign=powered_by&utm_content=${placement}`;
}

/** Where a visitor makes a Reactor account and an API key. */
export function reactorKeysUrl(): string {
  return "https://reactor.inc/dashboard?utm_source=wikitv&utm_medium=app&utm_campaign=own_key";
}

/** Cloudflare's one-click deploy: copies the code into the visitor's GitHub and deploys it to their account. */
export function deployUrl(): string {
  return `https://deploy.workers.cloudflare.com/?url=${APP.sourceUrl}`;
}

/** The prompt the Remix panel copies, for the visitor's coding agent. */
export function agentPrompt(siteUrl: string): string {
  return `I want my own copy of ${APP.name} (${siteUrl}), the app that turns Wikipedia articles into live TV episodes with Pika H3 Flex on Reactor.

1. Copy the code into a new folder: npx degit ${APP.degitPath} my-${APP.name.toLowerCase()}
2. Read AGENTS.md in that folder and follow its "Fork and deploy" playbook: install, add my Reactor API key to .dev.vars, run it locally and check it with npm run smoke.
3. Then help me change it the way I describe below, and ask me before you deploy it to my Cloudflare account.

What I want to change:`;
}
