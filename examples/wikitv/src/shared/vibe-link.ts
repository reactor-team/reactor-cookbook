// The show style in a link: ?vibe= takes the name the picker shows, in lower case ("animated", "nature doc",
// "sci-fi"). It is made from the label, so the two are always the same. Inside the app, and in what it stores,
// a style goes by its key in VIBES (show.ts) instead.

/** What `?vibe=` says for a show style. In an address a space is written "+" (?vibe=nature+doc). */
export const vibeParam = (style: { label: string }): string => style.label.toLowerCase();

const bare = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

/**
 * The show style a link asks for, or null if there is none of that name. Capitals, spaces and hyphens don't
 * matter, for links typed by hand, and a style's key works too: links had those (?vibe=kids) before the names.
 */
export function vibeFromParam<V extends string>(asked: string | null, styles: Record<V, { label: string }>): V | null {
  const name = bare(asked ?? "");
  if (!name) return null;
  const keys = Object.keys(styles) as V[];
  return keys.find((k) => bare(styles[k].label) === name) ?? keys.find((k) => k === name) ?? null;
}
