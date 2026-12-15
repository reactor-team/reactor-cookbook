// What WikiTV owes Wikipedia. Article text is CC BY-SA 4.0: a copy or an adaptation (an episode is
// one) links to the article, credits its authors (the page history is the accepted way), names the
// license, says it was changed, and is shared under the same license. Wikimedia's Terms of Use,
// section 7, and https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content say how.
//
// "Wikipedia" is the Wikimedia Foundation's trademark: name it to say where the text comes from,
// never as WikiTV's own name or tag line, and keep the line that WikiTV is not theirs.

import { APP } from "./config";

export const LICENSE = { name: "CC BY-SA 4.0", url: "https://creativecommons.org/licenses/by-sa/4.0/" } as const;

/** Said wherever a reader could take WikiTV for Wikipedia itself. */
export const INDEPENDENT = `${APP.station} is independent, and not affiliated with or endorsed by Wikipedia or the Wikimedia Foundation.`;

function title(slug: string): string {
  return encodeURIComponent(slug.replace(/ /g, "_")).replace(/%2F/g, "/").replace(/%3A/g, ":");
}

/** The article on Wikipedia itself. */
export function articleUrl(slug: string, lang: string): string {
  return `https://${lang}.wikipedia.org/wiki/${title(slug)}`;
}

/** The article's history: the list of the people who wrote it. */
export function historyUrl(slug: string, lang: string): string {
  return `https://${lang}.wikipedia.org/w/index.php?title=${title(slug)}&action=history`;
}

/** The credit a downloaded episode carries in its corner, so it keeps it wherever it is shared. */
export function creditLine(articleTitle: string): string {
  return `From the Wikipedia article “${articleTitle}” · ${LICENSE.name}`;
}

/**
 * Whether a picture is on Wikimedia Commons, which holds only free files. A file kept on one
 * Wikipedia edition (upload.wikimedia.org/wikipedia/en/…) is often non-free: a poster, a logo or a
 * cover that Wikipedia shows under fair use, which doesn't carry over to a copy elsewhere. Only
 * Commons pictures are shown to the video model.
 */
export function isCommons(src: string | null | undefined): src is string {
  return !!src && /^(?:https:)?\/\/(?:upload|thumb)\.wikimedia\.org\/wikipedia\/commons\//.test(src);
}
