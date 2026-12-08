import "@fontsource/vt323/index.css";
import "./landing.css";

const PICKS: [slug: string, blurb: string, vibe: string][] = [
  ["Octopus", "Three hearts, blue blood, zero chill", "documentary"],
  ["Great_Emu_War", "Australia vs. birds. Birds won.", "news"],
  ["Tardigrade", "Survives space. Looks like a sofa.", "trailer"],
  ["Toast_(food)", "Bread, but with a plot twist", "infomercial"],
  ["Black_hole", "Not even light gets out of this one", "kids"],
  ["Roman_concrete", "2,000 years old, still no cracks", "history"],
  ["Platypus", "Designed by committee", "documentary"],
  ["Eiffel_Tower", "Was meant to be temporary", "auto"],
];

document.getElementById("host")!.textContent = location.host;
document.getElementById("picks")!.innerHTML = PICKS.map(
  ([slug, blurb, vibe], i) => `<li><a class="pick" href="/wiki/${slug}?watch=1&vibe=${vibe}">
    <span class="pick-time">${20 + Math.floor(i / 2)}:${i % 2 ? "30" : "00"}</span>
    <span class="pick-title">${slug.replace(/_\(.*\)$/, "").replace(/_/g, " ")}</span>
    <span class="pick-blurb">${blurb}</span></a></li>`,
).join("");

document.getElementById("search")!.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = (document.getElementById("q") as HTMLInputElement).value.trim();
  if (!text) return;
  const m = text.match(/(?:https?:\/\/)?(?:([a-z-]+)\.)?(?:m\.)?wikipedia\.org\/wiki\/([^?#]+)/i);
  if (m) {
    const lang = m[1] && m[1] !== "www" ? m[1].toLowerCase() : "en";
    location.href = `/wiki/${m[2]}${lang !== "en" ? `?lang=${lang}` : ""}`;
    return;
  }
  location.href = `/wiki/Special:Search?search=${encodeURIComponent(text)}&go=Go`;
});
