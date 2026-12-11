import { useEffect, useState } from "react";
import type { Vibe } from "../shared/show";

/**
 * A hundred Wikipedia articles people are curious about, for the prints on the
 * end card. Each is the exact title of an English article that has a lead
 * picture. Change the list to change what a finished episode offers next: keep
 * to subjects that make a good show, and leave out the ones WikiTV would play
 * as a serious documentary (wars, disasters, illness).
 */
// prettier-ignore
export const TOPICS = [
  // Animals and plants
  "Octopus", "Tardigrade", "Axolotl", "Mantis shrimp", "Platypus", "Turritopsis dohrnii", "Honey badger", "Narwhal", "Capybara", "Bowerbird",
  "Leafcutter ant", "Slime mold", "Venus flytrap", "Bioluminescence", "Electric eel", "Lyrebird", "Naked mole-rat", "Pangolin", "Quokka", "Greenland shark",
  // Space
  "Black hole", "Voyager Golden Record", "Neutron star", "Europa (moon)", "Olympus Mons", "Pale Blue Dot", "International Space Station", "Apollo 11",
  "Great Red Spot", "Titan (moon)", "Fermi paradox", "Wow! signal",
  // The Earth
  "Mariana Trench", "Aurora", "Darvaza gas crater", "Giant's Causeway", "Salar de Uyuni", "Socotra", "Antelope Canyon", "Catatumbo lightning", "Dead Sea",
  "Mount Everest", "Ball lightning", "Blood Falls", "Richat Structure", "Sailing stones",
  // History and mysteries
  "Emu War", "Antikythera mechanism", "Voynich manuscript", "Rosetta Stone", "Library of Alexandria", "Terracotta Army", "Göbekli Tepe", "Nazca lines",
  "Stonehenge", "Moai", "Tulip mania", "Emperor Norton", "Roman concrete", "Silk Road", "Machu Picchu", "Mary Celeste",
  // Science and ideas
  "Schrödinger's cat", "Double-slit experiment", "Fibonacci sequence", "Mandelbrot set", "Monty Hall problem", "Birthday problem", "Placebo", "Periodic table",
  "Aerogel", "Absolute zero", "Synesthesia", "Conway's Game of Life", "Fata Morgana (mirage)",
  // Inventions and games
  "Rubik's Cube", "Enigma machine", "Morse code", "Printing press", "Tetris", "Lego", "Chess", "Velcro", "Post-it note", "Microwave oven", "Hot air balloon", "Theremin",
  // Food and culture
  "Chocolate", "Coffee", "Honey", "Sushi", "Pizza", "Saffron", "Vanilla", "Popcorn", "Fugu", "Durian", "Origami", "Kintsugi", "The Great Wave off Kanagawa",
];

/** How many prints the end card shows, and how many topics are asked about to fill them. */
const SHOWN = 5;
const ASKED = 9;

type Topic = { title: string; href: string; picture: string };
type Page = { title: string; missing?: boolean; thumbnail?: { source: string }; langlinks?: { title: string }[] };

/**
 * A few topics at random, each with its picture: one request to Wikipedia's
 * API, from the browser. In another language the same request asks for each
 * article's title there, and a topic that language has no article on is left out.
 */
async function pickTopics(lang: string, vibe: Vibe, except: string): Promise<Topic[]> {
  const titles = TOPICS.filter((t) => t !== except)
    .map((t) => ({ t, at: Math.random() }))
    .sort((a, b) => a.at - b.at)
    .slice(0, ASKED)
    .map((x) => x.t);
  const there = lang === "en" ? null : { prop: "pageimages|langlinks", lllang: lang, lllimit: "max" };
  const query = new URLSearchParams({ action: "query", format: "json", formatversion: "2", origin: "*", redirects: "1", titles: titles.join("|"), prop: "pageimages", piprop: "thumbnail", pithumbsize: "320", pilimit: "max", ...there });
  const res = await fetch(`https://en.wikipedia.org/w/api.php?${query}`);
  const pages = ((await res.json()) as { query?: { pages?: Page[] } }).query?.pages ?? [];
  const link = new URLSearchParams({ watch: "tv", vibe });
  if (lang !== "en") link.set("lang", lang);
  return pages
    .flatMap((p) => {
      const title = there ? p.langlinks?.[0]?.title : p.title;
      const picture = p.thumbnail?.source;
      return title && picture && !p.missing ? [{ title, picture, href: `/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}?${link}` }] : [];
    })
    .slice(0, SHOWN);
}

/** The end card's prints: what to watch next. Nothing is shown until the pictures' addresses arrive, or if they never do. */
export function Topics({ lang, vibe, except }: { lang: string; vibe: Vibe; except: string }) {
  const [topics, setTopics] = useState<Topic[]>([]);
  useEffect(() => {
    let wanted = true;
    pickTopics(lang, vibe, except).then((t) => wanted && setTopics(t), () => {});
    return () => {
      wanted = false;
    };
  }, [lang, vibe, except]);
  if (!topics.length) return null;
  return (
    <div className="wtv-topics">
      {topics.map((t, i) => (
        <a key={t.href} className="wtv-print" href={t.href} title={`Watch ${t.title}`} style={{ "--wtv-tilt": `${(((i * 5) % 7) - 3) * 0.9}deg` } as React.CSSProperties}>
          <span className="wtv-print-exposure" aria-hidden="true">
            <img src={t.picture} alt="" />
          </span>
          <span className="wtv-print-title">{t.title}</span>
        </a>
      ))}
    </div>
  );
}
