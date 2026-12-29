import { catchUps, GPUS, percentile, typicalChange, type Recording } from "./recording";

const NS = "http://www.w3.org/2000/svg";
const LIMIT = 2500;
const HEIGHT = 340;
const PAD = { left: 44, right: 16, top: 38, bottom: 56 };

function draw(name: string, attributes: Record<string, string | number>, text?: string) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}
const cell = (tag: "th" | "td", text: string) => {
  const node = document.createElement(tag);
  node.textContent = text;
  if (tag === "th") node.scope = "row";
  return node;
};

export function createMeasured(recording: Recording) {
  const chart = document.getElementById("chart")!;
  const tip = document.getElementById("chart-tip")!;
  const series = GPUS.map(gpu => {
    const sessions = recording.sessions.filter(session => session.gpu === gpu.id);
    const replies = sessions.flatMap(session => session.replies);
    return { ...gpu, times: catchUps(sessions), steps: replies.map(reply => reply[3]) };
  });
  const ms = (value: number) => Math.round(value).toLocaleString("en-US") + " ms";
  const percent = (value: number) => Math.round(value * 100) + "%";
  const share = (times: number[], limit: number) => times.filter(time => time <= limit).length / times.length;

  // The example is a real change from the test, the one nearest the B200's median.
  const b200 = series[0], example = typicalChange(recording, b200.id, "notebook", "both", percentile(b200.times, .5));
  const sheetRows = Math.ceil(recording.frames.length / recording.columns);
  for (const [id, frame] of [["shot-before", example.before], ["shot-after", example.after]] as const) {
    const { style } = document.getElementById(id)!;
    style.backgroundSize = `${recording.columns * 100}% ${sheetRows * 100}%`;
    style.backgroundPosition = `${frame % recording.columns / (recording.columns - 1) * 100}% ${Math.floor(frame / recording.columns) / (sheetRows - 1) * 100}%`;
  }
  document.getElementById("example-time")!.textContent = Math.round(example.time) + " ms";

  function render() {
    const width = chart.clientWidth;
    if (!width) return;
    const x = (time: number) => PAD.left + time / LIMIT * (width - PAD.left - PAD.right);
    const y = (value: number) => PAD.top + (1 - value) * (HEIGHT - PAD.top - PAD.bottom);
    const svg = draw("svg", { viewBox: `0 0 ${width} ${HEIGHT}`, width, height: HEIGHT, role: "img",
      "aria-label": "For each GPU, the share of 192 picture changes for which the model’s first correct list had arrived, by seconds since the new picture was sent. The table has the key values." });
    svg.append(draw("text", { x: 0, y: 14 }, width < 420 ? "Changes with a correct list so far" : "Picture changes with a correct list so far"));
    svg.append(draw("text", { x: (PAD.left + width - PAD.right) / 2, y: HEIGHT - 6, "text-anchor": "middle" }, "Seconds since the new picture was sent"));
    for (const value of [0, .5, 1]) {
      svg.append(draw("line", { class: "grid", x1: PAD.left, x2: width - PAD.right, y1: y(value), y2: y(value) }));
      svg.append(draw("text", { x: PAD.left - 8, y: y(value) + 4, "text-anchor": "end" }, value * 100 + "%"));
    }
    for (const time of width < 420 ? [0, 1000, 2000] : [0, 500, 1000, 1500, 2000, 2500]) {
      svg.append(draw("text", { x: x(time), y: HEIGHT - 32, "text-anchor": time === LIMIT ? "end" : "middle" }, time / 1000 + " s"));
    }
    for (const { id, name, times } of series) {
      let path = `M${x(0)} ${y(0)}`;
      times.forEach((time, index) => { path += `H${x(Math.min(time, LIMIT))}V${y((index + 1) / times.length)}`; });
      svg.append(draw("path", { class: "curve", "data-gpu": id, d: path + `H${x(LIMIT)}` }));
      // The faster curve is labeled on its left, the slower on its right, so neither crosses the other.
      const faster = id === "NVIDIA_B200", at = faster ? .6 : .4;
      svg.append(draw("text", { class: "name", x: x(percentile(times, at)) + (faster ? -10 : 12), y: y(at) + 5,
        "text-anchor": faster ? "end" : "start" }, name));
    }
    const soon = share(b200.times, 500), top = y(soon);
    svg.append(draw("line", { class: "mark", x1: x(500), x2: x(500), y1: top, y2: y(0) }));
    svg.append(draw("circle", { class: "dot", cx: x(500), cy: top, r: 4 }));
    if (width >= 420) svg.append(draw("text", { class: "name", x: x(500) + 10, y: top + 20 }, `${percent(soon)} by 0.5 s`));
    const cursor = draw("line", { class: "cursor", y1: PAD.top, y2: HEIGHT - PAD.bottom, visibility: "hidden" });
    svg.append(cursor);
    const hide = () => { tip.hidden = true; cursor.setAttribute("visibility", "hidden"); };
    svg.addEventListener("pointermove", event => {
      const at = event.clientX - svg.getBoundingClientRect().left;
      const time = Math.round((at - PAD.left) / (width - PAD.left - PAD.right) * LIMIT / 10) * 10;
      if (time < 0 || time > LIMIT) return hide();
      cursor.setAttribute("x1", String(x(time)));
      cursor.setAttribute("x2", String(x(time)));
      cursor.setAttribute("visibility", "visible");
      tip.replaceChildren(...[`Within ${time} ms`, ...series.map(item => `${item.name} ${percent(share(item.times, time))}`)]
        .map(line => { const row = document.createElement("span"); row.textContent = line; return row; }));
      tip.hidden = false;
      tip.style.left = Math.min(Math.max(at + 14, 0), width - 170) + "px";
    });
    svg.addEventListener("pointerleave", hide);
    chart.querySelector("svg")?.remove();
    chart.prepend(svg);
  }

  const rows: [string, (item: typeof series[number]) => string][] = [
    ["Typical time to a correct list", item => ms(percentile(item.times, .5))],
    ["Correct list within half a second", item => percent(share(item.times, 500))],
    ["Typical time in the model itself", item => ms(percentile(item.steps, .5))],
  ];
  document.getElementById("numbers")!.replaceChildren(...rows.map(([name, value]) => {
    const row = document.createElement("tr");
    row.append(cell("th", name), ...series.map(item => cell("td", value(item))));
    return row;
  }));
  new ResizeObserver(render).observe(chart);
}
