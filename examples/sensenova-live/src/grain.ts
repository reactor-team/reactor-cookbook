/** The light behind the page: one broad arc of fine sand on mostly empty ground. This is decoration.
 * Every grain looks up the light a little way off from where it lies, some much further than others,
 * so the arc's outer edge crumbles into cool dust and its inside goes warm. */

export interface Arc {
  /** The oval whose rim is lit, in CSS pixels: its center, then its two radii. */
  oval: [x: number, y: number, across: number, down: number];
  /** How far the oval is turned, in radians. */
  turn?: number;
  /** Dark sand on white, instead of light on black. */
  paper?: boolean;
  gain?: number;
  /** Where the words are, as a rounded box: its center, then half its width and height. The grain stays dark behind them, and along the header. */
  words?: [x: number, y: number, across: number, down: number];
}

const CORNERS = `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }`;

const GRAIN = `#version 300 es
precision highp float;
precision highp int;
uniform vec2 size;
uniform float scale, time, turn, gain;
uniform vec4 oval, words;
uniform bool paper;
out vec4 color;

vec3 random(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3(v >> 8u) / 16777216.;
}
float bell(float x, float at, float wide) { x = (x - at) / wide; return exp(-x * x); }
/* How bright the light is at each depth inside the rim: dust outside, a bright body, then a slow fade. */
float light(float depth) {
  float body = depth < .06 ? bell(depth, .06, .062) : .12 + .88 * bell(depth, .06, .17);
  return body * clamp(1. - (depth - .3) / .2, 0., 1.);
}
vec3 ramp(float x, vec3 a, vec3 b, vec3 c, vec3 d) {
  return x < .3 ? mix(a, b, x / .3) : x < .65 ? mix(b, c, (x - .3) / .35) : mix(c, d, (x - .65) / .35);
}
void main() {
  // A grain is about one CSS pixel wide, and always a whole number of the screen's own.
  float grain = max(1., floor(scale * 1.2));
  vec2 drift = floor(time * vec2(5, -3) * scale);
  vec2 cell = floor((vec2(gl_FragCoord.x, size.y * scale - gl_FragCoord.y) - drift) / grain);
  vec3 a = random(uvec3(ivec3(cell, 1) + 65536)), b = random(uvec3(ivec3(cell, 2) + 65536));
  vec2 place = ((cell + .5) * grain + drift) / scale;
  float way = a.x * 6.2832, far = min(18., size.x / 45.) * sqrt(-log(1. - a.y * .999)) * (1. + 3.4 * pow(a.z, 5.));
  vec2 from = place + far * vec2(cos(way), sin(way)) - oval.xy;
  from = vec2(from.x * cos(turn) + from.y * sin(turn), from.y * cos(turn) - from.x * sin(turn));
  float bend = sin(from.x / 310. + time * .11) + sin(from.y / 270. - from.x / 520. - time * .08);
  float depth = 1. - length(from / oval.zw) + .018 * bend;

  vec2 near = pow(abs((place - words.xy) / words.zw), vec2(4));
  float open = words.z > 0. ? smoothstep(1.2, 1.9, pow(near.x + near.y, .25)) * smoothstep(52., 96., place.y) : 1.;
  float lit = light(depth) * gain * mix(.2, 1., open);
  if (paper) lit *= sqrt(lit);
  float shine = lit * (1.5 - 1.05 * b.x) - (1. - lit) * .24 * b.x;
  if (shine < .02) { color = vec4(0); return; }
  // Behind words, no grain gets brighter than this.
  shine = min(shine, mix(.27, 1., open));

  bool warm = b.y < .06 + .3 * clamp((depth - .12) / .2, 0., 1.), cool = b.y > .93 - .62 * clamp((.05 - depth) / .07, 0., 1.);
  color.a = 1.;
  if (paper) color.rgb = warm ? ramp(shine, vec3(1), vec3(.86, .76, .6), vec3(.6, .48, .28), vec3(.23, .16, .07))
    : cool ? ramp(shine, vec3(1), vec3(.75, .8, .85), vec3(.42, .5, .58), vec3(.06, .1, .15))
    : ramp(shine, vec3(1), vec3(.75, .74, .69), vec3(.36, .35, .3), vec3(.02));
  else color.rgb = warm ? ramp(shine, vec3(.03), vec3(.32, .25, .16), vec3(.72, .61, .46), vec3(1, .91, .77))
    : cool ? ramp(shine, vec3(.03), vec3(.21, .3, .41), vec3(.57, .68, .8), vec3(.95, .97, 1))
    : ramp(shine, vec3(.03), vec3(.29, .27, .18), vec3(.68, .65, .47), vec3(1, .99, .94));
}`;

/** Draws arcs into any number of canvases from one WebGL context, or nothing where there isn't one. */
function createPen() {
  const gl = document.createElement("canvas").getContext("webgl2", { antialias: false });
  if (!gl) return;
  const program = gl.createProgram();
  for (const [kind, source] of [[gl.VERTEX_SHADER, CORNERS], [gl.FRAGMENT_SHADER, GRAIN]] as const) {
    const shader = gl.createShader(kind)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return;
  gl.useProgram(program);
  const at = (name: string) => gl.getUniformLocation(program, name);
  const places = { size: at("size"), scale: at("scale"), time: at("time"), turn: at("turn"), gain: at("gain"), oval: at("oval"), words: at("words"), paper: at("paper") };

  return (canvas: HTMLCanvasElement, { oval, turn = 0, paper = false, gain = 1, words = [0, 0, 0, 0] }: Arc, seconds: number) => {
    const wide = canvas.clientWidth, high = canvas.clientHeight, scale = Math.min(2, devicePixelRatio);
    const across = Math.round(wide * scale), down = Math.round(high * scale), sheet = gl.canvas as HTMLCanvasElement;
    if (!across || !down) return;
    if (sheet.width < across) sheet.width = across;
    if (sheet.height < down) sheet.height = down;
    if (canvas.width !== across) canvas.width = across;
    if (canvas.height !== down) canvas.height = down;
    gl.viewport(0, 0, across, down);
    gl.uniform2f(places.size, wide, high);
    gl.uniform1f(places.scale, scale);
    gl.uniform1f(places.time, seconds);
    gl.uniform1f(places.turn, turn);
    gl.uniform1f(places.gain, gain);
    gl.uniform4f(places.oval, ...oval);
    gl.uniform4f(places.words, ...words);
    gl.uniform1i(places.paper, Number(paper));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const ink = canvas.getContext("2d")!;
    ink.clearRect(0, 0, across, down);
    ink.drawImage(sheet, 0, sheet.height - down, across, down, 0, 0, across, down);
  };
}

const FRAME_MS = 66;

/** Keeps each canvas's arc moving while it's on the screen. `moving` is false while the visitor has
 * paused the page. With reduced motion, an arc is drawn once for each size. */
export function createGrain(arcs: [HTMLCanvasElement, (wide: number, high: number) => Arc][], moving = () => true) {
  const pen = createPen();
  if (!pen) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const seen = new Set<Element>(), drawn = new Map<Element, string>();
  const watcher = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) isIntersecting ? seen.add(target) : seen.delete(target);
  });
  for (const [canvas] of arcs) watcher.observe(canvas);

  let last = 0, seconds = 20;
  function tick(now: number) {
    requestAnimationFrame(tick);
    if (now - last < FRAME_MS) return;
    const still = reduced.matches || !moving();
    if (!still) seconds += Math.min(now - last, 200) / 1000;
    last = now;
    for (const [canvas, arc] of arcs) {
      if (!seen.has(canvas)) continue;
      const wide = canvas.clientWidth, high = canvas.clientHeight, shape = [wide, high, devicePixelRatio].join();
      if (still && drawn.get(canvas) === shape) continue;
      pen!(canvas, arc(wide, high), seconds);
      drawn.set(canvas, shape);
    }
  }
  requestAnimationFrame(tick);
}
