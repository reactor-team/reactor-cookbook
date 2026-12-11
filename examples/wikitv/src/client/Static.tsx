import { useEffect, useRef } from "react";

/** How far, in snow pixels, the picture of snow reaches past the screen on every side, so it can be moved around (see wtv-snow in client.css). */
const PAD = 48;
/** How many screen pixels one pixel of snow covers: coarse, like the real thing. */
const PIXEL = 4;

/** One picture of snow. Snow comes in streaks: a row's brightness carries along it. */
function drawSnow(canvas: HTMLCanvasElement, w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const img = new ImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    let carry = Math.random();
    for (let x = 0; x < w; x++) {
      carry = 0.55 * carry + 0.45 * Math.random();
      const v = (40 + carry * 200) | 0;
      const i = (y * w + x) * 4;
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = Math.min(255, v + 18);
      d[i + 3] = 255;
    }
  }
  canvas.getContext("2d")!.putImageData(img, 0, 0);
}

/**
 * Old-TV snow on the TV's screen, with scanlines and a slow hum bar. The snow
 * is one picture, drawn once and big enough for the whole window; a CSS
 * animation (wtv-snow) jumps it to another place 25 times a second, which
 * reads as fresh noise. The browser's compositor runs that animation, so the
 * snow keeps an even beat while the page is busy planning the episode. Moved
 * from script on every frame, it stuttered whenever frames came unevenly.
 */
export function Static({ faint = false }: { faint?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (ref.current) drawSnow(ref.current, Math.ceil(window.innerWidth / PIXEL) + 2 * PAD, Math.ceil(window.innerHeight / PIXEL) + 2 * PAD);
  }, []);
  return (
    <div className="wtv-static" style={{ opacity: faint ? 0.18 : 0.32 }} aria-hidden="true">
      <canvas ref={ref} />
      <i className="wtv-static-hum" />
      <i className="wtv-static-lines" />
    </div>
  );
}
