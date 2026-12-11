import { useEffect, useRef } from "react";
import { drawSnow, moveSnow, SNOW_PAD, SNOW_PIXEL } from "./signal";

/**
 * Old-TV snow on the TV's screen: the same streaky snow, scanlines and slow hum
 * bar as the page tuning in (signal.ts), so the two read as one signal. The snow
 * is drawn once and only moved each frame, so it costs next to nothing.
 */
export function Static({ faint = false }: { faint?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    // Big enough for the whole window, so it covers the screen at any size.
    drawSnow(canvas, Math.ceil(window.innerWidth / SNOW_PIXEL) + 2 * SNOW_PAD, Math.ceil(window.innerHeight / SNOW_PIXEL) + 2 * SNOW_PAD);
    let raf = 0;
    const tick = () => {
      moveSnow(canvas);
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, []);
  return (
    <div className="wtv-static" style={{ opacity: faint ? 0.18 : 0.32 }} aria-hidden="true">
      <canvas ref={ref} />
      <i className="wtv-static-hum" />
      <i className="wtv-static-lines" />
    </div>
  );
}
