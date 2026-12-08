import { useEffect, useRef } from "react";

/** Old-TV snow, drawn small and scaled up so it costs nothing. */
export function Static({ faint = false }: { faint?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const w = (canvas.width = 160);
    const h = (canvas.height = 90);
    const img = ctx.createImageData(w, h);
    let raf = 0;
    let frame = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      if (frame++ % 2) return;
      for (let i = 0; i < img.data.length; i += 4) {
        const v = (Math.random() * 255) | 0;
        img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
        img.data[i + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, []);
  return <canvas ref={ref} className="wtv-static" style={{ opacity: faint ? 0.18 : 0.32 }} aria-hidden="true" />;
}
