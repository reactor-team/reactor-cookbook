/**
 * The picture on the stage. Every demo is drawn on one canvas, and in a live session that canvas is
 * the video track. So the model gets the picture the page shows, and changing demos never needs a
 * new session. The page hides one strip along the bottom, where the turn tag goes.
 */
export interface Source {
  /** The picture's size, or undefined while it has nothing to show. */
  size(): [width: number, height: number] | undefined;
  draw(ctx: CanvasRenderingContext2D, width: number, height: number): void;
  /** Moves the scene on. Called before each drawing with the time since the last. */
  tick?(ms: number): void;
  /** Drawn as often as the screen refreshes. The track still sends 15 pictures a second. */
  smooth?: boolean;
}

export const FPS = 15;

/**
 * Draws the turn tag that the model package reads: one magenta square, then eight for the number's
 * bits, lowest first. It's laid out on a 448 by 336 frame and scales with the picture.
 */
export function drawTag(ctx: Pick<CanvasRenderingContext2D, "fillStyle" | "fillRect">, width: number, height: number, turn: number) {
  const wide = width / 28, high = height / 21;
  for (let square = 0; square <= 8; square++) {
    ctx.fillStyle = square === 0 ? "#ff00ff" : turn >> square - 1 & 1 ? "#ffffff" : "#000000";
    ctx.fillRect(Math.round(square * wide), Math.floor(height - high), Math.ceil(wide), Math.ceil(high) + 1);
  }
}

/** `awake` says whether a drawn scene should move, which it needn't while nobody can see it.
 * `onPaint` runs after each regular drawing. */
export function createProgram(canvas: HTMLCanvasElement, awake: () => boolean, onPaint: () => void) {
  const ctx = canvas.getContext("2d")!;
  let source: Source | undefined;
  let turn: number | undefined;
  let timer: number | undefined, request = 0, last = 0;

  function paint() {
    const size = source?.size();
    // Until the new picture is ready the canvas stays black and untagged, so this page never puts a
    // new tag on an old picture.
    if (!source || !size) return;
    const [width, height] = size;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      // The page shows the picture without its last twenty-first, where the tag goes.
      canvas.parentElement!.style.setProperty("--ratio", String(width / height * 21 / 20));
    }
    source.draw(ctx, width, height);
    if (turn !== undefined) drawTag(ctx, width, height, turn);
  }

  function regular(now: number) {
    if (source?.smooth) request = requestAnimationFrame(regular);
    // A frame's own time can be a little before the clock that started this.
    const ms = Math.max(0, now - last);
    last = now;
    if (!awake()) return;
    source?.tick?.(ms);
    paint();
    onPaint();
  }

  return {
    paint,
    show(next: Source | undefined) {
      if (next !== source) {
        source = next;
        ctx.fillStyle = "#0b0b0a";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }
      clearInterval(timer);
      cancelAnimationFrame(request);
      last = performance.now();
      // Drawing again sends a frame even if the picture is still. With no source, nothing is sent.
      if (source?.smooth) request = requestAnimationFrame(regular);
      else if (source) timer = window.setInterval(() => regular(performance.now()), 1000 / FPS);
      paint();
    },
    mark(next: number | undefined) { turn = next; paint(); },
    stream: () => canvas.captureStream(FPS),
  };
}

/** A camera, at its own shape and at most `most` pixels on its long side. */
export function moving(video: HTMLVideoElement, most: number): Source {
  return {
    size() {
      const { videoWidth: width, videoHeight: height, readyState } = video;
      if (!width || !height || readyState < 2) return undefined;
      const scale = Math.min(1, most / Math.max(width, height));
      return [Math.round(width * scale / 2) * 2, Math.round(height * scale / 2) * 2];
    },
    draw: (ctx, width, height) => ctx.drawImage(video, 0, 0, width, height),
  };
}
