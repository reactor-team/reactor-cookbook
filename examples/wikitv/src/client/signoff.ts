// Knowing when the episode has really ended. `clip_finished` means the last
// clip has been sent, not seen: the network can still hold a couple of
// seconds of it. So after the last clip is sent, watch what actually plays,
// and end once the picture has stopped changing and the sound has gone quiet.

const W = 32;
const H = 18;

/**
 * Resolves once the picture has held still and the sound has stayed quiet for
 * `quietMs`, or after `maxMs` whatever happens.
 */
export async function untilStill(video: HTMLVideoElement | null, audio: MediaStreamTrack | null, quietMs = 500, maxMs = 4000): Promise<void> {
  const start = performance.now();
  let lastChange = start;

  // The picture, sampled tiny: a held frame (or black) reads as no change.
  const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  if (ctx) {
    ctx.canvas.width = W;
    ctx.canvas.height = H;
  }
  let prev: Uint8ClampedArray | null = null;

  // The sound, through an analyser that isn't connected to the speakers.
  let ac: AudioContext | null = null;
  let analyser: AnalyserNode | null = null;
  let samples: Float32Array<ArrayBuffer> | null = null;
  if (audio?.readyState === "live") {
    try {
      ac = new AudioContext();
      analyser = ac.createAnalyser();
      analyser.fftSize = 1024;
      ac.createMediaStreamSource(new MediaStream([audio])).connect(analyser);
      samples = new Float32Array(analyser.fftSize);
    } catch {
      ac = null;
    }
  }

  try {
    for (;;) {
      await new Promise((r) => setTimeout(r, 50));
      const now = performance.now();
      if (now - start >= maxMs) return;
      let changed = false;

      if (video && ctx && video.readyState >= 2) {
        ctx.drawImage(video, 0, 0, W, H);
        const px = ctx.getImageData(0, 0, W, H).data;
        if (prev) {
          let diff = 0;
          for (let i = 0; i < px.length; i += 4) diff += Math.abs(px[i] - prev[i]) + Math.abs(px[i + 1] - prev[i + 1]) + Math.abs(px[i + 2] - prev[i + 2]);
          // Mean change per channel, out of 255. Codec noise on a held frame is 0.
          if (diff / (W * H * 3) > 1.5) changed = true;
        } else changed = true;
        prev = px;
      }

      if (analyser && samples && ac?.state === "running") {
        analyser.getFloatTimeDomainData(samples);
        let sum = 0;
        for (const v of samples) sum += v * v;
        // About -40 dBFS: narration, music and room tone are all above it.
        if (Math.sqrt(sum / samples.length) > 0.01) changed = true;
      }

      if (changed) lastChange = now;
      else if (now - lastChange >= quietMs) return;
    }
  } finally {
    void ac?.close();
  }
}
