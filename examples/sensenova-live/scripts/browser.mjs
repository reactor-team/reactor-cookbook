import { chromium } from "playwright";

/** Set PLAYWRIGHT_CHROMIUM_EXECUTABLE or PLAYWRIGHT_CHROMIUM_ARGS where
 * Playwright's own Chromium can't start, such as inside a sandbox. */
export const launch = () => chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: process.env.PLAYWRIGHT_CHROMIUM_ARGS?.split(" "),
});

/** Replaces the camera with a canvas showing recorded frames. Set
 * `testFrame` in the page to choose one by its index in the sheet. */
export function fakeCamera() {
  window.testFrame = 0;
  Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
    configurable: true,
    value: async () => {
      const sheet = new Image();
      sheet.src = "/kit/frames.png";
      await sheet.decode();
      const canvas = document.createElement("canvas");
      canvas.width = 448;
      canvas.height = 336;
      const ctx = canvas.getContext("2d");
      const draw = () => ctx.drawImage(sheet, window.testFrame % 8 * 448, Math.floor(window.testFrame / 8) * 336,
        448, 336, 0, 0, 448, 336);
      draw();
      const stream = canvas.captureStream(15);
      const timer = setInterval(() => stream.active ? draw() : clearInterval(timer), 66);
      window.testCamera = stream;
      return stream;
    },
  });
}
