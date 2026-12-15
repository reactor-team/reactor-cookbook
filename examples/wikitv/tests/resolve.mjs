// Lets Node run the app's TypeScript as it is written. Node strips the types by itself, but it
// wants a file's extension in every import, and the app's imports leave it out (the bundler adds
// it). This adds ".ts" to a relative import that has none.

import { existsSync } from "node:fs";
import { registerHooks } from "node:module";
import { fileURLToPath } from "node:url";

registerHooks({
  resolve(specifier, context, next) {
    if (specifier.startsWith(".") && !/\.[a-z]+$/.test(specifier) && context.parentURL) {
      const url = new URL(`${specifier}.ts`, context.parentURL);
      if (existsSync(fileURLToPath(url))) return next(url.href, context);
    }
    return next(specifier, context);
  },
});
