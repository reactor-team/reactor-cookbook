// Reading the Worker's own cookies (src/worker/access.ts and src/worker/signin.ts set them).

/** The value of the cookie `name` on the request, or null. */
export function cookie(req: Request, name: string): string | null {
  for (const part of (req.headers.get("cookie") ?? "").split(";")) {
    const [n, ...rest] = part.trim().split("=");
    if (n !== name) continue;
    try {
      return decodeURIComponent(rest.join("="));
    } catch {
      return null;
    }
  }
  return null;
}
