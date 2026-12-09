// Putting an episode on the site, so a link to it can preview as a video
// (see src/worker/share.ts for what the server keeps and why). The file goes up
// in parts of `partBytes`, which the server picks, so a long episode never hits
// a request size limit and a dropped connection costs one part, not the lot.

export type Hosted = { id: string; url: string };

export type EpisodeUpload = {
  file: File;
  show: string;
  title: string;
  slug: string;
  lang: string;
  vibe: string;
  width: number;
  height: number;
  /** A JPEG data: URL for the link's preview picture. */
  poster: string | null;
};

class UploadError extends Error {}

async function call<T>(res: Response): Promise<T> {
  const data = (await res.json().catch(() => ({}))) as T & { error?: string };
  if (!res.ok) throw new UploadError(data.error ?? `The server said ${res.status}.`);
  return data;
}

/** PUT one part, reporting bytes sent as they go. fetch can't report upload progress; XHR can. */
function putPart(url: string, body: Blob, type: string, onBytes: (sent: number) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url);
    xhr.setRequestHeader("x-video-type", type);
    xhr.upload.onprogress = (e) => onBytes(e.loaded);
    xhr.onerror = () => reject(new Error("network"));
    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText) as { etag?: string; error?: string };
        if (xhr.status >= 200 && xhr.status < 300 && data.etag) return resolve(data.etag);
        // The server refused this file for good: don't retry it.
        reject(xhr.status >= 400 && xhr.status < 500 ? new UploadError(data.error ?? "The server refused the file.") : new Error(data.error ?? String(xhr.status)));
      } catch {
        reject(new Error(String(xhr.status)));
      }
    };
    xhr.send(body);
  });
}

/** Upload the episode and return its link. `onProgress` gets 0 to 1. */
export async function hostEpisode(up: EpisodeUpload, onProgress: (done: number) => void): Promise<Hosted> {
  const { file } = up;
  const started = await call<{ id: string; uploadId: string; partBytes: number }>(
    await fetch("/api/share", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        type: file.type,
        size: file.size,
        show: up.show,
        title: up.title,
        slug: up.slug,
        lang: up.lang,
        vibe: up.vibe,
        width: up.width,
        height: up.height,
        poster: up.poster,
      }),
    }),
  );

  const parts: { partNumber: number; etag: string }[] = [];
  const count = Math.ceil(file.size / started.partBytes);
  for (let n = 1; n <= count; n++) {
    const chunk = file.slice((n - 1) * started.partBytes, n * started.partBytes);
    const sentBefore = (n - 1) * started.partBytes;
    const url = `/api/share/${started.id}/part/${n}?u=${encodeURIComponent(started.uploadId)}`;
    let etag: string | null = null;
    for (let attempt = 1; !etag; attempt++) {
      try {
        etag = await putPart(url, chunk, file.type, (sent) => onProgress((sentBefore + sent) / file.size));
      } catch (e) {
        if (e instanceof UploadError || attempt >= 3) throw e instanceof UploadError ? e : new UploadError("The connection dropped. Try again.");
        await new Promise((r) => setTimeout(r, 800 * attempt));
      }
    }
    parts.push({ partNumber: n, etag });
  }
  onProgress(1);

  const { url } = await call<{ url: string }>(
    await fetch(`/api/share/${started.id}/complete?u=${encodeURIComponent(started.uploadId)}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ parts }),
    }),
  );
  return { id: started.id, url };
}
