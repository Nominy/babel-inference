// Shared helpers of the dev-only harness pages (served by run-common.mjs runPage; never shipped).
// Every reply body is drained: unread fetch responses pin renderer network resources (a 300-clip run with per-token
// events ended in net::ERR_INSUFFICIENT_RESOURCES).
export const post = async (path: string, body: unknown) => {
  const response = await fetch(path, { method: 'POST', body: JSON.stringify(body) });
  await response.arrayBuffer();
  return response;
};
export const event = (type: string, fields: Record<string, unknown> = {}) => post('/event', { type, ...fields });

/** Token progress at most every 250 ms (the last token of a clip is implied by its result). */
export function tokenReporter(clip: string) {
  let last = 0;
  return (index: number, id: number) => {
    const now = performance.now();
    if (now - last < 250) return;
    last = now;
    void event('token', { clip, index, id });
  };
}

export async function stopRequested(): Promise<boolean> {
  const control: { stop: unknown } = await (await fetch('/control')).json(); // the harness server's own reply
  return control.stop === true;
}

/** Streams a file into one preallocated buffer (no second copy), reporting progress about once per second. */
export async function download(url: string, label: string): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get('Content-Length') ?? 0);
  const out = new Uint8Array(total);
  const reader = response.body.getReader();
  let received = 0, reported = performance.now();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, received);
    received += value.length;
    if (performance.now() - reported > 1000) { reported = performance.now(); void event('download', { label, received, total }); }
  }
  if (received !== total) throw new Error(`${url}: received ${received} of ${total} bytes`);
  void event('download', { label, received, total });
  return out.buffer;
}

export async function adapterInfo() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  return { vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description };
}
