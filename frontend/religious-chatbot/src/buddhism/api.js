export const API_BASE = import.meta.env.VITE_API_URL || "https://religious-ai-backend.onrender.com";

export class ApiError extends Error {
  constructor(code) { super(code); this.code = code; }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** The free server sleeps when idle, so wait until it has loaded the scriptures. */
export async function waitUntilReady(signal) {
  const deadline = Date.now() + 180_000;
  while (Date.now() < deadline) {
    signal?.throwIfAborted();
    try {
      const res = await fetch(`${API_BASE}/status/Buddhism`, { signal });
      if (res.ok && (await res.json()).status === "ready") return;
    } catch (err) {
      if (err.name === "AbortError") throw err;
      if (!navigator.onLine) throw new ApiError("offline");
    }
    await sleep(2500);
  }
  throw new ApiError("offline");
}

async function post(path, options) {
  let res;
  try {
    res = await fetch(API_BASE + path, { method: "POST", ...options });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError("offline");
  }
  if (!res.ok) throw new ApiError(res.status === 429 ? "limit" : "busy");
  return res;
}

const json = (body, signal) => ({ headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });

/** Calls onEvent for every event of the streamed answer. */
export async function streamChat(body, onEvent, signal) {
  const res = await post("/chat", json(body, signal));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", finished = false;
  for (;;) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (err) {
      if (err.name === "AbortError") throw err;
      throw new ApiError("interrupted");
    }
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      if (!event.startsWith("data: ")) continue;
      const data = JSON.parse(event.slice(6));
      if (data.type === "error") throw new ApiError(data.code);
      if (data.type === "done") finished = true;
      onEvent(data);
    }
  }
  if (!finished) throw new ApiError("interrupted");
}

export const voiceSupport = async () => (await fetch(`${API_BASE}/voice`)).json();
export const transcribe = async (wav, language, signal) =>
  (await (await post(`/voice/transcribe?language=${language}`, { headers: { "Content-Type": "audio/wav" }, body: wav, signal })).json()).text;
export const synthesize = async (text, language, signal) => (await post("/voice/speak", json({ text, language }, signal))).blob();
export const sendReport = (body) => post("/feedback", json(body));
