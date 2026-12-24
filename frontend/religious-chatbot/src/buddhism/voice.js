import { synthesize } from "./api";

const SAMPLE_RATE = 16_000;
const MAX_SECONDS = 60;
const SILENCE_MS = 1_800;      // pause that ends a hands-free question
const NOTHING_SAID_MS = 8_000;
const SPEECH_LEVEL = 0.02;

function encodeWav(samples) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([view], { type: "audio/wav" });
}

/** Phones record in different formats, so everything is converted to one the server takes. */
async function toWav(blob, context) {
  const audio = await context.decodeAudioData(await blob.arrayBuffer());
  const offline = new OfflineAudioContext(1, Math.ceil(audio.duration * SAMPLE_RATE), SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = audio;
  source.connect(offline.destination);
  source.start();
  return encodeWav((await offline.startRendering()).getChannelData(0));
}

/**
 * Starts recording. Returns { finish(), cancel(), result }, where result resolves to a WAV
 * blob, or null if nothing was said or it was cancelled. onLevel gets the loudness, 0 to 1.
 */
export async function record({ autoStop, onLevel }) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  const context = new AudioContext();
  await context.resume();
  const analyser = context.createAnalyser();
  analyser.fftSize = 1024;
  context.createMediaStreamSource(stream).connect(analyser);
  const recorder = new MediaRecorder(stream);
  const parts = [];
  recorder.ondataavailable = (e) => parts.push(e.data);

  const started = performance.now();
  let lastSpeech = 0, cancelled = false;
  const samples = new Float32Array(analyser.fftSize);
  const finish = () => { if (recorder.state !== "inactive") recorder.stop(); };
  const timer = setInterval(() => {
    analyser.getFloatTimeDomainData(samples);
    const level = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
    const now = performance.now();
    if (level > SPEECH_LEVEL) lastSpeech = now;
    onLevel?.(Math.min(1, level * 8));
    const pausedAfterSpeech = autoStop && lastSpeech && now - lastSpeech > SILENCE_MS;
    const nothingSaid = autoStop && !lastSpeech && now - started > NOTHING_SAID_MS;
    if (pausedAfterSpeech || nothingSaid || now - started > MAX_SECONDS * 1000) finish();
  }, 80);

  const result = new Promise((resolve, reject) => {
    recorder.onstop = async () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      try {
        resolve(cancelled || !lastSpeech ? null : await toWav(new Blob(parts, { type: recorder.mimeType }), context));
      } catch (err) {
        reject(err);
      } finally {
        context.close();
      }
    };
  });
  recorder.start();
  return { finish, cancel: () => { cancelled = true; finish(); }, result };
}

/** What should be said aloud: no citation numbers or formatting marks. */
export const speakable = (text) =>
  text.replace(/\s*\[\d+\]/g, "").replace(/\*\*/g, "").replace(/^\s*[-*]\s+/gm, "").replace(/^#+\s*/gm, "").trim();

/**
 * Take whole sentences off the front of the text. The first piece is short so the
 * voice starts quickly; later ones are longer, to make fewer requests.
 */
export function takeSentences(text, isFirst, isEnd) {
  const enough = isFirst ? 80 : 400;
  const max = 700;
  if (isEnd && text.length <= max) return [text, ""];
  if (text.length < enough) return ["", text];
  const ends = [...text.matchAll(/[.!?।]["”’)]?(?:\s*\[\d+\])*(?=\s)|\n+/g)]
    .map((m) => m.index + m[0].length)
    .filter((e) => !/(^|\n)\s*\d+\.$/.test(text.slice(0, e)));      // "1." starts a list item
  const cut = ends.find((e) => e >= enough && e <= max) ?? ends.filter((e) => e <= max).pop();
  if (cut) return [text.slice(0, cut), text.slice(cut)];
  if (text.length <= max) return ["", text];
  const space = text.lastIndexOf(" ", max);
  return [text.slice(0, space > 0 ? space : max), text.slice(space > 0 ? space : max)];
}

const SILENT_WAV = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=";

export const deviceVoice = (language) =>
  window.speechSynthesis?.getVoices().find((v) => v.lang.toLowerCase().startsWith(language));

/** Speaks text as it arrives, one piece after another. */
export class Speaker {
  constructor() { this.audio = new Audio(); }

  /** Phones only allow sound that began with a tap, so call this from the tap. */
  unlock() {
    if (this.unlocked) return;
    this.unlocked = true;
    this.audio.src = SILENT_WAV;
    this.audio.play().catch(() => { this.unlocked = false; });
  }

  /** Returns { push(text), end(), done }. done resolves to true if it all played. */
  start({ language, useServer }) {
    this.stop();
    const run = { controller: new AbortController(), clips: [], buffer: "", first: true, ended: false, wake: () => {} };
    this.run = run;
    const fill = () => {
      while (run.buffer) {
        const [piece, rest] = takeSentences(run.buffer, run.first, run.ended);
        if (!piece) break;
        run.buffer = rest;
        const text = speakable(piece);
        if (!text) continue;
        run.first = false;
        run.clips.push({ text, load: null });
      }
      run.wake();
    };
    const load = (clip) => {
      if (clip && !clip.load) {
        clip.load = useServer ? synthesize(clip.text, language, run.controller.signal) : Promise.resolve(null);
        clip.load.catch(() => {});        // handled when the clip's turn comes
      }
      return clip?.load;
    };
    const play = async () => {
      for (;;) {
        if (this.run !== run) return false;
        const clip = run.clips.shift();
        if (!clip) {
          if (run.ended) return true;
          await new Promise((r) => { run.wake = r; });
          continue;
        }
        const loading = load(clip);
        load(run.clips[0]);
        const blob = await loading;
        if (this.run !== run) return false;
        await (blob ? this.#playBlob(blob, run) : this.#playOnDevice(clip.text, language, run));
      }
    };
    return {
      push: (text) => { run.buffer += text; fill(); },
      end: () => { run.ended = true; fill(); },
      done: play().catch((err) => { if (err.name === "AbortError") return false; throw err; }),
    };
  }

  #playBlob(blob, run) {
    const url = URL.createObjectURL(blob);
    return new Promise((resolve, reject) => {
      run.release = resolve;
      this.audio.onended = resolve;
      this.audio.onerror = () => reject(new Error("audio"));
      this.audio.src = url;
      this.audio.play().catch(reject);
    }).finally(() => URL.revokeObjectURL(url));
  }

  #playOnDevice(text, language, run) {
    return new Promise((resolve) => {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.voice = deviceVoice(language) ?? null;
      utterance.lang = utterance.voice?.lang ?? language;
      utterance.rate = 0.92;
      run.release = resolve;
      utterance.onend = utterance.onerror = resolve;
      speechSynthesis.speak(utterance);
    });
  }

  stop() {
    const run = this.run;
    this.run = null;
    if (!run) return;
    run.controller.abort();
    this.audio.pause();
    window.speechSynthesis?.cancel();
    run.release?.();
    run.wake();
  }
}
