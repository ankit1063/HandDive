// @ts-check
/**
 * HandDive bridge for Ava. Ava's page loads this in place of its WebGPU model
 * worker and speaks the same protocol, but nothing runs in the browser: each
 * turn (16 kHz audio from Ava's own mic and VAD) goes to HandDive on
 * 127.0.0.1, where LFM3-Omni hears it, the agent answers or acts with
 * LFM3-1.7B / laya / LFM3-Omni on the GPU, and Windows' voice speaks the reply.
 * The speech comes back as samples, so Ava's lip-sync follows it.
 *
 * main -> worker: load, respond {id, audio}, abort {id}, heard, system, reset
 * worker -> main: progress, ready {device, sampleRate}, failed, text, audio, finished
 */

const SAMPLE_RATE = 24000;
const CHUNK = 4800; // 200 ms per audio message, like a streamed reply
/** @type {Map<number, AbortController>} */
const running = new Map();
const post = (msg, transfer = []) => self.postMessage(msg, { transfer });

async function load() {
  for (let attempt = 0; attempt < 120; attempt++) {
    try {
      const r = await fetch("/api/ready");
      if (r.ok) {
        const info = await r.json();
        post({ kind: "ready", device: info.device ?? "HandDive", sampleRate: SAMPLE_RATE });
        return;
      }
    } catch {
      /* HandDive not up yet */
    }
    post({ kind: "progress", status: "Waiting for HandDive" });
    await new Promise((r) => setTimeout(r, 1000));
  }
  post({ kind: "failed", name: "HandDiveUnavailable", message: "HandDive is not running." });
}

async function respond({ id, audio }) {
  const controller = new AbortController();
  running.set(id, controller);
  let reason = "stop";
  let generated = 0;
  let error;
  try {
    const body = audio instanceof Float32Array ? audio : new Float32Array(audio);
    const r = await fetch("/api/respond", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength),
      signal: controller.signal,
    });
    if (!r.ok || !r.body) throw new Error(`HandDive: ${r.status} ${await r.text()}`);
    // One JSON line per spoken line, streamed while HandDive works, so her
    // speech follows the action: "Opening YouTube." ... "Done, it is open."
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let pending = "";
    const speak = (line) => {
      if (!line.trim()) return;
      const reply = JSON.parse(line);
      if (reply.text) post({ kind: "text", id, text: reply.text });
      if (!reply.audio) return;
      const bytes = Uint8Array.from(atob(reply.audio), (c) => c.charCodeAt(0));
      const all = new Float32Array(bytes.buffer);
      for (let i = 0; i < all.length; i += CHUNK) {
        if (controller.signal.aborted) throw new DOMException("aborted", "AbortError");
        const samples = all.slice(i, i + CHUNK);
        generated += samples.length;
        post({ kind: "audio", id, samples }, [samples.buffer]);
      }
    };
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += dec.decode(value, { stream: true });
      let nl;
      while ((nl = pending.indexOf("\n")) >= 0) {
        speak(pending.slice(0, nl));
        pending = pending.slice(nl + 1);
      }
    }
    speak(pending);
  } catch (err) {
    if (err?.name === "AbortError" || controller.signal.aborted) {
      reason = "cancelled";
      fetch("/api/abort", { method: "POST" }).catch(() => {});
    } else {
      reason = "error";
      error = { name: err?.name ?? "Error", message: err?.message ?? String(err), fatal: false };
    }
  } finally {
    running.delete(id);
    post({ kind: "finished", id, reason, usage: null, generated, error, lost: false });
  }
}

self.onmessage = ({ data }) => {
  switch (data.kind) {
    case "load":
      void load();
      break;
    case "respond":
      void respond(data);
      break;
    case "abort":
      running.get(data.id)?.abort();
      break;
    default:
      break; // heard / system / reset: HandDive keeps its own state
  }
};
