// @ts-check
/**
 * HandDive's control of Ava's face and body, injected into her page.
 * Polls 127.0.0.1 for commands (mood, gesture, facial expression, glasses)
 * and for where your face is in the camera, so her eyes follow you.
 * Also presses "Start talking" by itself, so she is listening as soon as she loads.
 */

const POLL_MS = 150;
const stage = () => /** @type {any} */ (window).stage;
let lastLook = 0;

function apply(cmd) {
  const s = stage();
  const head = s?.head;
  if (!head) return;
  try {
    if (cmd.mood) head.setMood(cmd.mood);
    if (cmd.gesture) head.playGesture(cmd.gesture, cmd.seconds ?? 2.5);
    if (cmd.emoji) head.speakEmoji(cmd.emoji);
    if (typeof cmd.glasses === "boolean") s.setGlasses(cmd.glasses);
    if (cmd.say) {
      // A reply to a command HandDive heard itself (the fist): she says it.
      const voice = /** @type {any} */ (window).getVoice?.();
      const bytes = Uint8Array.from(atob(cmd.say), (c) => c.charCodeAt(0));
      const pcm = new Float32Array(bytes.buffer);
      if (voice?.pushAudio) {
        // Her playback worklet buffers a lead-in and only plays the tail on a
        // flush: open a turn, push the whole line, then end the turn.
        voice.beginTurn?.();
        if (cmd.text) voice.pushText?.(cmd.text);
        for (let i = 0; i < pcm.length; i += 4800) voice.pushAudio(pcm.slice(i, i + 4800));
        voice.endTurn?.();
      }
    }
  } catch (e) {
    console.warn("HandDive control:", e);
  }
}

/** Your face at (x, y), 0..1 of the camera's selfie view: look toward it. */
function lookAtYou(f) {
  const head = stage()?.head;
  if (!head?.lookAt || performance.now() - lastLook < 350) return;
  lastLook = performance.now();
  // The camera sits above the screen, in front of her: small eye and head
  // turns toward where you are in its picture.
  const x = innerWidth * (0.5 + (f.x - 0.5) * 0.9);
  const y = innerHeight * (0.35 + (f.y - 0.5) * 0.6);
  try {
    head.lookAt(x, y, 600);
  } catch {
    /* avatar still loading */
  }
}

async function poll() {
  for (;;) {
    try {
      const r = await fetch("/api/ctl", { cache: "no-store" });
      if (r.ok) {
        const { cmds, face } = await r.json();
        for (const c of cmds) apply(c);
        if (face) lookAtYou(face);
      }
    } catch {
      /* HandDive restarting */
    }
    await new Promise((res) => setTimeout(res, POLL_MS));
  }
}

/** Press "Start talking" once it is ready, so she listens straight away. */
async function autostart() {
  for (let i = 0; i < 600; i++) {
    const btn = /** @type {HTMLButtonElement | null} */ (document.querySelector("#main-btn"));
    const label = document.querySelector("#main-btn-label")?.textContent ?? "";
    if (btn && !btn.disabled && /start/i.test(label)) {
      btn.click();
      return;
    }
    await new Promise((res) => setTimeout(res, 250));
  }
}

void poll();
void autostart();
