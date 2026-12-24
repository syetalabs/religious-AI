import { useEffect, useRef, useState } from "react";
import { Dialog } from "./Dialog";
import { Moon } from "./Moon";

function ringBell(context) {
  // A struck bowl: a few uneven overtones that fade at different speeds
  [[196, 0.3, 7], [392.8, 0.16, 5], [588.4, 0.1, 3.5], [1046, 0.04, 2]].forEach(([hz, volume, seconds]) => {
    const tone = context.createOscillator(), gain = context.createGain();
    tone.frequency.value = hz;
    gain.gain.setValueAtTime(volume, context.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + seconds);
    tone.connect(gain).connect(context.destination);
    tone.start();
    tone.stop(context.currentTime + seconds);
  });
}

export function Meditation({ t, onClose }) {
  const [minutes, setMinutes] = useState(10);
  const [endsAt, setEndsAt] = useState(null);
  const [left, setLeft] = useState(0);
  const [done, setDone] = useState(false);
  const bell = useRef(null);

  useEffect(() => () => { bell.current?.close(); }, []);
  useEffect(() => {
    if (!endsAt) return undefined;
    let lock, stopped = false;
    // Keep the screen on, otherwise phones pause the timer
    navigator.wakeLock?.request("screen").then((l) => { if (stopped) l.release(); else lock = l; }).catch(() => {});
    const timer = setInterval(() => {
      const remaining = Math.max(0, endsAt - Date.now());
      setLeft(remaining);
      if (!remaining) { setEndsAt(null); setDone(true); ringBell(bell.current); }
    }, 250);
    return () => { stopped = true; clearInterval(timer); lock?.release(); };
  }, [endsAt]);

  const begin = () => {
    bell.current ??= new AudioContext();
    bell.current.resume();
    ringBell(bell.current);
    setDone(false);
    setLeft(minutes * 60_000);
    setEndsAt(Date.now() + minutes * 60_000);
  };
  const seconds = Math.ceil(left / 1000);

  return (
    <Dialog title={t.meditate} onClose={onClose} closeLabel={t.close} className="meditation">
      <div className={endsAt ? "breathing" : ""}><Moon phase={0.5} /></div>
      {endsAt ? (
        <>
          <p className="time" role="timer">{Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}</p>
          <button type="button" className="quiet-button" onClick={() => setEndsAt(null)}>{t.endSitting}</button>
        </>
      ) : (
        <>
          <p>{done ? t.sittingDone : t.sitHint}</p>
          <div className="choices" role="group">
            {[5, 10, 20, 30].map((m) => (
              <button key={m} type="button" aria-pressed={m === minutes} onClick={() => setMinutes(m)}>{t.minutes(m)}</button>
            ))}
          </div>
          <button type="button" className="main-button" onClick={begin}>{t.begin}</button>
        </>
      )}
    </Dialog>
  );
}
