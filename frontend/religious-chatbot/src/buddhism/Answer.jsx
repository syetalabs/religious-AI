import { useState } from "react";
import { FaCheck, FaCopy, FaFlag, FaPhone, FaShareNodes, FaStop, FaVolumeHigh } from "react-icons/fa6";
import { RichText } from "./RichText";
import { speakable } from "./voice";

export function SupportCard({ t }) {
  return (
    <section className="support" aria-label={t.supportTitle}>
      <h3>{t.supportTitle}</h3>
      <p>{t.supportText}</p>
      <a href="tel:1926"><FaPhone aria-hidden="true" /><b>1926</b> {t.supportMental}</a>
      <a href="tel:1333"><FaPhone aria-hidden="true" /><b>1333</b> {t.supportCrisis}</a>
    </section>
  );
}

function Passages({ passages, open, setOpen, focus, t, language }) {
  return (
    <details className="passages" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>{t.passages(passages.length)}</summary>
      <ol>
        {passages.map((p) => (
          <li key={p.n} value={p.n} className={p.n === focus ? "focused" : ""} ref={p.n === focus ? (el) => el?.scrollIntoView({ block: "nearest" }) : null}>
            <h4>{(language === "si" && p.title_si) || p.title}</h4>
            <p className="ref">{p.ref}{p.kind === "teaching" && ` (${t.teaching})`}</p>
            <p className="passage" lang="en">{p.text}</p>
            {p.url && <a href={p.url} target="_blank" rel="noreferrer">{t.openOriginal}</a>}
          </li>
        ))}
      </ol>
    </details>
  );
}

export function Answer({ message, question, t, language, canSpeak, speaking, onSpeak, onReport, onAsk, isLast, busy }) {
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState(null);
  const [copied, setCopied] = useState(false);
  const passages = message.passages ?? [];
  const cited = new Set([...message.content.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));
  const shown = message.done && cited.size ? passages.filter((p) => cited.has(p.n)) : passages;
  const plain = speakable(message.content);

  const copy = async () => {
    await navigator.clipboard.writeText(plain);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  const share = async () => {
    const url = `${location.origin}/buddhism/`;
    const short = plain.length > 900 ? `${plain.slice(0, 900).replace(/\s+\S*$/, "")}…` : plain;
    const text = `${t.shareText}\n\n${question}\n\n${short}\n\n${url}`;
    if (navigator.share) await navigator.share({ text }).catch(() => {});
    else window.open(`https://wa.me/?text=${encodeURIComponent(text)}`, "_blank", "noopener");
  };

  return (
    <article className="answer">
      {message.support && <SupportCard t={t} />}
      {message.content
        ? <div className="answer-text"><RichText text={message.content} passages={shown} onCite={(n) => { setFocus(n); setOpen(true); }} /></div>
        : !message.done && !message.error && <p className="thinking">{t.thinking}</p>}
      {message.done && message.content && (
        <>
          <div className="actions">
            {canSpeak && (
              <button type="button" className="listen" onClick={onSpeak}>
                {speaking ? <FaStop aria-hidden="true" /> : <FaVolumeHigh aria-hidden="true" />}{speaking ? t.stopListening : t.listen}
              </button>
            )}
            <button type="button" onClick={share}><FaShareNodes aria-hidden="true" />{t.share}</button>
            <button type="button" onClick={copy}>{copied ? <FaCheck aria-hidden="true" /> : <FaCopy aria-hidden="true" />}{copied ? t.copied : t.copy}</button>
            <button type="button" onClick={onReport}><FaFlag aria-hidden="true" />{t.report}</button>
          </div>
          {shown.length > 0 && <Passages {...{ passages: shown, open, setOpen, focus, t, language }} />}
          {isLast && !busy && message.suggestions?.length > 0 && (
            <div className="suggestions">
              {message.suggestions.map((s) => <button key={s} type="button" onClick={() => onAsk(s)}>{s}</button>)}
            </div>
          )}
        </>
      )}
    </article>
  );
}
