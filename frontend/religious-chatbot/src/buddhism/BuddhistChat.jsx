import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FaArrowUp, FaBars, FaMicrophone, FaPlus, FaStop, FaTrash, FaXmark } from "react-icons/fa6";
import { Answer } from "./Answer";
import { ApiError, sendReport, streamChat, transcribe, voiceSupport, waitUntilReady } from "./api";
import { verseOfTheDay } from "./dhamma";
import { Dialog } from "./Dialog";
import { LANGUAGES, STRINGS } from "./i18n";
import { Meditation } from "./Meditation";
import { Moon, PoyaLine } from "./Moon";
import { loadChats, loadSettings, saveChats, saveSettings } from "./storage";
import { deviceVoice, record, Speaker } from "./voice";

const newId = () => `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
const canRecord = Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

function SidePanel({ t, language, chats, chatId, onOpen, onDelete, onNew, onMeditate }) {
  const verse = verseOfTheDay();
  return (
    <>
      <div className="sky">
        <Moon />
        <PoyaLine t={t} language={language} />
      </div>
      <figure className="verse">
        <blockquote>
          <p className="pali" lang="pi">{language === "si" ? verse.paliSi : verse.pali}</p>
          <p>{verse[language]}</p>
        </blockquote>
        <figcaption>{t.verse(verse.n)}</figcaption>
      </figure>
      <div className="panel-actions">
        <button type="button" onClick={onNew}><FaPlus aria-hidden="true" />{t.newChat}</button>
        <button type="button" onClick={onMeditate}>{t.meditate}</button>
      </div>
      <nav className="chats" aria-label={t.chats}>
        <h2>{t.chats}</h2>
        {chats.length === 0 && <p>{t.noChats}</p>}
        <ul>
          {chats.map((c) => (
            <li key={c.id} className={c.id === chatId ? "current" : ""}>
              <button type="button" className="chat-title" onClick={() => onOpen(c)}>{c.messages[0].content}</button>
              <button type="button" className="icon-button" onClick={() => onDelete(c.id)} aria-label={`${t.deleteChat}: ${c.messages[0].content}`}><FaTrash /></button>
            </li>
          ))}
        </ul>
      </nav>
      <footer>
        <a href="tel:1926">{t.supportMenu}</a>
        <a href="/">{t.otherReligions}</a>
      </footer>
    </>
  );
}

function ReportDialog({ t, onSend, onClose }) {
  const [text, setText] = useState("");
  const [state, setState] = useState("");
  const send = async (e) => {
    e.preventDefault();
    setState("sending");
    try { await onSend(text); setState("sent"); } catch { setState("failed"); }
  };
  return (
    <Dialog title={t.report} onClose={onClose} closeLabel={t.close}>
      {state === "sent" ? <p role="status">{t.reportThanks}</p> : (
        <form onSubmit={send}>
          <label htmlFor="report">{t.reportPrompt}</label>
          <textarea id="report" rows={4} maxLength={1500} required value={text} onChange={(e) => setText(e.target.value)} />
          {state === "failed" && <p className="problem" role="alert">{t.reportFailed}</p>}
          <button type="submit" className="main-button" disabled={state === "sending" || !text.trim()}>{t.reportSend}</button>
        </form>
      )}
    </Dialog>
  );
}

export default function BuddhistChat() {
  const [settings, setSettings] = useState(loadSettings);
  const [chats, setChats] = useState(loadChats);
  const [chatId, setChatId] = useState(newId);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [phase, setPhase] = useState("idle");       // idle | listening | hearing | answering
  const [level, setLevel] = useState(0);
  const [talkMode, setTalkMode] = useState(false);
  const [speakingId, setSpeakingId] = useState(null);
  const [notice, setNotice] = useState("");         // key of t.errors
  const [waking, setWaking] = useState(false);
  const [support, setSupport] = useState({ listen: false, speak: false });
  const [, voicesLoaded] = useState(0);
  const [dialog, setDialog] = useState(null);       // null | "menu" | "meditation" | { report: index }

  const { language, length, large } = settings;
  const t = STRINGS[language];
  const change = (patch) => setSettings((s) => ({ ...s, ...patch }));
  const canSpeak = support.speak || Boolean(deviceVoice(language));

  const [speaker] = useState(() => new Speaker());
  const abort = useRef(null);
  const recording = useRef(null);
  const talk = useRef(false);            // current value for code that runs after a wait
  const lastQuestion = useRef(null);
  const input = useRef(null);

  // ── Setup and saving ──
  useEffect(() => { saveSettings(settings); document.documentElement.lang = language; }, [settings, language]);
  useEffect(() => { document.title = t.brand; }, [t]);
  useEffect(() => {
    const controller = new AbortController();
    const slow = setTimeout(() => setWaking(true), 3000);
    waitUntilReady(controller.signal)
      .then(async () => setSupport(await voiceSupport()))
      .catch(() => {})
      .finally(() => { clearTimeout(slow); setWaking(false); });
    const refresh = () => voicesLoaded((n) => n + 1);
    window.speechSynthesis?.addEventListener?.("voiceschanged", refresh);
    return () => {
      controller.abort();
      clearTimeout(slow);
      window.speechSynthesis?.removeEventListener?.("voiceschanged", refresh);
    };
  }, []);
  useEffect(() => {
    if (phase === "answering" || messages.length === 0) return;
    setChats((all) => {
      const others = all.filter((c) => c.id !== chatId);
      const next = [{ id: chatId, messages }, ...others];
      saveChats(next);
      return next;
    });
  }, [messages, phase, chatId]);
  // Bring a new question to the top, then leave the page still so the answer can be read as it grows
  const questionCount = messages.filter((m) => m.role === "user").length;
  useEffect(() => { lastQuestion.current?.scrollIntoView({ block: "start" }); }, [questionCount, chatId]);

  const updateLast = useCallback((patch) => {
    setMessages((all) => {
      const last = all.at(-1);
      return [...all.slice(0, -1), { ...last, ...(typeof patch === "function" ? patch(last) : patch) }];
    });
  }, []);

  // ── Asking ──
  const ask = async (question, { aloud = false, base = messages } = {}) => {
    const text = question.trim().slice(0, 2000);
    if (!text) return;
    const run = new AbortController();
    abort.current?.abort();
    abort.current = run;
    speaker.stop();
    const id = newId();
    const history = base.filter((m) => m.content && !m.error).slice(-12).map(({ role, content }) => ({ role, content: content.slice(0, 20_000) }));
    setMessages([...base, { id: newId(), role: "user", content: text }, { id, role: "assistant", content: "", language }]);
    setDraft("");
    setNotice("");
    setPhase("answering");

    let speech = null;
    if (aloud && canSpeak) {
      speech = speaker.start({ language, useServer: support.speak });
      setSpeakingId(id);
    }
    try {
      await waitUntilReady(run.signal);
      await streamChat({ message: text, history, language, length }, (event) => {
        if (run.signal.aborted) return;
        if (event.type === "support") updateLast({ support: true });
        if (event.type === "passages") updateLast({ passages: event.items });
        if (event.type === "delta") {
          updateLast((m) => ({ content: m.content + event.text }));
          speech?.push(event.text);
        }
        if (event.type === "done") updateLast({ done: true, suggestions: event.suggestions });
      }, run.signal);
      speech?.end();
    } catch (err) {
      speaker.stop();
      setSpeakingId(null);
      if (abort.current !== run) return;      // a newer question took over
      if (err.name === "AbortError") updateLast({ done: true });
      else updateLast({ done: true, error: err instanceof ApiError ? err.code : "busy" });
      setPhase("idle");
      endTalk();
      return;
    }
    if (abort.current !== run) return;
    setPhase("idle");
    if (speech) await finishSpeech(speech, id);
    if (talk.current && abort.current === run) listen();
  };

  const finishSpeech = async (speech, id) => {
    try {
      await speech.done;
    } catch {
      setNotice("voice");
      endTalk();
    }
    setSpeakingId((current) => (current === id ? null : current));
  };

  const readAloud = (message) => {
    speaker.unlock();
    if (speakingId === message.id) { speaker.stop(); setSpeakingId(null); return; }
    const speech = speaker.start({ language: message.language ?? language, useServer: support.speak });
    setSpeakingId(message.id);
    speech.push(message.content);
    speech.end();
    finishSpeech(speech, message.id);
  };

  // ── Speaking to it ──
  const listen = async () => {
    setNotice("");
    setSpeakingId(null);
    speaker.stop();
    let session;
    try {
      setPhase("listening");
      session = await record({ autoStop: talk.current, onLevel: setLevel });
    } catch {
      setPhase("idle");
      setNotice("mic");
      endTalk();
      return;
    }
    recording.current = session;
    let heard = "";
    try {
      const wav = await session.result;
      if (recording.current !== session) return;     // cancelled
      if (!wav) { setNotice("silence"); return; }
      setPhase("hearing");
      heard = await transcribe(wav, language);
      if (recording.current !== session) return;
      if (!heard.trim()) setNotice("heard");
    } catch (err) {
      if (recording.current === session) setNotice(err.code === "limit" || err.code === "offline" ? err.code : "heard");
    } finally {
      if (recording.current === session) {
        recording.current = null;
        setPhase("idle");
        if (!heard.trim()) endTalk();
      }
    }
    if (heard.trim()) latestAsk.current(heard, { aloud: true });
  };
  // Recording outlives a render, so it must call the newest version of ask
  const latestAsk = useRef(ask);
  useEffect(() => { latestAsk.current = ask; });

  const endTalk = () => { talk.current = false; setTalkMode(false); };
  const micTap = () => {
    speaker.unlock();
    if (phase === "listening") recording.current?.finish();
    else listen();
  };
  const toggleTalk = () => {
    if (talkMode) { stopEverything(); return; }
    speaker.unlock();
    talk.current = true;
    setTalkMode(true);
    listen();
  };
  const stopEverything = () => {
    endTalk();
    const session = recording.current;
    recording.current = null;
    session?.cancel();
    abort.current?.abort();
    speaker.stop();
    setSpeakingId(null);
    if (phase !== "answering") setPhase("idle");
  };
  const latestStop = useRef(stopEverything);
  useEffect(() => { latestStop.current = stopEverything; });
  useEffect(() => () => latestStop.current(), []);

  // ── Conversations ──
  const openChat = (chat) => {
    stopEverything();
    abort.current = null;
    setPhase("idle");
    setChatId(chat?.id ?? newId());
    setMessages(chat?.messages ?? []);
    setNotice("");
    setDialog(null);
    if (!chat) input.current?.focus();
  };
  const deleteChat = (id) => {
    if (id === chatId) openChat(null);
    setChats((all) => { const next = all.filter((c) => c.id !== id); saveChats(next); return next; });
  };
  const report = (index, comment) => sendReport({
    question: messages[index - 1]?.content ?? "", answer: messages[index].content, comment: `Mistake reported: ${comment}`,
    religion: "Buddhism", language: LANGUAGES.find((l) => l.code === language).name,
  });

  const busy = phase !== "idle";
  const panel = useMemo(() => ({ t, language, chats, chatId }), [t, language, chats, chatId]);
  const panelActions = { onOpen: openChat, onDelete: deleteChat, onNew: () => openChat(null), onMeditate: () => setDialog("meditation") };
  const status = phase === "listening" ? t.listening : phase === "hearing" ? t.hearing : "";

  return (
    <div className={`app lang-${language}${large ? " large" : ""}`}>
      <aside className="side"><SidePanel {...panel} {...panelActions} /></aside>

      <div className="main">
        <header className="top">
          <button type="button" className="icon-button menu-button" onClick={() => setDialog("menu")} aria-label={t.menu}><FaBars /></button>
          <h1>{t.brand}</h1>
          <div className="languages" role="group" aria-label={t.language}>
            {LANGUAGES.map((l) => (
              <button key={l.code} type="button" lang={l.code} aria-pressed={l.code === language} onClick={() => change({ language: l.code })}>{l.name}</button>
            ))}
          </div>
        </header>

        <main className="thread">
          <div className="column">
            {messages.length === 0 ? (
              <section className="welcome">
                <div className="welcome-sky"><Moon /><PoyaLine t={t} language={language} /></div>
                <h2>{t.greeting}</h2>
                <p>{t.intro}</p>
                <div className="suggestions">
                  {t.starters.map((s) => <button key={s} type="button" onClick={() => ask(s)}>{s}</button>)}
                </div>
                <p className="small">{t.note} {t.privacy}</p>
              </section>
            ) : messages.map((m, i) => m.role === "user"
              ? <p key={m.id} className="question" ref={i === messages.length - 2 ? lastQuestion : null}>{m.content}</p>
              : (
                <div key={m.id} className="reply" aria-live={i === messages.length - 1 ? "polite" : undefined} aria-busy={!m.done}>
                  <Answer message={m} question={messages[i - 1]?.content ?? ""} isLast={i === messages.length - 1}
                    onAsk={ask} onSpeak={() => readAloud(m)} onReport={() => setDialog({ report: i })}
                    speaking={speakingId === m.id} {...{ t, language, canSpeak, busy }} />
                  {m.error && (
                    <p className="problem" role="alert">
                      {t.errors[m.error] ?? t.errors.busy}
                      {i === messages.length - 1 && !busy && (
                        <button type="button" onClick={() => ask(messages[i - 1].content, { base: messages.slice(0, i - 1) })}>{t.retry}</button>
                      )}
                    </p>
                  )}
                </div>
              ))}
          </div>
        </main>

        <footer className="composer">
          <div className="column">
            {waking && <p className="status" role="status">{t.waking}</p>}
            {notice && <p className="status problem" role="alert">{t.errors[notice]}</p>}
            {(status || talkMode) && <p className="status" role="status">{status || t.talkOn}</p>}
            <form onSubmit={(e) => { e.preventDefault(); if (!busy) ask(draft); }}>
              <textarea ref={input} rows={1} value={draft} maxLength={2000} placeholder={t.placeholder} aria-label={t.placeholder}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && matchMedia("(pointer: fine)").matches) {
                    e.preventDefault();
                    if (!busy) ask(draft);
                  }
                }} />
              {phase === "answering" ? (
                <button type="button" className="round" onClick={stopEverything} aria-label={t.stop}><FaStop /></button>
              ) : draft.trim() ? (
                <button type="submit" className="round" disabled={busy} aria-label={t.send}><FaArrowUp /></button>
              ) : canRecord && support.listen && (
                <button type="button" className={`round mic ${phase}`} style={{ "--level": level }} disabled={phase === "hearing"}
                  onClick={micTap} aria-label={phase === "listening" ? t.finish : t.speak}>
                  {phase === "listening" ? <FaStop /> : <FaMicrophone />}
                </button>
              )}
            </form>
            <div className="options">
              {canRecord && support.listen && canSpeak && (
                <button type="button" aria-pressed={talkMode} disabled={!talkMode && busy} onClick={toggleTalk}>
                  {talkMode ? <FaXmark aria-hidden="true" /> : <FaMicrophone aria-hidden="true" />}{talkMode ? t.endTalk : t.talkMode}
                </button>
              )}
              <button type="button" onClick={() => change({ length: length === "full" ? "short" : "full" })}>{length === "full" ? t.full : t.short}</button>
              <button type="button" className="text-size" aria-pressed={large} aria-label={t.largeText} title={t.largeText} onClick={() => change({ large: !large })}>{t.letter}</button>
            </div>
          </div>
        </footer>
      </div>

      {dialog === "menu" && (
        <Dialog title={t.brand} onClose={() => setDialog(null)} closeLabel={t.close} className="drawer"><SidePanel {...panel} {...panelActions} /></Dialog>
      )}
      {dialog === "meditation" && <Meditation t={t} onClose={() => setDialog(null)} />}
      {dialog?.report && <ReportDialog t={t} onClose={() => setDialog(null)} onSend={(text) => report(dialog.report, text)} />}
    </div>
  );
}
