const CHATS = "dhamma.chats";
const SETTINGS = "dhamma.settings";
const MAX_CHATS = 30;

// Storage can be full or blocked (private windows); the chat must still work then.
function read(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function write(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* not saved */ }
}

export const loadChats = () => read(CHATS, []);
export const saveChats = (chats) => write(CHATS, chats.slice(0, MAX_CHATS));
export const loadSettings = () => ({ language: "si", length: "full", large: false, ...read(SETTINGS, {}) });
export const saveSettings = (settings) => write(SETTINGS, settings);
