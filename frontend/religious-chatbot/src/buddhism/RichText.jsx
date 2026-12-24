/** Renders the small set of formatting the guide uses: paragraphs, lists, bold and [1] citations. */

function inline(text, onCite, known) {
  return text.split(/(\*\*[^*]+\*\*|\[\d+\])/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) return <strong key={i}>{part.slice(2, -2)}</strong>;
    const cite = part.match(/^\[(\d+)\]$/);
    if (!cite) return part.replaceAll("**", "");
    const n = Number(cite[1]);
    return known.has(n) ? <button key={i} type="button" className="cite" onClick={() => onCite(n)}>{n}</button> : null;
  });
}

export function RichText({ text, onCite, passages }) {
  const known = new Set(passages.map((p) => p.n));
  const blocks = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:(\d+)[.)]|[-*•])\s+(.*)/);
    const last = blocks.at(-1);
    if (!line) blocks.push({ type: "gap" });
    else if (item) {
      const type = item[1] ? "ol" : "ul";
      // Lists stay together across blank lines, so numbering carries on
      const open = last?.type === "gap" && blocks.at(-2)?.type === type ? (blocks.pop(), blocks.at(-1)) : last;
      if (open?.type === type) open.items.push(item[2]);
      else blocks.push({ type, start: Number(item[1] || 1), items: [item[2]] });
    } else if (last?.type === "p") last.text += `\n${line}`;
    else if (last?.items && raw.startsWith("  ")) last.items[last.items.length - 1] += `\n${line}`;
    else blocks.push({ type: "p", text: line.replace(/^#+\s*/, "") });
  }
  const show = (s) => inline(s, onCite, known);
  return blocks.map((b, i) => {
    if (b.type === "p") return <p key={i}>{show(b.text)}</p>;
    if (b.type === "ol") return <ol key={i} start={b.start}>{b.items.map((s, j) => <li key={j}>{show(s)}</li>)}</ol>;
    if (b.type === "ul") return <ul key={i}>{b.items.map((s, j) => <li key={j}>{show(s)}</li>)}</ul>;
    return null;
  });
}
