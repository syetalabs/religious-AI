import { useId } from "react";
import { moonPhase, nextPoya } from "./dhamma";

/** The moon as it looks tonight, seen from Sri Lanka. */
export function Moon({ phase = moonPhase() }) {
  const id = useId();
  const r = 48;
  const waxing = phase < 0.5;
  // The terminator is half an ellipse whose width follows the phase
  const rx = Math.abs(Math.cos(2 * Math.PI * phase)) * r;
  const gibbous = phase > 0.25 && phase < 0.75;
  const lit = waxing
    ? `M50 2 A${r} ${r} 0 0 1 50 98 A${rx} ${r} 0 0 ${gibbous ? 1 : 0} 50 2Z`
    : `M50 2 A${r} ${r} 0 0 0 50 98 A${rx} ${r} 0 0 ${gibbous ? 0 : 1} 50 2Z`;
  return (
    <svg className="moon" viewBox="0 0 100 100" aria-hidden="true">
      <clipPath id={id}><path d={lit} /></clipPath>
      <circle cx="50" cy="50" r={r} fill="var(--night-soft)" />
      <g clipPath={`url(#${id})`}>
        <circle cx="50" cy="50" r={r} fill="var(--moon)" />
        <g fill="var(--moon-shade)">
          <path d="M31 24c9-7 21-4 22 5s-8 9-10 16-13 6-17-2-3-13 5-19Z" />
          <path d="M57 33c6-4 14 0 13 7s-9 9-14 5-4-9 1-12Z" />
          <path d="M44 62c8-3 17 1 17 8s-10 9-17 6-8-11 0-14Z" />
          <circle cx="74" cy="60" r="4" /><circle cx="28" cy="63" r="5" /><circle cx="65" cy="20" r="3" />
        </g>
      </g>
    </svg>
  );
}

export function PoyaLine({ t, language }) {
  const poya = nextPoya();
  if (!poya) return null;
  const name = poya.name[language];
  return <p className="poya">{poya.days === 0 ? t.poyaToday(name) : t.poyaIn(name, poya.days)}</p>;
}
