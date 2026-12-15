// The player's line icons: 24-unit strokes in currentColor, drawn for WikiTV.

const PATHS = {
  search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" /></>,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5.5M12 7.6v.1" /></>,
  panelClose: <><rect x="3" y="4" width="18" height="16" rx="2.5" /><path d="M15 4v16M8.5 9.5 11 12l-2.5 2.5" /></>,
  panelOpen: <><rect x="3" y="4" width="18" height="16" rx="2.5" /><path d="M15 4v16M10.5 9.5 8 12l2.5 2.5" /></>,
  sound: <><path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" /><path d="M15.5 9a4.2 4.2 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11" /></>,
  muted: <><path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" /><path d="m16 9.5 5 5M21 9.5l-5 5" /></>,
  play: <><path d="M7.5 5.2v13.6a.9.9 0 0 0 1.38.76l10.4-6.8a.9.9 0 0 0 0-1.52L8.88 4.44A.9.9 0 0 0 7.5 5.2z" fill="currentColor" /></>,
  pause: <><rect x="6" y="5" width="4.2" height="14" rx="1.2" fill="currentColor" stroke="none" /><rect x="13.8" y="5" width="4.2" height="14" rx="1.2" fill="currentColor" stroke="none" /></>,
  download: <><path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" /></>,
  read: <><path d="M3.5 5.5h5.5a3 3 0 0 1 3 3v11a2.5 2.5 0 0 0-2.5-2.5h-6zM20.5 5.5H15a3 3 0 0 0-3 3v11a2.5 2.5 0 0 1 2.5-2.5h6z" /></>,
  theater: <><rect x="3" y="5" width="18" height="14" rx="2.5" /><path d="M7 15.5V8.5h10" /></>,
  fullscreen: <><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" /></>,
  windowed: <><path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5" /></>,
  close: <><path d="M6 6l12 12M18 6 6 18" /></>,
  out: <><path d="M7 17 17 7M8.5 7H17v8.5" /></>,
  chevron: <><path d="m6.5 9.5 5.5 5.5 5.5-5.5" /></>,
  menu: <><path d="M4.5 7h15M4.5 12h15M4.5 17h15" /></>,
  captions: <><rect x="3" y="5.5" width="18" height="13" rx="2.5" /><path d="M10.6 10.4a2.1 2.1 0 1 0 0 3.2M16.6 10.4a2.1 2.1 0 1 0 0 3.2" /></>,
  power: <><path d="M12 3.8v7.4" /><path d="M7.3 6.7a7 7 0 1 0 9.4 0" /></>,
};

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 22 }: { name: IconName; size?: number }) {
  return (
    <svg className="wtv-icon" viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {PATHS[name]}
    </svg>
  );
}
