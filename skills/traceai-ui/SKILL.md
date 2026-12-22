---
name: traceai-ui
description: Use when restyling or adding to the TraceAI frontend. Defines the light "operations console" look (warm off-white, deep navy, amber accent).
---

# TraceAI visual style

Source of the look: the owner's repo
`Abhay3600/Airport-Flight-Scheduling-and-Resource-Allocation-System`,
files `frontend/src/styles.css`, `landing.css` and `components/Layout.tsx`.
Copy the **look** only. That app uses React; TraceAI stays vanilla JS.

## Rules that must not break
- No framework, build step or third-party library. No `innerHTML`.
- No external requests (no Google Fonts links, no CDNs).
- Restyle only. Do not add, remove or change pages, features or API calls.
- Keep existing class names, ids and visible text that tests rely on. Add classes if needed.
- Works at 1024px width, with no horizontal page scroll.
- TraceAI now uses a light theme. This replaces "Dark theme" in SRS section 10; record it in DECISIONS.md.

## Fonts (self-hosted)
Put `.woff2` files in `frontend/assets/fonts/`, load with `@font-face` and `font-display: swap`, and include their OFL licence files.
- UI and headings: Manrope 300-600. Fallback: system-ui, 'Segoe UI', sans-serif
- Codes and small labels: JetBrains Mono 400-500. Fallback: Consolas, monospace
- Numbers: Inter 500-600 with `font-variant-numeric: tabular-nums`

## Tokens (put these in `:root`)
```css
--ink-rgb: 13 33 44;
--bg: #f7f4ef;        --ink: #0d212c;       --card: #ffffff;
--muted-bg: #f1f4f7;  --muted-text: rgb(13 33 44 / .58);
--border: #e3e9ef;    --border-strong: #cdd8e2;  --hair: #d7e2ea;
--accent: #f5b544;    --accent-ink: #b86e00;
--blue: #2f6bff;      --blue-light: #9bb8ff;
--ok: #0f8a57;        --ok-bg: #e3f5ec;
--bad: #c8443a;       --bad-bg: #fdf0ee;
--warn: #b86e00;      --warn-bg: #fdf1dc;
--info: #2453c9;      --info-bg: #eaf0ff;
--radius: 16px;       --radius-sm: 10px;    --control-h: 42px;
--ease: cubic-bezier(.22,1,.36,1);
--shadow: 0 1px 2px rgb(5 26 36/.05), 0 4px 10px rgb(5 26 36/.04), 0 14px 28px -14px rgb(5 26 36/.12);
--shadow-lift: 0 1px 2px rgb(5 26 36/.06), 0 12px 24px rgb(5 26 36/.06), 0 30px 60px -28px rgb(5 26 36/.25);
```
Spacing steps: 4, 8, 12, 16, 24, 32px. Body text 15px, line height 1.55.

## Type
- h1: clamp(26px, 2.4vw, 34px), weight 500, letter-spacing -0.03em
- h2: 17px / 600. h3: 15px / 600
- Micro-label (stat labels, table headers, sidebar group): mono 10.5px, uppercase, letter-spacing .14em, muted

## Shell
- Grid: 252px sidebar + content. Sidebar is sticky, full height, 16px padding.
- Sidebar panel floats: radius 24px, `rgb(255 255 255/.72)`, white border, backdrop blur 18px, soft shadow.
- Brand: logo, "TraceAI", micro-label under it.
- Nav links: 42px high, radius 12px, ink at 66%, small inline SVG icon.
  Hover: ink at 5% background. Active: navy background, white text, 6px amber dot at the right.
- Footer box in the sidebar (connection state and Operator): radius 16px, `#f6f8fa`, border.
- Header sits on the page background, not in a dark bar.

## Components
- Card: white, 1px `--hair` border, radius 16px, `--shadow`. Card header has a bottom border, padding 16px 24px.
- Stat card: micro-label, then 24px / 600 number. Hover lifts 2px with `--shadow-lift`.
- Button: pill (radius 999px), 42px high, white with strong border. Press: scale .97.
  Primary: navy, white text, soft navy shadow. Danger: red text and border; solid red only in confirm dialogs.
- Inputs: 42px, radius 12px, strong border. Focus: navy border and 3px `rgb(13 33 44/.12)` ring.
- Table: 14px, rows 11px 16px, sticky header on `#f8fafc`, row hover `#f5f8fb`.
- Badge: pill, 12px / 600, coloured text on its tinted background.
- Dialog: radius 20px, `--shadow-lift`, backdrop navy 35% with 4px blur.
- Toast: bottom right, radius 14px, slides up 12px in 260ms.
- Empty state: centred, muted, 48px vertical padding.

## Status colours (always with a text label)
| Meaning | Style |
|---|---|
| Watchlist none, camera inactive, Weak | neutral (muted) |
| Missing, severity medium | warn |
| Suspect, camera error, severity high | bad |
| Critical | solid `--bad`, white text |
| Person of interest, processing | info |
| Camera active, Match, completed, acknowledged | ok |

## Charts and heatmap
Bars `--blue`, gridlines `--border`, axis text muted. Heatmap: empty cells `--muted-bg`, filled cells `--blue` with stronger opacity for higher counts.

## Motion
150-260ms with `--ease`. Turn animation and lifting off under `prefers-reduced-motion`.

## Check before finishing
- Text contrast is readable on every page, including badges.
- No dark-theme colours are left.
- Normal and browser tests pass; screenshots of all 8 pages match this document.
