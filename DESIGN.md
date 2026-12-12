---
name: Woodshed
description: Practise a guitar part with the guitar lifted out of the song.
colors:
  bar: "#1d5c99"
  ground: "#f3f4f2"
  surface: "#ffffff"
  text: "#15181b"
  muted: "#555e66"
  control-border: "#868e93"
  danger: "#b3261e"
  lake-blue: "#2670a8"
  fiesta-red: "#c6372f"
  surf-green: "#9ed3b6"
  shoreline-gold: "#c4a768"
  sonic-blue: "#a9c9da"
  burgundy-mist: "#86415a"
typography:
  display:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "3.25rem"
    fontWeight: 650
    letterSpacing: "-0.035em"
    lineHeight: 1.15
  title:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "1.3rem"
    fontWeight: 600
  body:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "16px"
    lineHeight: 1.5
rounded:
  control: "8px"
  card: "12px"
spacing:
  sm: "8px"
  md: "16px"
  lg: "24px"
components:
  button:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    height: "44px"
  chip-card:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.card}"
---

# Design System: Woodshed

## Overview

**Creative North Star: "Factory colours"**

Every song is painted in a vintage guitar finish, as on a factory custom-colour chart, so you recognise it before you
read it. The finishes are large flat fields; everything around them is plain and quiet. Modern and sleek type, no
texture, no imitation wood or metal.

## Colors

A lake-blue bar over a cool off-white ground, with six finishes. Each finish has four values (`frontend/src/ui/finishes.ts`):
`paint` (the field), `on` (text on it), `ink` (accent on light ground), `lift` (accent on dark ground).

**The One Finish Rule.** On a song page every live state (play, selected switch and speed, loop, progress, links, focus)
takes that song's finish. Elsewhere the accent is the bar's blue.

Dark theme follows the system: ground `#101315`, surface `#191d20`, bar `#17456f`.

## Typography

Geist, self-hosted (`@fontsource-variable/geist`). Headings are tight and medium-heavy; numbers that change use
tabular figures. Keycaps use the system monospace.

## Layout

One column up to 1312px with fluid side padding. The library is a grid of chips, `minmax(340px, 1fr)`. Add and Help
are 720px. Breakpoint 640px: the nav drops to its own row. The transport is sticky only when the window is at least
701px tall and 641px wide.

## Elevation & Depth

One soft offset shadow (`0 4px 16px rgba(21,24,27,.07)`) on panels and chips; none in the dark theme. Chips rise 3px on hover.

## Shapes

12px cards, 8px controls, round play buttons and speed presets.

## Components

- **Chip card:** paint field with waveform and play disc, then name, length, date, finish and saved loop. The whole
  card opens the song; delete sits above it. Non-finished states are written on the paint.
- **Buttons:** 44px minimum, 1px border; primary is filled with the accent.
- **Guitar switch:** three joined segments, On / Off / Only.
- **Mark:** a shed with a five-bar waveform in it (`frontend/src/ui/brand.tsx`, `public/favicon.svg`).

## Do's and Don'ts

### Do:
- **Do** keep finishes flat and large, and text on them in the finish's `on` colour.
- **Do** say a state in words as well as colour.
- **Do** keep controls 44px or larger.

### Don't:
- **Don't** add gradients, textures or imitation materials.
- **Don't** colour a control with a finish other than the open song's.
- **Don't** load fonts or assets from another site: the app works offline.
