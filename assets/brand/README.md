<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assay-fullmark-reverse.svg">
    <img src="assay-fullmark.svg" alt="Assay" width="220">
  </picture>
</p>

# Brand

One dot, held between two bounds.

Assay samples a verifier and bounds what the sample cannot prove. The mark is
that sentence at its smallest: one halftone dot set low between two square
brackets. The brackets are the bounds, the dot is the cell the screen found,
and the headroom above it is the room a guarantee needs. It is a mark drawn
from the machinery, not a letter in a tile.

The wordmark sets **assay** in Instrument Serif, tracked a little tight and
converted to outlines. The serif reads like a printed plate rather than a
software badge, and it keeps the dot tied to the supplied halftone image.
Together the fullmark locks the mark to the x-height band of the wordmark, so
the dot sits on the same baseline as the letters.

![Assay brand sheet: fullmark, mark sizes, favicon plate, type specimen, and palette](brand-sheet.jpg)

## Assets

| File | Use |
|---|---|
| `assay-fullmark.svg` / `assay-fullmark-reverse.svg` | Mark and wordmark in wine or bone, for light or dark and photographic backgrounds. |
| `assay-mark.svg` / `assay-mark-reverse.svg` | The bracket-and-dot mark on its own, on a 64-unit grid. |
| `assay-wordmark.svg` / `assay-wordmark-reverse.svg` | The outlined wordmark on its own. |
| `favicon.svg` | Bone mark on a sharp wine plate, for 16 to 32 px. |
| `avatar.svg` / `avatar.png` | 512-unit plate and a 1024 px PNG for GitHub profiles, organizations, and listings. |
| `brand-sheet.jpg` | 1600 x 1040 reference sheet: lockups, sizes, type, and palette. |
| `halftone.jpg` | Source halftone field, 2000 x 1125, supplied for the project. |
| `readme-banner.jpg` | 1600 x 900 README banner: reverse fullmark on the halftone field. |
| `social-preview.jpg` | 1200 x 630 social preview: reverse fullmark, a short rule, and the tagline. |

The mark is built on a 64-unit grid: brackets inset 14, arm 11, stroke 7.5,
from y = 8 to y = 56; the dot sits at (32, 39) with radius 7.2. The fullmark
scales the mark to 76 units beside a 100-unit wordmark with a 17-unit gap and
a 2-unit pad. All SVGs carry a `<title>` and `aria-label`.

The wordmark is Instrument Serif Regular, tracking -0.025 em, converted to
outlines so every file renders the same without webfonts. GitHub does not
read the social preview from the repository; upload `social-preview.jpg` under
Settings, General, Social preview, and use `avatar.png` for the account or
organization picture.

## Palette

| Name | Hex | Role |
|---|---|---|
| Ink | `#1C0911` | Text on paper; dark backgrounds. |
| Wine | `#6B1136` | The mark, wordmark, favicon plate, and links. |
| Paper | `#F7EEEA` | Light backgrounds. |
| Bone | `#FFF6F3` | Reverse mark and wordmark; light text on wine and photographs. |

Four colors and no accents. On the halftone image the reverse fullmark sits
directly on the print, with a plain ink veil at the left for legibility.

## Type

Instrument Serif Regular, by Rodrigo Fuenzalida, licensed under the SIL Open
Font License 1.1. Copyright 2022 The Instrument Serif Project Authors
(https://github.com/Instrument/instrument-serif).

Instrument Sans, by Rodrigo Fuenzalida and Jordan Egstad, licensed under the
SIL Open Font License 1.1. Copyright 2022 The Instrument Sans Project Authors
(https://github.com/Instrument/instrument-sans). It sets taglines, labels,
and the brand sheet.

Both are outlined in every SVG, so the font files are not redistributed here.

## Usage

- On light backgrounds use `assay-fullmark.svg`, `assay-mark.svg`, or
  `assay-wordmark.svg`. On dark or photographic backgrounds use the `-reverse`
  files. Use the plate files for favicons, avatars, and app icons, not the
  bare mark on a colored field.
- Keep clear space around the mark of at least a quarter of its width, and do
  not set the mark below 16 px or the fullmark below 120 px wide.
- Do not stretch, rotate, outline, recolor, shadow, or re-space the mark or
  wordmark. Do not set the wordmark in a different typeface or add a container
  around it.
- Use the supplied halftone image as it is; do not add gradients, glows, drop
  shadows, or extra colors to it.
