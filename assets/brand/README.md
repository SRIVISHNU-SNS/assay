<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo-fullmark-reverse.svg">
    <img src="logo-fullmark.svg" alt="Assay" width="220">
  </picture>
</p>

# Brand

One plate, one letter.

The mark is a small piece of the halftone print: a wine tile carrying a 25-dot
screen with a bone **A** cut clean through it. The screen is the corpus a
verifier samples; the letter is the thing being measured. At 16 px the dots
recede and the A stays, so the same tile works from favicon to banner.

## Assets

| File | Use |
|---|---|
| `logo-fullmark.svg` | Mark and wordmark in wine, for light backgrounds. |
| `logo-fullmark-reverse.svg` | Mark and wordmark in bone, for dark and photographic backgrounds. |
| `logo-mark.svg` / `logo-mark-reverse.svg` | The mark on its own, for avatars and app icons. |
| `logo-wordmark.svg` / `logo-wordmark-reverse.svg` | The outlined wordmark on its own. |
| `favicon.svg` | Simplified mark (four corner dots) for 16 to 32 px. |
| `halftone.jpg` | Source halftone field, 2000 x 1125, supplied for the project. |
| `banner.jpg` | 1600 x 900 README banner: reverse fullmark on the halftone field. |
| `social-preview.jpg` | 1200 x 630 social preview: reverse fullmark, a short rule, and the tagline. |

The wordmark is Instrument Sans at weight 660, width 100, tracking -0.034 em,
converted to outlines so every file renders the same without webfonts.
GitHub does not read the social preview from the repository; upload
`social-preview.jpg` under Settings, General, Social preview.

## Palette

| Name | Hex | Role |
|---|---|---|
| Ink | `#1C0911` | Text on paper; dark backgrounds. |
| Wine | `#6B1136` | The mark, the wordmark, the plate. |
| Paper | `#F7EEEA` | Light backgrounds. |
| Bone | `#FFF6F3` | The letter and reverse mark; light text on wine. |

Four colors, no accents. In the mark the halftone dots are bone at 22% opacity
on wine; in the reverse mark they are wine at 20% opacity on bone.

## Usage

- On light backgrounds use `logo-fullmark.svg` or `logo-wordmark.svg`. On dark
  or photographic backgrounds use the `-reverse` files; the reverse mark sits
  directly on the halftone image without a container.
- Keep clear space around the mark of at least half the tile's width, and keep
  the mark at 16 px or larger on screen.
- Do not stretch, rotate, outline, recolor, or re-space the mark or wordmark.
  Do not set the wordmark in a different typeface.
- Use the supplied halftone image as it is; do not add gradients, glows, drop
  shadows, or extra colors to it.

## Type

Instrument Sans (variable), by Rodrigo Fuenzalida and Jordan Egstad, licensed
under the SIL Open Font License 1.1. Copyright 2022 The Instrument Sans Project
Authors (https://github.com/Instrument/instrument-sans). The SVGs use outlines,
so the font file is not redistributed here.
