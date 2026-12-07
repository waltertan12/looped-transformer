# HTML page guidelines

Rules for every HTML page in this repo (`docs/visual/`, `docs/protein/visual/`, page templates in `scripts/`).
Read this before writing or restyling a page.

Source: "LLM UI Smells & How to Avoid Them", https://gist.github.com/birep/bb865b2799d3f86d55fde62d7911afbb.
Adopted 2026-12-06 after a test: v2 versions of the four pages, with these rules applied, replaced the originals.

## The one test
Every flourish must help the reader see where they are, what changed, or what to look at.
If it exists only to look designed, delete it.

## Do not

| smell | example | do instead |
|---|---|---|
| Tracked uppercase labels above headings ("eyebrows") | `LOOPED TRANSFORMER · ATTENTION VIEWER` over the h1 | The heading alone. Needed context goes in one plain line under the h1 (`.meta`) |
| Boxes around everything | Every section in a bordered, tinted panel. Grids of cards | Separate sections with a hairline and space. Keep a box only for a different kind of thing: controls, code examples, tooltips |
| Context leakage | "No hypothesis built in. Just look." (from the prompt), "needs your go-ahead", H-codes and idea codes in headings | Write for the reader's task. Hypothesis codes belong in the markdown docs, not page headings. A one-line "Data:" footer with the script path is fine, since the reader reruns it |
| Badges for normal states | Pulsing dots, "LIVE", uppercase pills | Status only for real states (pass / fail / open), as plain coloured words with the word itself carrying the meaning |
| Stock palettes | Purple `#6366f1` / `#8b5cf6`, 135° gradients, glow blobs. Also the "tasteful" fallback: cream paper, editorial serif, terracotta | Neutrals plus the series colours already in the pages (shallow blue, looped orange, deep green). No gradient where a flat colour works |
| Emoji and decorative icons | "🚀 Results", "✨ Findings" | None. An icon only if it adds meaning, from one consistent set |
| Sales copy | Elevate, Unleash, Supercharge, Seamless, Intuitive | Literal, plain sentences. Headings state the finding |

## Also (Walter's preferences)
- No fixed-width text caps and no balanced headings: no `max-width: 68ch` on `p` / `li`, no `text-wrap: balance`. Text runs to the edge of the column. The page column itself keeps a max width (about 880–960px) so charts don't stretch.
- Labels and controls in sentence case.
- Plain language, few words, no semicolons. What / why / result / meaning.
- Every page works in light and dark, and at phone width.
