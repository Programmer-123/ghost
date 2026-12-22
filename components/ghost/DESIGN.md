# The Ghost look: "Afterimage"

3 December 2026. This is the one look for the demo and the product. It replaces the
hackathon landing design (charcoal and mint, rounded cards, pill buttons). Tokens and
helper classes live in `components/ghost/ghost.css`; the shared building blocks (tags,
summaries, segments, rows, fields) in `components/ghost/blocks.tsx`; the site header and
footer in `components/layout/site-shell.css`; the swing view's sliders in
`app/ghost/swing-view.css`; shared class strings in `app/ghost/look.ts`. The coach site
(getregroove.com) carries the same look in one sheet of its own, `app/coach/coach.css`, with
its buttons and fields in `components/ghost/controls.tsx`. A change to the look goes in both.

The idea: a swing is a long exposure. The stage is black, and the only decoration is
light: the player in orange, the ghost in cyan, drawn as fine lines. Everything around
it behaves like an instrument: ruled regions, small capitals, exact numbers.

## Rules

1. **Black, and light.** Background `#000`. No gradients as decoration, no glow, no drop
   shadows, no blurred glass. Regions are separated by hairlines (`border`, `--line`),
   not by filled cards.
2. **Square.** `--radius` is 0. Buttons, badges, fields and boxes have sharp corners.
   Only small status dots and the round play button are round.
3. **Colour means something.** Orange `--you` = what the player did. Cyan `--ghost` =
   the ghost or the fix. Violet `--reference` = the reference layers. Amber `--mock` =
   MOCK. Red `--destructive` = an error. Everything else is white, `--soft` or
   `--muted-foreground`. Never use orange or cyan as plain decoration.
4. **Three faces.** Sora (thin, 200 to 300) for headings and body. DM Mono capitals with
   wide tracking for labels, buttons and read-outs (`look.label`, `.ghost-label`).
   Instrument Serif italic for the coach's own words only (`.ghost-voice`).
5. **Numbers are read-outs.** Monospaced, tabular, with their unit on the same line
   (`look.value`, `.ghost-num`). A big figure is thin (`.ghost-display`).
6. **Labels are bracketed.** `[ PREDICTED ]`, `[ MEASURED ]`, `[ MOCK ]`, `[ SAMPLE ]`.
   `Tag` and `HonestyTag` (`blocks.tsx`) draw them; their colour comes only from a tone,
   never from a `text-*` class. An honesty label is never dropped, shortened or moved away
   from its number.
7. **Dense, but visual.** Short bold rows, not paragraphs. One line of lede, and the
   full wording behind a native `<details>` disclosure opened by a `Summary`.
8. **Calm.** Nothing moves unless the swing is playing or the viewer acts. Transitions
   are short colour changes. Honour `prefers-reduced-motion`.
9. **A real grid.** Regions sit beside or under each other. Nothing is laid over the
   3D view except its name, a small key and the on-court tags, and those keep clear of
   the figures (`data-tag-avoid`).

## Building blocks

The shared components are in `components/ghost/blocks.tsx`; import them from
`@/components/ghost/blocks`. They hold no state, so the server-rendered evidence page and
the client panels use the same ones. Their styles are in `ghost.css` (the tag is unlayered,
so its colour can't be overridden; the rest sit in `@layer components`, so a width or a
padding utility on the same element still applies). Use these instead of writing the
classes or a look-alike by hand.

| Need | Use |
| --- | --- |
| An honesty label (MEASURED, PREDICTED, MOCK, ASSUMED, a model's basis line) | `<HonestyTag label="…" />`: the words as given, the colour from `honestyTone` (MEASURED orange, PREDICTED cyan, any label that says MOCK amber, FITTED and RECORDED white, the rest grey). `wrap` lets a long one break |
| Any other bracketed status (`[ LIVE ]`, `[ RECORDED ]`, `[ REFUSED ]`) | `<Tag tone="…">`: `you`, `ghost`, `reference`, `mock`, `plain`, `soft` (the default), `muted`, `error`. An icon inside sits before the words |
| A disclosure | a native `<details>` with `<Summary>` first: a mono label, 44 px, `+` closed and `−` open. Utilities on it set width and padding. On the evidence page, `Disclosure` (`app/ghost/evidence/bits.tsx`) wraps it with the indented body |
| A choice of two to four values | `<Segments aria-label="…">` holding `<Segment pressed={…} onClick={…}>` cells; `vertical` stacks them. The chosen cell has a white border |
| A select | `<SelectField>`: square, hairline, mono, 44 px, as wide as its column (`w-auto` or a width utility to change that) |
| A stack of ruled rows | `<Rows>`: a hairline over each row and under the last; `as="ol" \| "ul" \| "dl"` keeps a list a list. Rows inside need no border of their own |
| A count of right answers | `<Pips lit hollow dim />`, hidden from screen readers; the same numbers are always written beside it |
| Made-up data on screen | `<MockNote>` (an amber dashed box led by `[ MOCK ]`; `label="MOCK EXAMPLE"` for other words). Inside a panel's header, `<HonestyTag label="MOCK DATA" />` |
| A region | `look.card` (hairline border, no fill) with `look.pad` |
| A small heading over a region | `look.label` in `text-foreground` |
| A region title | `look.title` |
| A page or step heading | `ghost-swing-display` at 30 to 40 px |
| A button | `Button`; the default variant is the one white action on a screen, `outline` for the rest, `ghost` for the least important |
| A toggle | `Button variant="outline"` with `aria-pressed` |
| A key to a drawn line | a 16 px line in the line's colour, the name as `look.label` in that colour, the detail in `--soft` (see `scene-legend.tsx`) |
| A table of values | ruled rows (`Rows`, or `border-t` rows in a `<table>`), label left, mono value right |
| The coach's words | `blockquote.ghost-voice`, cyan when it is the fix |
| The 3D view's frame | `.ghost-hud` (corner marks) on a `relative` box |
| A slider | `input.ghost-swing-range`; inside `.ghost-swing-film` it becomes the film strip |

`Badge` (`components/ui/badge.tsx`) is themed to look like a tag for code outside the Ghost
pages (the upload page); inside `app/ghost` and `components/ghost` use `Tag` or
`HonestyTag`. A tool call in the coach agent's log is the one summary laid out as a row of
its own: it puts a `span.ghost-mark` where the `+` / `−` goes.

## The 3D replay (`app/ghost/skeleton-scene.ts`)

Motion capture drawn in light. Bones are lines of one pixel weight at any distance, joints
are small hollow markers, the head is a fine oval. The ghost is drawn under the player and
a little wider, so where the two coincide it shows as a cyan edge. Behind each figure the
hitting wrist's path is drawn for the whole swing, faint ahead of the replay and bright
behind it, with a few strobe poses of the arm that fade as the figure leaves them
(`swing-motion.ts`). The court is neutral hairlines on a 1 m grid. Ball paths are fine
lines with hollow markers at each bounce, a survey mark where they land and a bracketed
tag. Display only: every point is a joint or a path point from the files, drawn where it is.
A joint the file marks as guessed, and anything drawn from it, is faded and dashed.

## What never changes with the look

- Every number on screen comes from the code or the files, unchanged.
- MEASURED, PREDICTED and MOCK labels stay on what they label.
- Orange and cyan keep their meaning.
- Keyboard access, visible focus (a 1 px white outline), 44 px targets, labelled controls.
