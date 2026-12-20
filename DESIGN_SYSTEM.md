# ChunkHound Design System

Agent-executable brand specification. All values are final computed tokens — apply directly, no interpretation needed.

## Brand Identity

- **Wordmark:** "ChunkHound" in Inter 700, trailing cyan accent dot (circle, `#22d3ee`)
- **Headline:** "Every agent needs a hound." (source: `site/src/lib/positioning.json`)
- **Personality:** Exciting + likeable. Cutting-edge but approachable.
- **PAD Profile:** Pleasure High, Arousal High, Dominance Medium
- **Logo:** SVG service dog illustration. Min clearspace = logo width around all sides. Use on `--brand-surface` or the light page surface (`--bg-page` in light mode) only.
- **Brand motif:** the hound mark may also be used as a decorative watermark on `--brand-surface` — cropped, masked, and at or below 12% opacity. It is then a texture, never a lockup: the clearspace rule and the full-opacity usage do not apply, but it must stay `aria-hidden`, non-interactive, and clear of body copy.

## Color Tokens

### Primary — Cyan / Teal

| Shade | Hex |
|-------|---------|
| 50 | `#ecfeff` |
| 100 | `#cffafe` |
| 200 | `#a5f3fc` |
| 300 | `#67e8f9` |
| 400 | `#22d3ee` |
| 500 | `#0891b2` |
| 600 | `#0e7490` |
| 700 | `#155e75` |
| 800 | `#164e63` |
| 900 | `#083344` |
| 950 | `#06262f` |

### Neutral — achromatic gray

| Shade | Hex |
|-------|---------|
| 50 | `#f4f4f4` |
| 100 | `#e8e8e8` |
| 200 | `#d3d3d3` |
| 300 | `#b7b7b7` |
| 400 | `#9b9b9b` |
| 500 | `#808080` |
| 600 | `#666666` |
| 700 | `#4f4f4f` |
| 800 | `#3c3c3c` |
| 900 | `#2b2b2b` |
| 950 | `#212121` |

### Semantic

| Role | Light | Dark |
|---------|---------|---------|
| Error | `#a93c39` | `#e7736d` |
| Warning | `#8d5906` | `#c98e43` |
| Success | `#097a45` | `#51b278` |

Semantic backgrounds: color at `12%` opacity (light) / `18%` opacity (dark). Semantic borders: color at `20%` opacity.

### Code Surface Accent

`--code-accent: #22d3ee` — Cyan accent for dark code panels in both themes. Use instead of `--primary` when content appears on `--code-bg`.

`--code-muted: #9b9b9b` — Muted text for dark code panels. Use instead of page text tokens on `--code-bg`.

### Brand Surface

`--brand-surface: #21221e` — the sanctioned backdrop for the hound mark and the page's closing section. It is **theme-invariant**: the page's dark bookend must not move with the OS theme. Its companions (`--on-brand-surface`, `--on-brand-muted`, `--brand-cta`, `--on-brand-cta`, `--brand-border`) are invariant for the same reason, and are only legal on a brand surface. The brand CTA pair (`--brand-cta` fill, `--on-brand-cta` text) is deliberately not `--primary`: `--primary` inverts between themes, which would flip the same button from dull teal to bright cyan on the same surface. So the brand surface takes the fixed brand pair (`.btn--brand`) and a page surface takes the theme-adaptive `--primary`/`--on-primary` pair (`.btn--page`).

### Light Mode

| Token | Value |
|-------|-------|
| `--bg-page` | `#f4f4f4` (neutral-50) |
| `--bg-surface` | `#ffffff` |
| `--bg-muted` | `#e8e8e8` (neutral-100) |
| `--text-primary` | `#212121` (neutral-950) |
| `--text-secondary` | `#5f5f5f` |
| `--text-tertiary` | `#676767` |
| `--text-muted` | `#707070` |
| `--border-color` | `#d3d3d3` (neutral-200) |
| `--border-subtle` | `#e8e8e8` (neutral-100) |
| `--border-separator` | `rgba(0, 0, 0, 0.10)` |
| `--primary` | `#0e7490` (primary-600) |
| `--primary-bright` | `#22d3ee` (primary-400) |
| `--primary-bg` | `#cffafe` (primary-100) |
| `--on-primary` | `#ffffff` |
| `--link` | `#0e7490` (primary-600) |
| `--link-hover` | `#155e75` (primary-700) |
| `--link-visited` | `#164e63` (primary-800) |
| `--link-on-primary-bg` | `#155e75` (primary-700) |
| `--code-bg` | `#2b2b2b` (neutral-900) |
| `--code-text` | `#d3d3d3` (neutral-200) |
| `--code-muted` | `#9b9b9b` (neutral-400) |
| `--code-accent` | `#22d3ee` (primary-400) |

### Dark Mode

| Token | Value |
|-------|-------|
| `--bg-page` | `#2b2b2b` (neutral-900) |
| `--bg-surface` | `#3c3c3c` (neutral-800) |
| `--bg-muted` | `#4f4f4f` (neutral-700) |
| `--text-primary` | `#f4f4f4` (neutral-50) |
| `--text-secondary` | `#c2c2c2` |
| `--text-tertiary` | `#aaaaaa` |
| `--text-muted` | `#949494` |
| `--border-color` | `#4f4f4f` (neutral-700) |
| `--border-subtle` | `#3c3c3c` (neutral-800) |
| `--border-separator` | `rgba(255, 255, 255, 0.07)` |
| `--primary` | `#22d3ee` (primary-400) |
| `--primary-bright` | `#0891b2` (primary-500) |
| `--primary-bg` | `#164e63` (primary-800) |
| `--on-primary` | `#083344` (primary-900) |
| `--link` | `#22d3ee` (primary-400) |
| `--link-hover` | `#a5f3fc` (primary-200) |
| `--link-visited` | `#cffafe` (primary-100) |
| `--link-on-primary-bg` | `#a5f3fc` (primary-200) |
| `--code-bg` | `#212121` (neutral-950) |
| `--code-text` | `#d3d3d3` (neutral-200) |
| `--code-muted` | `#9b9b9b` (neutral-400) |
| `--code-accent` | `#22d3ee` (primary-400) |

### Code Syntax Highlighting

| Role | Light | Dark |
|------|-------|------|
| Keyword / accent | `#0e7490` | `#22d3ee` |
| String | `#155e75` | `#ecfeff` |
| Comment | `#9b9b9b` | `#666666` |
| Inline code bg | `#cffafe` | `#164e63` |
| Inline code text | `--on-primary-bg` (`--text-primary`) | `--on-primary-bg` (`--text-primary`) |
| Search match bg | `rgba(14,116,144,0.15)` (light) / `rgba(34,211,238,0.2)` (dark) |
| Search match text | `#0e7490` (light) / `#22d3ee` (dark) |

## Typography

### Font Stack

| Role | Family | Fallback |
|------|--------|----------|
| UI / Body | Inter | system-ui, -apple-system, sans-serif |
| Code | JetBrains Mono | monospace |

### Type Scale — Major Third (1.250), 16px base, 4px grid snap

| Token | Size | Line Height | Weight | Use |
|-------|------|-------------|--------|-----|
| `--text-4xl` | 31–49px fluid | 1.22 | 700 | Page title |
| `--text-3xl` | 28–39px fluid | 1.23 | 700 | Major heading |
| `--text-2xl` | 25–31px fluid | 1.16 | 600 | Section heading |
| `--text-xl` | 25px | 32px | 600 | Subheading |
| `--text-lg` | 20px | 32px | 500 | Lead paragraph |
| `--text-base` | 16px | 24px | 400 | Body text |
| `--text-sm` | 13px | 20px | 400 | Caption, metadata |
| `--text-xs` | 10px | 16px | 600 | Label, overline |

Display tiers (`4xl`–`2xl`) are **fluid**: `clamp(min, rem + vw, max)` ramps them
across a 320→1440px viewport, then the `>=1600px` block steps the tokens up. The
`rem` term keeps browser zoom working (WCAG 1.4.4 — pure `vw` fails it); the unitless
line heights track the fluid size. Body tiers stay fixed on the 4px grid.
Every font size comes from these tokens: no raw `px`/`rem` values outside the
code, terminal, and brand-lockup surfaces (see Code Blocks and Brand Identity). The
lockup pins the nav brand at its own fixed 18px/16px so it never scales with the
page's fluid type. If a size is missing, add a tier — never hardcode one.

### Weight Usage

| Weight | Role |
|--------|------|
| 400 | Body, caption |
| 500 | Lead text, body emphasis |
| 600 | Headings (2xl, xl), labels, section titles, controls / actions |
| 700 | Display headings (3xl, 4xl), wordmark |

### Heading Weight Mapping

Element mapping of the roles above, declared once globally — a heading must
never fall through to the browser's `bold` default:

| Element | Weight |
|---------|--------|
| `h1` | 700 |
| `h2`, `h3`, `h4` | 600 |

### Section Title Pattern

Uppercase, `--text-xs`, weight 600, letter-spacing `0.12em`, color `--text-tertiary`.
Dense, chrome-adjacent micro-labels (diagram band labels, control badges) tighten
to `0.08em`, and docs-sidebar chrome to `0.05em`: the tracking axis trades air for
density as the label's container narrows.

## Spatial System

### Spacing — 4px base, hybrid geometric

| Token | Value |
|-------|-------|
| `--space-0` | 0 |
| `--space-1` | 4px |
| `--space-2` | 8px |
| `--space-3` | 12px |
| `--space-4` | 16px |
| `--space-5` | 24px |
| `--space-6` | 32px |
| `--space-7` | 40px |
| `--space-8` | 48px |
| `--space-9` | 64px |
| `--space-10` | 80px |

### Gestalt Proximity

- Within component: `space-2` (8px)
- Within group: `space-4` (16px)
- Between groups: `space-5`–`space-6` (24–32px)
- Between sections: `space-8`–`space-10` (48–80px)

Ratio between adjacent tiers must be >= 2x for grouping to be perceptible.

### Border Radius — High pleasure, 6px base

| Token | Value |
|-------|-------|
| `--radius-none` | 0 |
| `--radius-sm` | 3px |
| `--radius-md` | 6px |
| `--radius-control` | `var(--radius-md)` (6px) |
| `--radius-lg` | 9px |
| `--radius-xl` | 12px |
| `--radius-2xl` | 18px |
| `--radius-full` | 9999px (pill) |

**Semantic radius overrides:**
- Error/warning alerts: `--radius-sm` (sharper = threat congruent)
- Success alerts: `--radius-lg` (rounder = positive valence)
- Controls: `--radius-control` — the ONE source for inputs, selects, toggles, and option rows
- Buttons: `--radius-full` (pill) — see Component Patterns → Buttons
- Cards/panels: `--radius-xl`
- Code blocks: `--radius-md`
- Inputs/search bars: `--radius-control`
- Pills/tags: `--radius-full`

Focus is a state, not a shape: a focus state never sets geometry (no radius, width,
or height). A focus rule that writes geometry silently reshapes whichever control it
lands on, which is how the nav toggles got squared and the CTA needed a radius pin.

### Border Weight — Medium dominance

| Token | Width | Use |
|-------|-------|-----|
| `--border-w-subtle` | 1px | Separators, inner lines — paint `--border-separator` |
| `--border-w-default` | 1px | Cards, inputs, table rules |
| `--border-w-emphasis` | 2px | Active/focus states, hero callout |
| `--border-w-strong` | 2px (high contrast) | Section dividers |
| `--border-w-accent` | 3px | Accent indicators, progress bars |

Max ~4 visible borders per viewport section. Prefer spacing and surface tone over borders.

Separators are a tone, not a width. Every line that divides content paints
`--border-separator`: a translucent ink (`rgba(0, 0, 0, 0.10)` light,
`rgba(255, 255, 255, 0.07)` dark) that composites to ~1.25:1 on the page, the
band, and raised cards. A fixed hex cannot do this: a tone tuned for the band
reads ~1.39:1 on the dark page and ~1.08:1 on a dark card. The ink stays one
step below `--border-color` on the same surface. Figure strokes, table rules,
component outlines, and control borders are geometry, not seams, and keep their
own tokens; on a code surface a separator takes the code-surface ink.

### Target Sizes — WCAG compliant (Fitts' law)

| Token | Height | Horizontal Padding | Level |
|-------|--------|--------------------|-------|
| `--target-sm` | 32px | 16px | AA |
| `--target-md` | 40px | 24px | AA |
| `--target-lg` | 48px | 32px | AAA |
| `--target-xl` | 56px | 48px | AAA |

### Layout

- Max content width: `1440px`, centered — one shell width for nav, docs, and
  landing sections, all via `--container-max`; display type is fluid below the
  ramp's 1440px cap and the scale grows >=1600px
- Section padding: `space-10` vertical, `space-6` horizontal
- Grid gap: `space-5` (24px) default
- Container: `max-width: var(--container-max); margin: 0 auto`
- Large desktops (>=1600px): type scale tokens increase ~118% for viewing distance
- Hero: one full-bleed code surface (`--code-bg`). The `h1` and lead subhead lead it, then the action row — the quiet star link (`Star on GitHub` with the live count), then the primary text CTA (`Build your hound`) — then the **index-to-agents flow** (`HeroFlow.astro`). The flow makes the product boundary visible in one direction: the ChunkHound mark, labelled `ChunkHound / local index`, feeds a 3×3 grid of the nine supported agents, imported from the configurator's `editors` list so the hero cannot drift from what the setup supports. Three hairlines — one per grid row, never one per agent — pulse .6s apart (0 / .6s / 1.2s); each landing gives one tile of that row a faint receipt, and the next landing hands it to the next tile of the same row (three-wave loop per row, shuffled order). Narrow tiers stack the picture and swap the hairlines for one trunk. The agent grid is a labelled list; a dashed tile beneath it states the open set — any other agent that connects via MCP or the CLI — without inventing a tenth logo; it takes the same faint receipt one beat after the third row, once per loop. Beams, trunk and mark are decorative. The mark's halo breathes on its own slow cycle — far slower than the hairline wave — so the source reads as ambient light, never as a beat marker. Motion is decoration only and reduced motion freezes it (the halo returns to its resting tone). The terminal transcript moved to the lower `#full-run` proof inside the research story.
- Scale section (`#scale`): one community plate (`ContributorMap.astro`) states the origin and its people. Wide viewports (>=1100px) split the figure asymmetrically — a 5fr left rail anchored to the page's left axis and a 7fr map column, separated by a 48px gap with no seam rule (distinct from the deployment equal halves). The rail opens with the live GitHub star receipt: the GitHub mark, the count in large mono (it joins the shared count-up on first reveal via the live-fetch announcement, settling to the exact compact value), its label, and one compact `Star on GitHub` CTA on the shared page-button recipe. Beneath it sits the **facts cloud** — one flat product record in narrative order: license (free & open), deployment (local-first), interfaces (CLI · MCP), then outcomes (your index stays private · control your costs). The facts are bare accent-icon text at the body tier (`--text-base`/500/`--text-secondary`, `--primary` icons), laid out in one even two-column field (single column below 600px) with no chip chrome, border, padding, or divider; always lit. The icons carry their angle: an open lock for free/open access, a laptop for local-first, terminal/plugs for the interfaces, a shield for privacy, and a currency mark for cost control. The engine link and one compact inline disclaimer label + text close the rail, so the figure border closes the section. The right column owns the generated contributor count directly above the map (replacing the old legend), then the map, then the date caption link, which closes the figure as its last direct child. The old `1 dot = 1 contributor`, `placed by public profile`, and `No public location` labels plus the hollow cohort row are gone; profiles with no location stay only in the screen-reader text alternative. Below 1100px the figure stacks in reading order (star receipt, contributor count, map, notes, caption). The lead states the 180-million-line, 24-year origin; the plate states the community, so no duplicate scale stats repeat the lead. The land is a 100×40 equirectangular grain (structure ink, one dot per cell); each contributor the data can place is one accent dot. The grain and the dots share one SVG viewBox, so the map keeps its own scale at every width and fills its column without the factory 34rem cap. Hairline figure borders, one accent, no card chrome. The disclaimer composes `.disclaimer` with its `.eyebrow` label and muted text inline.
- Alignment: one left-anchored system after the hero. Section intros (eyebrow + `h2` + body), proof strips, quotes, and the footer's claims share the hero copy column's left edge — centered section headers are retired. Center only short, isolated accent bars (<=2 lines); never alternate alignment section-to-section.
- Alignment width: section content spans the container so it meets both page margins (no per-section measure caps); `text-wrap: balance` on headings, `pretty` on paragraphs.
- Shared section recipes: intros compose the `.intro` shell (eyebrow + `h2` + optional lead paragraph), labelled fine-print notices (legal or privacy) use `.disclaimer`, unlabelled caveat footnotes use `.boundary`, peer rows use `.card-grid` + `.card-tile`. A section that must carry several value pillars *and* an audience index draws them instead (`Factory.astro`): one band per pillar, the claim on the page's left axis and a static figure at the right edge, so the page repeats neither a tile grid nor an essay. The figure grammar lives in `styles/factory-figures.css` — hairline lanes and borders (never `background`, per the contrast contract), one mono label voice, cyan nodes with a knocked-out check as the only accent, and no numbers. Every figure is a `<figure>` with a visible `figcaption` plus an `.sr-only` text alternative that states the relationships; its drawing body is `aria-hidden`, so the picture never becomes the only copy. Figures cap at 34rem, which is also the wide-tier column measure, so a stacked tier does not stretch a diagram and a split band never widens one; the scale map is the sole exception, filling its right column in the asymmetric split. A component owns only its deviations — never re-declare header, footnote, or heading typography.
- Primary actions use the shared `.btn` recipe (global.css) — see Component Patterns → Buttons.
- Closing section: the last landing section sits on the brand surface (`--brand-surface`) — the page's dark bookend with the hero — and is the one section exempt from positional banding. It is the page's open-source close: exactly one `.btn--brand` action, the star link to the repository, which carries the GitHub mark and the shared live count inside the fill. The install command stays the quiet copy variant, and the setup guide is a muted text link — two tiers, never two actions. It carries the hound watermark (see Brand Identity). Its copy states the *act* (what happens next) and says plainly that the project is free and open source; the ownership claim stays in the footer sign-off so the close and the footer cannot duplicate each other.
- Closing row: a `--target-lg` quiet copy button + the `--target-xl` star CTA, `--space-4` apart; the size inset is deliberate — it renders a field, not a second action. The muted setup-guide link sits one step below the row (`--space-4`), at the copy tier.
- Closing brand ink: the section re-points `--link*` to the brand tones (muted resting/visited, surface-tone hover and focus), and the filled star CTA re-points them again to `--on-brand-cta` — the prose-link recipe matches every anchor, and a surface tone would be unreadable on the `--brand-cta` fill. Same reasoning as the hero's code-surface link family.

## Surface Hierarchy

Three tiers via luminance stepping (flat design, no shadows). Homepage sections additionally band with `--bg-band` (50% page + 50% surface) — a transitional tone for full-bleed section rhythm, never used for cards. The closing section opts out of the band: it sits on the brand surface.

| Surface | Light | Dark |
|---------|-------|------|
| Page | `#f4f4f4` | `#2b2b2b` |
| Raised (cards) | `#ffffff` | `#3c3c3c` |
| Muted | `#e8e8e8` | `#4f4f4f` |
| Code/hero (`--code-bg`) | `#2b2b2b` | `#212121` |
| Brand (`--brand-surface`) | `#21221e` | `#21221e` |

## Component Patterns

### Selected / Active States

```
Selected chips / active nav items:
  text:       --text-primary
  background: --primary-bg
  border / indicator: --primary (1px or accent weight)
  icon:       currentColor (inherits --text-primary)
```

Cyan (--primary) is a structural accent only — never a text color on interactive selected states.

Text links use dedicated `--link*` tokens. On `--primary-bg` or primary-tinted surfaces, use
`--link-on-primary-bg*` tokens rather than `--primary`. A permanently-dark surface
(`--code-bg`, `--brand-surface`) re-points the whole `--link*` family to its own highlight: on
`--code-bg` that is `--code-accent`, so the hero's primary CTA reads as the page's one action. The
prose-link recipe is element + pseudo (0,1,1), so it outranks a lone class (0,1,0) — the surface,
never the control, owns the palette. A secondary hero link (the star CTA) opts out of that family:
muted, with its own `:hover`/`:visited` restated; only the primary may carry the surface accent.

### Buttons

```
base:    radius:   --radius-full (pill) — declared once here, never per control
         font:     inherit, gap space-2, transition 0.2s
         focus:    outline border-w-emphasis solid --focus-ring, offset 3px
size:    .btn--xl  height --target-xl (56px), padding 0 space-8, weight 600 —
                   the page's ONE navigation action. The box IS --target-xl; the
                   line box centres inside it. Never derive the height from the
                   type because --lh-base grows at >=1600px. At <=360px the
                   inline padding drops to space-4 (`global.css`).
         .btn--lg  min-height --target-lg (48px), padding space-2 space-5 — the
                   command/copy field
variant: .btn--page   bg --primary, text --on-primary — the theme-adaptive action
                      on a page surface: dark teal/white in light, cyan/dark in
                      dark. hover → --bg-page; ring --link-focus
         .btn--brand  bg --brand-cta, text --on-brand-cta — the theme-invariant
                      action on the brand surface (closing CTA). hover →
                      --brand-surface; ring --on-brand-surface
         .btn--quiet  transparent, border --brand-border, text --on-brand-surface,
                      ring --on-brand-surface   (copy field beside an action)
```

`.btn` is the ONE control recipe: it declares the shape (pill radius, border, gap,
transition) and the focus state, and never colour. A component composes `.btn` +
one size + one variant keyed to the surface behind it, and declares neither shape
nor palette — so the command field and the closing CTA cannot drift on radius or
colour.

Buttons are pills (`--radius-full`); `--radius-control` is for the other controls
(inputs, selects, toggles, option rows). One primary button per section — a second
equal-weight action splits the decision, which is why a copy control beside the
CTA takes the quiet variant. The same rule governs a secondary link beside a
filled CTA: it is text at the CTA's size, muted rather than accent, and never a
second filled or pill control.

The variants own their palette, so a filled control cannot drift from the one
already shipping. Each filled variant must restate its foreground for `:hover`
and `:visited`: the prose-link recipe (`a`, `a:visited`, `a:hover` — element +
pseudo, 0,1,1) outranks a lone class (0,1,0), so a filled link that omits the
states silently takes `--link-hover` as its text colour and gains a hover
underline — an unreadable label on its own fill. The variant's own
`:hover`/`:visited` (class + pseudo, 0,2,0) outrank the prose-link recipe.

Each hover fill is derived with `color-mix()` toward the surface behind the
control and never a bare token: the contrast matrix treats every `var(--token)`
used as a `background` as a surface, and the control sits on one.

The focus ring is drawn **outside** the fill, so it must contrast the surface
**behind** the control. Each variant sets `--focus-ring` and the page fallback is
`--link-focus`, which is dark in light mode and would disappear on
`--brand-surface`; the recipe writes no geometry.

### Alerts

```
padding: space-3 space-4
font: text-sm, weight 500
layout: flex row, gap space-3, align center
status dot: space-2 circle
radius: error/warning -> radius-sm, success -> radius-lg
bg: semantic color at 12%/18% opacity
border: 1px semantic color at 20% opacity
```

### Cards

```
radius: radius-xl
padding: space-5
border: border-w-default solid --border-color (light) or --border-subtle (dark)
background: --bg-surface
```

### Code Blocks

```
font: JetBrains Mono 400, 14px, line-height 1.4
bg: --code-bg
padding: space-5
radius: radius-md
overflow-x: auto
```

### Search Input

```
height: target-md (40px)
padding: space-2 space-4
radius: --radius-control
bg: neutral-800 (dark) / neutral-100 (light)
font: text-sm
icon color: --primary
```

### Inline Code

```
bg: --primary-bg
color: --on-primary-bg
padding: 1px 4px
radius: radius-sm
font: JetBrains Mono, 0.8em relative to parent
```

### Proof Strip

One horizontal story in three stations, joined by a hairline rail. Use it for
origin → outcome → present. Do not box the stations, and do not make them equal
cards: the result station is wider because it carries the bars.

```
layout:   three columns 0.9fr / 1.4fr / 0.9fr, one field height
label:    --text-xs, JetBrains Mono 600, .12em, --text-tertiary
value:    --text-2xl / --lh-2xl, JetBrains Mono 600, tabular-nums, --text-primary
note:     --text-sm / --lh-sm, --text-secondary
bars:     two thick rules on one left axis; before --border-color, after
          --primary (width = the real ratio, with a visible minimum); the
          labels carry the exact ranges
source:   --text-sm / --lh-sm, --text-secondary, margin-top space-5
caption:  --text-base / --lh-base, --text-secondary; the one link
draw:     hairline strokes or SVG only; drawing bodies aria-hidden
stack:    one column below 1000; hide the rail, keep a hairline separator
```

### Quote / Testimonial

One voice, distinct from the docs **admonition** (`.docs-content blockquote`
renders `> **Note:**` callouts — notes, not quotations).

```
text:   --text-xl / --lh-xl (one rung above the lead tier), weight 400, roman, --text-primary
marks:  an accent glyph pair --text-2xl, --primary, weight 700, line-height 1,
        inline; ::before opens and ::after closes the prose
cite:   --text-sm, name 600 + role 400, --text-tertiary, letter-spacing 0.04em,
        em-dash lead, margin-top space-3
width:  container measure (no per-section cap), left-anchored
```

The quote stands one rung above the lead tier (`--text-xl`, never lower) so it
outranks the prose beside it, while the marks stay subordinate — at or below
~1.25x the copy. A mark near 2x the copy reads as decoration, not punctuation;
a lone opening glyph reads as an artifact, so ship the pair. Never italic.

### Disclaimer / Labelled Note

A **labelled** fine-print notice for legal disclosures and privacy/trust
boundaries: the label reuses the eyebrow pattern (the page's one label voice),
so the notice is unmistakable at a glance. Separate it from the prose above with
**spacing, not a rule** — see Border Weight: prefer spacing and surface tone
over borders. Distinct from a plain caveat footnote (`.boundary`).

```
label: <p class="eyebrow">Disclaimer</p>  (uppercase, --text-xs, 600, .12em, --text-tertiary)
text:  --text-sm / --lh-sm, --text-tertiary, margin-top space-2
block: margin-top space-6, left-anchored
```

Never shrink legal text below `--text-sm`: fine print still has to stay readable
and pass contrast. A labelled note is not a bare caption and never a standalone
horizontal rule.

**Rails.** Consecutive labelled notes form one rail, separated by spacing alone
(`--space-5` between items) — never boxes, borders, or surface fills, so a
section's real cards keep the only borders in view. Reuse one label per concept
across a page (the VoyageAI data-flow note and the web-research note are both
`Privacy`). A named disclosure takes the eyebrow label; an unnamed caveat stays a
`.boundary` footnote.

## Competitive Positioning

ChunkHound occupies a cyan/teal position: technical, fast, and readable across dark code surfaces. Preserve contrast over hue purity; use `--code-accent` for dark panels and `--primary` for normal page surfaces.

## Transitions

All theme-switching elements: `transition: background 0.3s, color 0.3s, border-color 0.3s`. Interactive hover states: `0.2s`.
