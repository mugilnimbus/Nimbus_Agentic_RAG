# ADR 0007: The owner's flat design system on the UI kit components, with theme and palette in Settings

| Field | Value |
|---|---|
| Status | Superseded by ADR 0008 |
| Version | v0.1.0 |
| Requirements | US-019, NFR-035, NFR-041, NFR-042 |

## Context

| Force | Detail |
|---|---|
| Problem | Both web apps had their own dashboard style. The global UI rule says to use the UI kit. |
| Problem | The kit's default look (violet palette, glows, tints, gradients) is not the owner's design system. |
| Constraint | The pages must work offline and make no outside request. |
| Constraint | The owner needs desktop layouts. A phone layout is Won't (US-031). |

## Decision

Use the UI kit components with the owner's flat design system: no glows, tints, or gradients, and exact colors. Generate `src/api/static/theme.css` from `preferences/design-system/tokens.css`. In Settings → Appearance of each web app, choose the theme (black by default, white, or system) and one of six palettes (violet, graphite, slate, stone, amber, lime). Each web app keeps its own choice in the browser.

## Alternatives

| Option | Rejected because |
|---|---|
| The earlier own dashboard style | The global UI rule says to use the UI kit. Both web apps moved to the kit. |
| The kit's default look (violet palette with glows, tints, and gradients) | It is not the owner's flat design system. The owner's tokens replaced it. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | Both web apps share one look, in 3 themes and 6 palettes. |
| ✅ Benefit | The choice is per browser, so no server setting or database change is needed. |
| ⚠️ Cost | The test bench web app still uses its own dashboard layout with the kit tokens. The kit's topbar, rail, and drawer frame are not used. |
| ⚠️ Cost | The pipeline diagram takes its colors when it draws, so it redraws in a new theme only when opened again. |
| ⚠️ Cost | `theme.css` is generated. A change to the design tokens needs a new generated file. |
| ⚠️ Cost | The owner has not yet reviewed the UI kit look. |

## Evidence

| Source | Result |
|---|---|
| Build | Both web apps moved to the UI kit with light and dark themes. Checked in headless Brave at desktop width in both themes, with no console error. |
| Build | The owner's flat design system, and the theme and palette in Settings. |
| Browser check | In headless Brave, all 12 theme and palette combinations apply the exact colors and survive a reload. Docker Desktop was stopped, so the pages were checked without live data. |
| Screenshots | `docs/images/screenshot-chat.png` (dark) and `docs/images/screenshot-test-bench.png` (light), with synthetic data. |
