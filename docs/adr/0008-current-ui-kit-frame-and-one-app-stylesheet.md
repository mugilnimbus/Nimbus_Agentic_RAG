# ADR 0008: The current UI kit frame and one app stylesheet in both web apps

| Field | Value |
|---|---|
| Status | Accepted. Supersedes ADR 0007. |
| Version | v0.1.0 |
| Requirements | US-019, NFR-035, NFR-041, NFR-042 |

## Context

| Force | Detail |
|---|---|
| Problem | Text was 8 to 11 px in places, and a long session list pushed the chat area below the window. |
| Problem | Three stylesheets (`theme.css`, `styles.css`, kit) fought over the same classes. |
| Problem | The test bench did not use the kit frame (ADR 0007, Consequences). |
| Standard | The owner's UI standard: the most needed information at a glance, details in a drawer on click, guidance on hover. |
| Constraint | The pages make no outside request except the web fonts. |

## Decision

| Part | Decision |
|---|---|
| Kit files | `tokens.css`, `kit.css`, and `kit.js` are unchanged copies of the current UI kit. |
| Project styles | One file, `src/api/static/app.css`, with kit tokens only. No hex colours, no text under 12 px. The test bench serves it as a shared file. |
| Fonts | Inter for text, set in `app.css` over the kit token. JetBrains Mono for numbers, tags, and code, as in the kit. |
| Frame | Chat, Dashboard, and Test bench use the kit frame: topbar with status chips, rail, section list, main pane, and phone pane tabs. |
| Details | Details open in the kit drawer. Destructive actions ask in the kit confirm dialog. |
| Shared code | `shared.js` holds the screen states (error with Retry, empty, skeleton), the drawer and confirm helpers, and the services check. |
| Appearance | Settings → Appearance uses the kit theme and palette selects. The theme follows the system by default. Seven palettes. Each web app keeps its own choice in the browser. |

## Alternatives

| Option | Rejected because |
|---|---|
| Keep `theme.css` generated from the design tokens (ADR 0007) | The kit tokens carry the same palettes. A generated file adds a build step and a second source of colour. |
| Keep `styles.css` for the old views | Its classes overrode the kit and hid the kit's toasts. |
| Black theme by default | The owner's standard follows the system theme unless the person chooses one. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | One look and one frame in both web apps. |
| ✅ Benefit | A kit update is a file copy; project styles stay in one small file. |
| ⚠️ Cost | Phone width works and is checked at 420 px, but it stays a Won't requirement (US-031): no phone-specific feature is built. |

## Evidence

| Source | Result |
|---|---|
| `scripts/check.py` | Passes. |
| `scripts/check_accessibility.py` | 0 WCAG 2.1 AA findings on 4 pages, light and dark themes. |
| Write actions through the UI | Chat, upload, delete, prompts, settings, recipes, connections, datasets, an experiment, adoption, and the three resets. |
| Headless Brave screenshots | Every view at 1366 and 420 px wide, light and dark, with one open drawer per view: no overlap, no horizontal scroll, no console error. |
