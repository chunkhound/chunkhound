/** Shared timing constants for the workflow demo's terminal run.
 * Single source of truth: typing pace and the follow threshold live here so the
 * session, viewport and typing modules cannot drift apart. */

/** Every typed character is paced by this multiplier, so the whole demo can be
 * retimed in one place. */
export const SPEED = 3.375;

/** Per-character stream rate (ms) — also the `charDelay` option default. */
export const CHAR_DELAY = 9.6 * SPEED;

/** Pause between sending the prompt and the first step (ms). */
export const SEND_PAUSE = 120 * SPEED;

/** The braille cadence every terminal agent cycles while a step runs. A frozen
 * `⠋` reads as a stray dot; cycling the frames is what makes the row read as a
 * live indicator instead of a static glyph. */
export const SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/** Frame duration (ms) for the working spinner. Deliberately NOT scaled by
 * SPEED: spinner cadence is a UX constant — it must feel live whatever the
 * demo pacing is. */
export const SPINNER_TICK = 135;

/** Slack (px) for the "am I at the tail?" test. A finger-flick rarely lands
 * exactly at the bottom, so the chat-standard 10px threshold is too tight on
 * touch; 24px still registers a deliberate scroll-back as "off the tail". */
export const FOLLOW_THRESHOLD = 24;

export function defaultSleep(ms: number): Promise<void> {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
}
