import { detectReducedMotion, onReducedMotionChange } from "./reduced-motion";
import {
    CHAR_DELAY,
    FOLLOW_THRESHOLD,
    SEND_PAUSE,
    defaultSleep,
} from "./terminal-timing";

/**
 * Mutable run state for one terminal card. Owns the elements, the resolved
 * timing options, and the per-run follow flags. The docs workflow demo is the
 * only consumer; small methods compose.
 */

export interface TerminalOptions {
    charDelay?: number;
    sendPause?: number;
    /** Test hook: force the prefers-reduced-motion path regardless of media query. */
    reducedMotion?: boolean;
    sleep?: (ms: number) => Promise<void>;
}

export interface TerminalElements {
    terminal: HTMLElement;
    scrollViewport: HTMLElement;
    input: HTMLElement;
    inputLine: HTMLElement | null;
    card: HTMLElement;
    doc: Document;
}

export class TerminalSession {
    readonly terminal: HTMLElement;
    readonly scrollViewport: HTMLElement;
    readonly input: HTMLElement;
    readonly inputLine: HTMLElement | null;
    readonly card: HTMLElement;
    readonly doc: Document;
    charDelay!: number;
    sendPause!: number;
    readonly sleep: (ms: number) => Promise<void>;
    forcedReduced!: boolean | undefined;
    reducedMotion!: boolean;
    following = true;
    isVisible = false;
    stopRequested = false;
    settledHeightLockPending = false;
    /** True once destroy() ran; teardown guards read this. */
    destroyed = false;
    private cleanups: Array<() => void> = [];

    constructor(elements: TerminalElements, options: TerminalOptions = {}) {
        this.terminal = elements.terminal;
        this.scrollViewport = elements.scrollViewport;
        this.input = elements.input;
        this.inputLine = elements.inputLine;
        this.card = elements.card;
        this.doc = elements.doc;
        this.sleep = options.sleep ?? defaultSleep;
        this.resolveOptions(options);
    }

    /** Resolve timing + motion options. Split from the constructor so neither
     * unit grows past the composition limit. */
    private resolveOptions(options: TerminalOptions): void {
        this.charDelay = options.charDelay ?? CHAR_DELAY;
        this.sendPause = options.sendPause ?? SEND_PAUSE;
        // Test hook: when reducedMotion is forced, the media query is ignored.
        this.forcedReduced = options.reducedMotion;
        this.reducedMotion = this.forcedReduced ?? detectReducedMotion();
    }

    /** Register a disposer that destroy() runs. A registration after destroy
     * disposes at once, so late wiring cannot leak onto detached DOM. */
    onCleanup(dispose: () => void): void {
        if (this.destroyed) {
            dispose();
            return;
        }
        this.cleanups.push(dispose);
    }

    /** Bind one listener and own its removal, so destroy() detaches every
     * terminal listener even after the card left the document. */
    listen(target: EventTarget, type: string, handler: EventListener): void {
        target.addEventListener(type, handler);
        this.onCleanup(() => target.removeEventListener(type, handler));
    }

    /** Tear down every registered wiring exactly once. A frame owner calls this
     * before removing the frame; pagehide/pageshow must NOT call it, because
     * bfcache restore re-wires this same session. */
    destroy(): void {
        if (this.destroyed) {
            return;
        }
        // Stop the run machine before disposal: an in-flight sleep resumes after
        // its listeners are gone, so the render guards must see a dead session.
        this.destroyed = true;
        this.stopRequested = true;
        this.isVisible = false;
        const pending = this.cleanups;
        this.cleanups = [];
        for (const dispose of pending) {
            dispose();
        }
    }

    /** Live media-query tracking. Skipped when the test hook forces the path. */
    trackReducedMotion(onChange?: (reduced: boolean) => void): void {
        if (this.forcedReduced !== undefined) {
            return;
        }
        this.onCleanup(onReducedMotionChange((reduced) => {
            this.reducedMotion = reduced;
            onChange?.(reduced);
        }));
    }

    /** The scroll range the transcript has in the viewport by LAYOUT, not by the
     * live scroll runtime. The push transform briefly inflates
     * `scrollViewport.scrollHeight` by the push offset, so anchoring on the
     * viewport would scroll the view by that same offset and cancel the glide.
     * The transcript's own `scrollHeight` is transform-free, so it is the single
     * source of truth for "is anything hidden above, and how far is the tail". */
    layoutScrollSpan(): number {
        return Math.max(0, this.terminal.scrollHeight - this.scrollViewport.clientHeight);
    }

    /** True while the scrollback tail is in view. A finger-flick rarely lands
     * exactly at the bottom, so FOLLOW_THRESHOLD leaves slack before a reader
     * counts as having scrolled back. */
    atTail(): boolean {
        return this.scrollViewport.scrollTop >= this.layoutScrollSpan() - FOLLOW_THRESHOLD;
    }

    /** Mirror scrollability onto the card; CSS shows the history fade only when
     * rows really are hidden above. Guarded so a per-character call never churns
     * the attribute. */
    syncScrollable(): void {
        const scrollable = String(this.layoutScrollSpan() > 0);
        if (this.card.dataset.scrollable !== scrollable) {
            this.card.dataset.scrollable = scrollable;
        }
    }

    /** Mirror follow state onto the card; CSS owns the jump affordance. */
    syncFollow(): void {
        const value = String(this.following);
        if (this.card.dataset.following !== value) {
            this.card.dataset.following = value;
        }
        this.syncScrollable();
    }

    setFollowing(next: boolean): void {
        if (next === this.following) {
            return;
        }
        this.following = next;
        this.syncFollow();
    }

    /** Bottom-anchored follow: newest lines land by the fixed input and older
     * lines leave through the top. A reader who has scrolled back owns the
     * viewport — appends grow beneath it instead of yanking them to the tail. */
    followTail(): void {
        if (this.following) {
            this.scrollViewport.scrollTop = this.layoutScrollSpan();
        }
        this.syncScrollable();
    }

    /** Clear the composer and reset its horizontal scroll to the start. */
    clearInput(): void {
        this.input.textContent = "";
        if (this.inputLine) {
            this.inputLine.scrollLeft = 0;
        }
    }

    /** Keep the composer caret in view: the single-line prompt field scrolls
     * right as it types instead of wrapping, like a real harness composer. */
    pinInputCaret(): void {
        if (this.inputLine) {
            this.inputLine.scrollLeft = this.inputLine.scrollWidth;
        }
    }

    shouldAnimate(): boolean {
        return !this.doc.hidden && this.isVisible;
    }
}

/** Element lookup + guard for one terminal instance. Returns null when the
 * hero markup is absent (non-hero pages), so the caller simply does nothing. */
export function createSession(
    doc: Document,
    options: TerminalOptions = {},
    root: ParentNode = doc,
): TerminalSession | null {
    const container = root.querySelector<HTMLElement>(".terminal-lines");
    const viewport = root.querySelector<HTMLElement>(".terminal-viewport");
    const inputText = root.querySelector<HTMLElement>(".input-text");
    if (!container || !viewport || !inputText) {
        return null;
    }
    // Re-capture as non-null consts so the session holds narrowed HTMLElement
    // refs (the guard above only narrows at this scope).
    const terminal = container;
    const scrollViewport = viewport;
    const input = inputText;
    // The single-line field that scrolls right as the prompt types.
    const inputLine = inputText.parentElement;
    const card = container.closest<HTMLElement>(".terminal-card") || container;
    return new TerminalSession(
        { terminal, scrollViewport, input, inputLine, card, doc },
        options,
    );
}
