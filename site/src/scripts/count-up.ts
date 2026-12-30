import { detectReducedMotion, onReducedMotionChange } from "./reduced-motion";

/**
 * Shared count-up primitive for marketing stats.
 * Progressive enhancement: server-rendered HTML already carries the final
 * values, so without JS (or with reduced motion) the numbers stay intact.
 * The count plays once per element: the first intersection settles the value
 * and stops observing it, so scrolling back never replays it.
 */

const COUNT_DURATION_MS = 1400;
// Counters are short blocks: mostly visible once their top enters.
const THRESHOLD = 0.4;

interface CountConfig {
    target: number;
    decimals: number;
    suffix: string;
    /** Original server-rendered text — the count must end exactly here. */
    finalText: string;
    /** Optional compact display for values that render as 1.5K, not 1500. */
    format?: (value: number) => string;
}

/** Base.astro fetches the live star count, then announces it here. */
const STAR_COUNT_EVENT = "chunkhound:star-count";

interface StarCountDetail {
    count: number;
    text: string;
    format?: (value: number) => string;
}

function easeOutCubic(progress: number): number {
    return 1 - Math.pow(1 - progress, 3);
}

function parseCountConfig(el: HTMLElement): CountConfig | null {
    const raw = el.dataset.countTo ?? "";
    const target = Number(raw);
    if (raw === "" || !Number.isFinite(target)) {
        return null;
    }
    const decimals = raw.includes(".") ? (raw.split(".")[1]?.length ?? 0) : 0;
    return {
        target,
        decimals,
        suffix: el.dataset.suffix ?? "",
        finalText: el.textContent ?? "",
    };
}

function runCountUp(
    el: HTMLElement,
    config: CountConfig,
    running: Map<HTMLElement, number>,
): void {
    const previous = running.get(el);
    if (previous !== undefined) {
        cancelAnimationFrame(previous);
    }
    const start = performance.now();
    const step = (now: number): void => {
        const progress = Math.min((now - start) / COUNT_DURATION_MS, 1);
        if (progress < 1) {
            const value = config.target * easeOutCubic(progress);
            el.textContent = config.format
                ? config.format(value)
                : value.toFixed(config.decimals) + config.suffix;
            running.set(el, requestAnimationFrame(step));
            return;
        }
        el.textContent = config.finalText;
        running.delete(el);
    };
    running.set(el, requestAnimationFrame(step));
}

/** Reduced motion: every counter settles to its server-rendered final state
    (running counts cancelled). Idempotent. Marks counters done so a later
    flip back to animated never re-animates a value the user already sees. */
function settleAll(
    configs: Map<HTMLElement, CountConfig>,
    running: Map<HTMLElement, number>,
    revealed: Set<HTMLElement>,
): void {
    for (const [el, config] of configs) {
        const handle = running.get(el);
        if (handle !== undefined) {
            cancelAnimationFrame(handle);
            running.delete(el);
        }
        el.textContent = config.finalText;
        revealed.add(el);
    }
}

// Many sections import this module; a second init would attach duplicate
// observers. First init wins, and only once there is something to observe.
let started = false;

export function initCountUp(root: ParentNode = document): void {
    if (started) {
        return;
    }
    if (typeof window === "undefined" || typeof IntersectionObserver === "undefined") {
        return;
    }
    const counters = Array.from(root.querySelectorAll<HTMLElement>("[data-count-to]"));
    if (counters.length === 0) {
        return;
    }
    started = true;
    // Capture final texts once at init: a reduced-motion settle restores
    // them, so a count cancelled mid-flight can never poison the final value.
    const configs = new Map<HTMLElement, CountConfig>();
    counters.forEach((el) => {
        const config = parseCountConfig(el);
        if (config) {
            configs.set(el, config);
        }
    });
    const running = new Map<HTMLElement, number>();

    // One-shot entrance: the first intersection settles the number and stops
    // observing it, so re-scrolling never replays the count.
    const revealed = new Set<HTMLElement>();
    const onEntries = (
        entries: IntersectionObserverEntry[],
        observer: IntersectionObserver,
    ): void => {
        for (const entry of entries) {
            const el = entry.target as HTMLElement;
            if (!entry.isIntersecting || revealed.has(el)) {
                continue;
            }
            revealed.add(el);
            const config = configs.get(el);
            if (config) {
                runCountUp(el, config, running);
            }
            observer.unobserve(el);
        }
    };

    // Created lazily: a reduced-motion visitor must not allocate an observer.
    let observer: IntersectionObserver | undefined;
    const startObservation = (): void => {
        observer ??= new IntersectionObserver(onEntries, { threshold: THRESHOLD });
        for (const el of counters) {
            observer.observe(el);
        }
    };

    // Star counts arrive after the async fetch, so they cannot be captured at
    // init. Announcements register the marked stat against the same reveal
    // contract: one animation, on first visibility, exact final text.
    window.addEventListener(STAR_COUNT_EVENT, (event) => {
        const detail = (event as CustomEvent<StarCountDetail>).detail;
        if (!detail || !Number.isFinite(detail.count)) {
            return;
        }
        for (const el of root.querySelectorAll<HTMLElement>(
            "[data-star-count][data-star-animate]",
        )) {
            if (configs.has(el)) {
                continue;
            }
            configs.set(el, {
                target: detail.count,
                decimals: 0,
                suffix: "",
                finalText: detail.text,
                format: detail.format,
            });
            if (detectReducedMotion()) {
                el.textContent = detail.text;
                revealed.add(el);
                continue;
            }
            startObservation();
            observer?.observe(el);
        }
    });

    // Reduced init: content is already server-rendered final — stay dormant
    // until the preference flips back to animated.
    onReducedMotionChange((reduced) => {
        if (reduced) settleAll(configs, running, revealed);
        else startObservation();
    });
    if (detectReducedMotion()) {
        return;
    }
    startObservation();
}

if (typeof document !== "undefined") {
    initCountUp();
}
