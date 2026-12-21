/** The landing's product record: what the product is, where it runs, how you
 * reach it, and what that protects and saves. Rendered as one icon-led facts
 * cloud in the ProvenAtScale section (no chip chrome, always lit).
 *
 * Order is narrative, not categorical: license -> deployment -> interfaces ->
 * outcomes. Ids mark the condition facts; the interfaces omit them.
 * Index custody alone is promised here; the docs FAQ states the separate
 * provider and web boundary.
 */

export interface Term {
    icon: string;
    label: string;
    /** Stable markup id, rendered as `data-promise`. Interfaces omit it. */
    id?: string;
}

export const FACTS: readonly Term[] = [
    { id: "free-open", icon: "ph-lock-open", label: "Free & open" },
    { id: "local-first", icon: "ph-laptop", label: "Local-first" },
    { icon: "ph-terminal-window", label: "CLI" },
    { icon: "ph-plugs-connected", label: "MCP" },
    { id: "privacy", icon: "ph-shield-check", label: "Your index stays private" },
    { id: "cost-control", icon: "ph-currency-circle-dollar", label: "Control your costs" },
];
