"use client";

import React, { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import {
  AnimatePresence,
  animate,
  motion,
  useMotionValue,
  useReducedMotion,
  useSpring,
  useTransform,
} from "motion/react";
import type { LucideIcon } from "lucide-react";
import { LiquidGlassLens } from "@/components/ui/liquid-glass";

export type CorbelTheme = "light" | "dark";
export type CorbelPalette = "mono" | "pastel" | "ocean" | "sage";

export const EXPO: readonly [number, number, number, number] = [0.22, 1, 0.36, 1];
export const IN_OUT: readonly [number, number, number, number] = [0.45, 0, 0.2, 1];
export const BACK: readonly [number, number, number, number] = [0.34, 1.4, 0.64, 1];

export const PALETTE_SWATCHES: ReadonlyArray<{
  id: CorbelPalette;
  label: string;
  desc: string;
  colors: readonly [string, string, string, string];
}> = [
  {
    id: "mono",
    label: "Mono",
    desc: "Restrained zinc & ink editorial surfaces",
    colors: ["#141923", "#475569", "#94a3b8", "#e2e8f0"],
  },
  {
    id: "pastel",
    label: "Pastel",
    desc: "Soft sky, mint, lemon & coral Corbel tiles",
    colors: ["#7dd3fc", "#6ee7b7", "#fde68a", "#fca5a5"],
  },
  {
    id: "ocean",
    label: "Ocean",
    desc: "Cool cerulean & crisp cyan depths",
    colors: ["#0ea5e9", "#2563eb", "#06b6d4", "#7dd3fc"],
  },
  {
    id: "sage",
    label: "Sage",
    desc: "Balanced emerald & botanical mineral tones",
    colors: ["#10b981", "#059669", "#84cc16", "#a7f3d0"],
  },
];

/** Trigger circular View Transition theme wipe expanding from click coordinates. */
export function wipeTheme(
  event: React.MouseEvent<HTMLElement> | null,
  applyNext: () => void,
): void {
  const doc = document as Document & {
    startViewTransition?: (cb: () => void) => { ready: Promise<void> };
  };
  const reduced =
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (!doc.startViewTransition || reduced) {
    applyNext();
    return;
  }

  const x = event ? event.clientX : window.innerWidth / 2;
  const y = event ? event.clientY : window.innerHeight / 2;
  const endRadius = Math.hypot(
    Math.max(x, window.innerWidth - x),
    Math.max(y, window.innerHeight - y),
  );

  const transition = doc.startViewTransition(applyNext);
  void transition.ready.then(() => {
    document.documentElement.animate(
      {
        clipPath: [
          `circle(0px at ${x}px ${y}px)`,
          `circle(${endRadius}px at ${x}px ${y}px)`,
        ],
      },
      {
        duration: 460,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
        pseudoElement: "::view-transition-new(root)",
      },
    );
  });
}

/** Smooth animated numeric counter powered by Motion. */
export function Count({
  value,
  decimals = 0,
  prefix = "",
  suffix = "",
  duration = 0.65,
}: {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  duration?: number;
}) {
  const mv = useMotionValue(value);
  const [display, setDisplay] = useState(() => value.toFixed(decimals));

  useEffect(() => {
    const controls = animate(mv, value, {
      duration,
      ease: EXPO,
      onUpdate: (latest) => {
        setDisplay(latest.toFixed(decimals));
      },
    });
    return () => controls.stop();
  }, [value, decimals, duration, mv]);

  return (
    <span className="tabular-nums">
      {prefix}
      {display}
      {suffix}
    </span>
  );
}

/** Masked word-by-word headline reveal. */
export function RiseTitle({
  text,
  className = "",
}: {
  text: string;
  className?: string;
}) {
  const words = text.split(" ");
  return (
    <span className={className} style={{ display: "inline-flex", flexWrap: "wrap", gap: "0.28em" }}>
      {words.map((word, idx) => (
        <span key={`${word}-${idx}`} style={{ overflow: "hidden", display: "inline-block" }}>
          <motion.span
            initial={{ y: "100%", opacity: 0 }}
            animate={{ y: "0%", opacity: 1 }}
            transition={{ duration: 0.42, delay: idx * 0.035, ease: EXPO }}
            style={{ display: "inline-block" }}
          >
            {word}
          </motion.span>
        </span>
      ))}
    </span>
  );
}

/** Staggered entrance container for cards and tiles (CSS-driven so tilt & tap transforms compose cleanly). */
export function Land({
  children,
  index = 0,
  className = "",
}: {
  children: React.ReactNode;
  index?: number;
  className?: string;
}) {
  const delayMs = Math.min(index * 45, 250);
  return (
    <div
      className={`cb-land ${className}`.trim()}
      style={{ animationDelay: `${delayMs}ms` }}
    >
      {children}
    </div>
  );
}

/** Sliding spring segmented pill switcher with keyboard arrow support. */
export function Segmented<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: ReadonlyArray<{ id: T; label: string; count?: string | number }>;
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
}) {
  const uid = useId();
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap items-center gap-0.5 rounded-full p-1"
      style={{ background: "var(--inset)", border: "1px solid var(--hairline)" }}
    >
      {options.map((opt, idx) => {
        const active = opt.id === value;
        return (
          <button
            key={opt.id}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(opt.id)}
            onKeyDown={(e) => {
              if (e.key === "ArrowRight") {
                e.preventDefault();
                onChange(options[(idx + 1) % options.length].id);
              } else if (e.key === "ArrowLeft") {
                e.preventDefault();
                onChange(options[(idx - 1 + options.length) % options.length].id);
              }
            }}
            className="relative rounded-full px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
            style={{ color: active ? "var(--pill-fg)" : "var(--ink-2)" }}
          >
            {active && (
              <motion.span
                layoutId={`seg-pill-${uid}`}
                transition={{ type: "spring", stiffness: 460, damping: 36 }}
                className="absolute inset-0 rounded-full"
                style={{ background: "var(--pill-bg)", zIndex: 0 }}
              />
            )}
            <span className="relative z-10 inline-flex items-center gap-1.5">
              <span>{opt.label}</span>
              {opt.count !== undefined && (
                <span className="opacity-70 font-mono text-[11px]">{opt.count}</span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export interface PillItem<T extends string> {
  id: T;
  label: string;
  badge?: number;
  icon?: LucideIcon;
}

/**
 * Draggable Liquid Glass PillTabs with Snell's-law squircle-dome refraction,
 * subtle vertical water-droplet bulge during glide/drag, and pointer-capture scrubbing.
 */
export function PillTabs<T extends string>({
  tabs,
  value,
  onChange,
  theme = "dark",
}: {
  tabs: ReadonlyArray<PillItem<T>>;
  value: T;
  onChange: (next: T) => void;
  theme?: CorbelTheme;
}) {
  const isDark = theme === "dark";

  const navRef = useRef<HTMLDivElement>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const rectsRef = useRef<
    Record<string, { left: number; top: number; width: number; height: number }>
  >({});
  const hasInitRef = useRef(false);
  const settleTimerRef = useRef<number | null>(null);
  const suppressClickRef = useRef(false);

  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    dragging: boolean;
    grabOffset: number;
    width: number;
    minLeft: number;
    maxLeft: number;
    previewTab: T;
  } | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [isSettling, setIsSettling] = useState(false);
  const [dragPreviewTab, setDragPreviewTab] = useState<T | null>(null);

  const reducedMotion = useReducedMotion();
  const springCfg = reducedMotion
    ? { stiffness: 2000, damping: 140, mass: 0.3 }
    : { stiffness: 380, damping: 28, mass: 0.75 };

  const xMv = useMotionValue(0);
  const wMv = useMotionValue(96);
  const topMv = useMotionValue(4);
  const hMv = useMotionValue(32);
  const opacityMv = useMotionValue(0);
  const trackWMv = useMotionValue(0);
  const trackHMv = useMotionValue(40);

  const xSpring = useSpring(xMv, springCfg);
  const wSpring = useSpring(wMv, springCfg);
  const mirrorX = useTransform(xSpring, (v) => -v);
  const mirrorY = useTransform(topMv, (v) => -v);

  const triggerSettle = useCallback(() => {
    if (reducedMotion) return;
    if (settleTimerRef.current !== null) {
      window.clearTimeout(settleTimerRef.current);
    }
    setIsSettling(true);
    settleTimerRef.current = window.setTimeout(() => {
      setIsSettling(false);
      settleTimerRef.current = null;
    }, 360);
  }, [reducedMotion]);

  const selectTab = useCallback(
    (nextTab: T) => {
      if (nextTab !== value) {
        triggerSettle();
        onChange(nextTab);
      }
    },
    [onChange, triggerSettle, value],
  );

  useEffect(() => {
    return () => {
      if (settleTimerRef.current !== null) {
        window.clearTimeout(settleTimerRef.current);
      }
    };
  }, []);

  const measureAll = useCallback(() => {
    const next: Record<
      string,
      { left: number; top: number; width: number; height: number }
    > = {};
    for (const tab of tabs) {
      const btn = btnRefs.current[tab.id];
      if (!btn) continue;
      next[tab.id] = {
        left: btn.offsetLeft,
        top: btn.offsetTop,
        width: btn.offsetWidth,
        height: btn.offsetHeight,
      };
    }
    rectsRef.current = next;
    return next;
  }, [tabs]);

  useLayoutEffect(() => {
    const rects = measureAll();
    const activeRect = rects[value];
    if (!activeRect) return;

    const nav = navRef.current;
    if (nav) {
      trackWMv.jump(nav.clientWidth);
      trackHMv.jump(nav.clientHeight);
    }

    topMv.jump(activeRect.top);
    hMv.jump(activeRect.height);
    opacityMv.jump(1);

    if (!hasInitRef.current) {
      xMv.jump(activeRect.left);
      wMv.jump(activeRect.width);
      xSpring.jump(activeRect.left);
      wSpring.jump(activeRect.width);
      hasInitRef.current = true;
    } else if (!isDragging) {
      xMv.set(activeRect.left);
      wMv.set(activeRect.width);
    }

    const syncGeometry = () => {
      const updated = measureAll();
      const curr = updated[value];
      if (!curr) return;
      if (navRef.current) {
        trackWMv.jump(navRef.current.clientWidth);
        trackHMv.jump(navRef.current.clientHeight);
      }
      topMv.jump(curr.top);
      hMv.jump(curr.height);
      xMv.jump(curr.left);
      wMv.jump(curr.width);
    };

    let ro: ResizeObserver | null = null;
    if (nav && typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(syncGeometry);
      ro.observe(nav);
    }
    window.addEventListener("resize", syncGeometry);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", syncGeometry);
    };
  }, [value, isDragging, measureAll, xMv, wMv, topMv, hMv, opacityMv, trackWMv, trackHMv, xSpring, wSpring]);

  const findNearestTab = useCallback(
    (centerX: number): T => {
      const rects = rectsRef.current;
      let bestId = tabs[0].id;
      let bestDist = Number.POSITIVE_INFINITY;
      for (const tab of tabs) {
        const r = rects[tab.id];
        if (!r) continue;
        const dist = Math.abs(r.left + r.width / 2 - centerX);
        if (dist < bestDist) {
          bestDist = dist;
          bestId = tab.id;
        }
      }
      return bestId;
    },
    [tabs],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const nav = navRef.current;
    if (!nav) return;

    const rects = measureAll();
    const firstRect = rects[tabs[0].id];
    const lastRect = rects[tabs[tabs.length - 1].id];
    if (!firstRect || !lastRect) return;

    const navRect = nav.getBoundingClientRect();
    const originLeft = xSpring.get();
    const width = wSpring.get();
    const localX = e.clientX - navRect.left;
    const insideDroplet = localX >= originLeft && localX <= originLeft + width;
    const grabOffset = insideDroplet ? localX - originLeft : width / 2;

    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      dragging: false,
      grabOffset,
      width,
      minLeft: firstRect.left,
      maxLeft: Math.max(firstRect.left, lastRect.left + lastRect.width - width),
      previewTab: value,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    const nav = navRef.current;
    if (!drag || !nav) return;

    if (!drag.dragging) {
      if (Math.abs(e.clientX - drag.startX) <= 8) return;
      drag.dragging = true;
      setIsDragging(true);
      try {
        nav.setPointerCapture(drag.pointerId);
      } catch {
        // Ignore capture failure on synthetic pointers
      }
    }

    const navRect = nav.getBoundingClientRect();
    const localX = e.clientX - navRect.left;
    const rawLeft = localX - drag.grabOffset;
    const clampedLeft = Math.max(drag.minLeft, Math.min(drag.maxLeft, rawLeft));
    const dropletCenter = clampedLeft + drag.width / 2;
    const nearest = findNearestTab(dropletCenter);
    const nearestRect = rectsRef.current[nearest];

    drag.previewTab = nearest;
    setDragPreviewTab(nearest);
    xMv.set(clampedLeft);
    if (nearestRect) {
      wMv.set(nearestRect.width);
      drag.width = nearestRect.width;
      const lastRect = rectsRef.current[tabs[tabs.length - 1].id];
      if (lastRect) {
        drag.maxLeft = Math.max(
          drag.minLeft,
          lastRect.left + lastRect.width - nearestRect.width,
        );
      }
    }
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag || !drag.dragging) return;

    try {
      if (e.currentTarget.hasPointerCapture(drag.pointerId)) {
        e.currentTarget.releasePointerCapture(drag.pointerId);
      }
    } catch {
      // Ignore release errors
    }

    suppressClickRef.current = true;
    window.setTimeout(() => {
      suppressClickRef.current = false;
    }, 60);

    setIsDragging(false);
    setDragPreviewTab(null);
    const targetTab = drag.previewTab;
    const targetRect = rectsRef.current[targetTab];
    if (targetRect) {
      xMv.set(targetRect.left);
      wMv.set(targetRect.width);
    }
    if (targetTab !== value) {
      selectTab(targetTab);
    }
  };

  const highlightedId = dragPreviewTab ?? value;
  const dropletScale = reducedMotion
    ? 1
    : isDragging
      ? 1.07
      : isSettling
        ? 1.04
        : 1;

  return (
    <div
      ref={navRef}
      role="tablist"
      aria-label="Primary dashboard views"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
      className="cb-liquid-track relative inline-flex items-center gap-1 rounded-full p-1 select-none"
    >
      {/* Layer 1: Real Interactive Tab Buttons (z-[1]) */}
      {tabs.map((tab, idx) => {
        const Icon = tab.icon;
        const isActive = tab.id === value;
        const isLit = tab.id === highlightedId;

        return (
          <button
            key={tab.id}
            ref={(node) => {
              btnRefs.current[tab.id] = node;
            }}
            role="tab"
            aria-selected={isActive}
            aria-current={isActive ? "page" : undefined}
            type="button"
            onClick={() => {
              if (suppressClickRef.current) return;
              selectTab(tab.id);
            }}
            onKeyDown={(e) => {
              let nextIdx = -1;
              if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
              else if (e.key === "ArrowLeft")
                nextIdx = (idx - 1 + tabs.length) % tabs.length;
              else if (e.key === "Home") nextIdx = 0;
              else if (e.key === "End") nextIdx = tabs.length - 1;
              if (nextIdx >= 0) {
                e.preventDefault();
                const nextTab = tabs[nextIdx].id;
                selectTab(nextTab);
                btnRefs.current[nextTab]?.focus();
              }
            }}
            className="cb-glass-btn relative z-[1] rounded-full px-3.5 py-1.5 text-xs sm:text-sm font-bold whitespace-nowrap cursor-pointer inline-flex items-center gap-1.5 transition-colors duration-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-current"
            style={{
              color: isLit ? "var(--lg-tab-active)" : "var(--lg-tab-inactive)",
              opacity: isLit ? 1 : 0.72,
            }}
          >
            {Icon && <Icon className="h-3.5 w-3.5 shrink-0" />}
            <span>{tab.label}</span>
            {typeof tab.badge === "number" && tab.badge > 0 && (
              <span
                className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold leading-none"
                style={{
                  background: "var(--lg-well-bg)",
                  color: isLit ? "var(--lg-tab-active)" : "var(--lg-tab-inactive)",
                  boxShadow: "var(--lg-well-shadow)",
                }}
              >
                {tab.badge}
              </span>
            )}
          </button>
        );
      })}

      {/* Layer 2: Floating Refractive Droplet + Counter-Shifted Mirror Row (z-10, pointer-events-none) */}
      <motion.div
        aria-hidden="true"
        className="pointer-events-none absolute top-0 left-0 z-10"
        style={{
          x: xSpring,
          y: topMv,
          width: wSpring,
          height: hMv,
          opacity: opacityMv,
          transformOrigin: "center",
          willChange: "transform",
        }}
      >
        <motion.div
          className="h-full w-full rounded-full"
          animate={{ scale: dropletScale }}
          transition={{ type: "spring", stiffness: 420, damping: 28 }}
        >
          <LiquidGlassLens
            radius={999}
            bevelDepth={10}
            scale={18}
            aberration={2.5}
            verticalGain={0.22}
            frost={0}
            overlay={
              <div
                className="pointer-events-none absolute inset-0 z-[2] rounded-full"
                style={{
                  background: isDark
                    ? "linear-gradient(180deg, rgba(255,255,255,0.12) 0%, rgba(255,255,255,0.01) 46%, rgba(255,255,255,0.05) 100%)"
                    : "linear-gradient(180deg, rgba(255,255,255,0.52) 0%, rgba(255,255,255,0.06) 46%, rgba(255,255,255,0.22) 100%)",
                  boxShadow: isDark
                    ? "0 8px 22px rgba(0,0,0,0.46), inset 0 1.5px 0 rgba(255,255,255,0.62), inset 0 -1px 0 rgba(255,255,255,0.18)"
                    : "0 8px 22px rgba(15,23,42,0.18), inset 0 1.5px 0 rgba(255,255,255,0.94), inset 0 -1px 0 rgba(15,23,42,0.12)",
                }}
              />
            }
          >
            {/* Opaque-matched track fill occludes unbent underlying buttons (zero double text) */}
            <div
              className="relative h-full w-full"
              style={{ backgroundColor: "var(--cb-lens-bg)" }}
            >
              {/* Counter-shifted exact mirror copy of the tab row */}
              <motion.div
                aria-hidden="true"
                className="pointer-events-none absolute top-0 left-0 inline-flex items-center gap-1 p-1 whitespace-nowrap"
                style={{
                  x: mirrorX,
                  y: mirrorY,
                  width: trackWMv,
                  height: trackHMv,
                }}
              >
                {tabs.map((tab) => {
                  const Icon = tab.icon;
                  return (
                    <div
                      key={`mirror-${tab.id}`}
                      className="rounded-full px-3.5 py-1.5 text-xs sm:text-sm font-bold whitespace-nowrap inline-flex items-center gap-1.5"
                      style={{ color: "var(--cb-lens-ink)" }}
                    >
                      {Icon && <Icon className="h-3.5 w-3.5 shrink-0" />}
                      <span>{tab.label}</span>
                      {typeof tab.badge === "number" && tab.badge > 0 && (
                        <span
                          className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold leading-none"
                          style={{
                            background: "var(--lg-well-bg)",
                            color: "var(--cb-lens-ink)",
                            boxShadow: "var(--lg-well-shadow)",
                          }}
                        >
                          {tab.badge}
                        </span>
                      )}
                    </div>
                  );
                })}
              </motion.div>
            </div>
          </LiquidGlassLens>
        </motion.div>
      </motion.div>
    </div>
  );
}

/** Accessible floating rounded Corbel Side Sheet with Escape key + focus restore. */
export function Sheet({
  open,
  onClose,
  title,
  subtitle,
  children,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    const raf = requestAnimationFrame(() => {
      panelRef.current?.focus();
    });
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("keydown", onKey);
      prevFocusRef.current?.focus();
    };
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50 flex justify-end p-3 sm:p-5">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={onClose}
            className="fixed inset-0 bg-black/45 backdrop-blur-xs"
          />
          <motion.aside
            ref={panelRef}
            tabIndex={-1}
            role="dialog"
            aria-modal="true"
            aria-label={title}
            initial={{ x: "100%", opacity: 0.7 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: "100%", opacity: 0.6 }}
            transition={{ duration: 0.34, ease: EXPO }}
            className="relative z-10 w-full max-w-xl h-full cb-float cb-scroll overflow-y-auto p-5 sm:p-6 flex flex-col gap-4 outline-none"
          >
            <div className="flex items-start justify-between gap-4 pb-3" style={{ borderBottom: "1px solid var(--hairline)" }}>
              <div className="min-w-0">
                {subtitle && (
                  <div className="text-xs font-mono uppercase tracking-wider mb-1" style={{ color: "var(--ink-3)" }}>
                    {subtitle}
                  </div>
                )}
                <h2 className="text-base sm:text-lg font-semibold leading-snug" style={{ color: "var(--ink)" }}>
                  {title}
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close panel"
                className="rounded-full px-2.5 py-1 text-xs font-medium cursor-pointer"
                style={{ background: "var(--inset)", color: "var(--ink-2)" }}
              >
                Esc
              </button>
            </div>
            <div className="flex-1 flex flex-col gap-4">{children}</div>
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}

/** Accessible toggle switch. */
export function Switch({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="cb-interactive-chip inline-flex items-center gap-2 text-xs font-medium cursor-pointer select-none"
      style={{ color: "var(--ink-2)" }}
    >
      <span
        className="cb-switch-track relative inline-flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition-all"
        style={{
          background: checked ? "var(--pill-bg)" : "var(--inset)",
          border: "1px solid var(--hairline)",
        }}
      >
        <motion.span
          layout
          transition={{ type: "spring", stiffness: 520, damping: 32 }}
          className="cb-switch-thumb h-3.5 w-3.5 rounded-full"
          style={{
            background: checked ? "var(--pill-fg)" : "var(--ink-3)",
            marginLeft: checked ? "auto" : 0,
          }}
        />
      </span>
      <span>{label}</span>
    </button>
  );
}

/** Corbel 4-Palette Picker with live mini swatch dots. */
export function PalettePicker({
  value,
  onChange,
}: {
  value: CorbelPalette;
  onChange: (next: CorbelPalette) => void;
}) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
      {PALETTE_SWATCHES.map((p) => {
        const active = p.id === value;
        return (
          <button
            key={p.id}
            type="button"
            onClick={() => onChange(p.id)}
            className="cb-interactive-chip cb-hover-card cb-spotlight cb-tap-box cb-stat-card text-left rounded-2xl p-3.5 transition-all cursor-pointer"
            style={{
              background: active ? "var(--inset)" : "transparent",
              border: active ? "1.5px solid var(--pill-bg)" : "1px solid var(--hairline)",
            }}
          >
            <div className="flex items-center justify-between gap-2 mb-1.5">
              <span className="text-sm font-semibold" style={{ color: "var(--ink)" }}>
                {p.label}
              </span>
              <span className="inline-flex items-center gap-1">
                {p.colors.map((hex, i) => (
                  <span
                    key={`${p.id}-${i}`}
                    className="h-3 w-3 rounded-full border border-black/15"
                    style={{ background: hex }}
                  />
                ))}
              </span>
            </div>
            <p className="text-xs" style={{ color: "var(--ink-3)" }}>
              {p.desc}
            </p>
          </button>
        );
      })}
    </div>
  );
}

/** Subtle informational tooltip trigger. */
export function InfoDot({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        aria-label={text}
        className="h-4 w-4 rounded-full text-[10px] font-semibold inline-grid place-items-center cursor-help"
        style={{ background: "rgba(255,255,255,0.14)", color: "currentColor" }}
      >
        ?
      </button>
      <AnimatePresence>
        {open && (
          <motion.span
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 4 }}
            transition={{ duration: 0.16 }}
            className="absolute right-0 top-6 z-40 w-64 rounded-xl p-2.5 text-[11px] leading-relaxed cb-float"
            style={{ color: "var(--ink)" }}
          >
            {text}
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}

/** Compact KPI spark bar strip. */
export function MiniBars({ values }: { values: number[] }) {
  const max = Math.max(0.01, ...values);
  return (
    <div className="flex items-end gap-1 h-7" aria-hidden="true">
      {values.slice(0, 8).map((v, i) => (
        <motion.span
          key={i}
          initial={{ height: "15%" }}
          animate={{ height: `${Math.max(18, Math.round((v / max) * 100))}%` }}
          transition={{ duration: 0.45, delay: i * 0.04, ease: EXPO }}
          className="w-1.5 rounded-full"
          style={{ background: "currentColor", opacity: i === 0 ? 0.92 : 0.35 }}
        />
      ))}
    </div>
  );
}

/** Compact SVG sparkline across ranked cells. */
export function Spark({ values }: { values: number[] }) {
  const pts = values.length > 1 ? values : [0.5, values[0] ?? 0.8];
  const min = Math.min(...pts);
  const max = Math.max(min + 0.05, ...pts);
  const w = 96;
  const h = 28;
  const d = pts
    .map((v, i) => {
      const x = (i / (pts.length - 1)) * (w - 4) + 2;
      const y = h - 3 - ((v - min) / (max - min)) * (h - 6);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" className="overflow-visible">
      <motion.path
        d={d}
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.65, ease: EXPO }}
      />
    </svg>
  );
}

/** Compact radial ring visualizer for Intact Answer Rate. */
export function MiniRing({ pct }: { pct: number }) {
  const r = 11;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
      <circle cx="14" cy="14" r={r} fill="none" stroke="currentColor" strokeOpacity="0.2" strokeWidth="3" />
      <motion.circle
        cx="14"
        cy="14"
        r={r}
        fill="none"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
        strokeDasharray={c}
        initial={{ strokeDashoffset: c }}
        animate={{ strokeDashoffset: c * (1 - clamped / 100) }}
        transition={{ duration: 0.7, ease: EXPO }}
        transform="rotate(-90 14 14)"
      />
    </svg>
  );
}

/** Compact equaliser visualizer for cache hits. */
export function Equaliser({ ratio }: { ratio: number }) {
  const bars = [0.45, 0.75, 0.95, 0.65, Math.max(0.25, ratio)];
  return (
    <div className="flex items-end gap-1 h-7" aria-hidden="true">
      {bars.map((v, i) => (
        <motion.span
          key={i}
          initial={{ height: "20%" }}
          animate={{ height: `${Math.round(v * 100)}%` }}
          transition={{ duration: 0.5, delay: i * 0.05, ease: BACK }}
          className="w-1.5 rounded-full"
          style={{ background: "currentColor", opacity: i === 2 ? 0.9 : 0.4 }}
        />
      ))}
    </div>
  );
}

/** Corbel Ocean Semicircular Gauge (0–100 RAG Health Score). */
export function RadialGauge({ score }: { score: number }) {
  const clamped = Math.max(0, Math.min(100, score));
  const r = 68;
  const halfC = Math.PI * r;
  const offset = halfC * (1 - clamped / 100);

  return (
    <svg viewBox="0 0 180 106" className="cb-ocean-gauge w-full max-w-[210px] mx-auto overflow-visible" aria-hidden="true">
      <path
        d={`M ${90 - r} 92 A ${r} ${r} 0 0 1 ${90 + r} 92`}
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.16"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <motion.path
        d={`M ${90 - r} 92 A ${r} ${r} 0 0 1 ${90 + r} 92`}
        fill="none"
        stroke="var(--ocean-arc)"
        strokeWidth="12"
        strokeLinecap="round"
        strokeDasharray={halfC}
        initial={{ strokeDashoffset: halfC }}
        animate={{ strokeDashoffset: offset }}
        transition={{ duration: 0.85, ease: EXPO }}
      />
      <text
        x="90"
        y="78"
        textAnchor="middle"
        fill="currentColor"
        fontSize="28"
        fontWeight="700"
        className="tabular-nums"
      >
        {Math.round(clamped)}
      </text>
      <text x="90" y="96" textAnchor="middle" fill="currentColor" opacity="0.65" fontSize="11">
        / 100 RAG HEALTH
      </text>
    </svg>
  );
}
