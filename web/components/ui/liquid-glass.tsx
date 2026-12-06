"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { useReducedMotion } from "motion/react";
import { cn } from "@/lib/utils";

export interface DisplacementOptions {
  verticalGain?: number;
  dpr?: number;
}

export interface LiquidGlassProps extends React.HTMLAttributes<HTMLDivElement> {
  radius?: number;
  bevelDepth?: number;
  scale?: number;
  aberration?: number;
  frost?: number;
  tint?: number;
  tintRgb?: string;
  verticalGain?: number;
  resizeDebounceMs?: number;
  children?: React.ReactNode;
}

function clampByte(n: number): number {
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

/**
 * Signed Distance Function for a centered rounded box of half-extents (hw, hh)
 * and corner radius r. Negative inside, zero on rim, positive outside.
 */
export function sdRoundedBox(
  px: number,
  py: number,
  hw: number,
  hh: number,
  r: number,
): number {
  const cr = Math.max(0, Math.min(r, hw, hh));
  const qx = Math.abs(px) - (hw - cr);
  const qy = Math.abs(py) - (hh - cr);
  return (
    Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) +
    Math.min(Math.max(qx, qy), 0) -
    cr
  );
}

/** Smooth squircle-dome slope refraction via Snell's law (air n1=1 -> crown glass n2=1.52). */
export function buildPhiTable(
  bezelDepth: number,
  samples = 256,
  ior = 1.52,
): Float32Array {
  const table = new Float32Array(samples);
  const eps = 1e-4;
  const heightAt = (u: number): number => {
    const clamped = Math.max(0, Math.min(1, u));
    return Math.pow(Math.max(0, 1 - Math.pow(clamped, 4)), 0.25);
  };

  let maxPhi = 1e-5;
  for (let i = 0; i < samples; i++) {
    const t = i / (samples - 1); // 0 = inner flat start, 1 = outer rim
    const u0 = Math.max(0, t - eps);
    const u1 = Math.min(1, t + eps);
    const slope = Math.abs((heightAt(u0) - heightAt(u1)) / Math.max(eps, u1 - u0));
    const alpha = Math.atan(slope * (bezelDepth > 0 ? 1 : 0));
    const beta = Math.asin(Math.min(0.999, Math.sin(alpha) / ior));
    const phi = Math.max(0, alpha - beta);
    table[i] = phi;
    if (phi > maxPhi) maxPhi = phi;
  }

  for (let i = 0; i < samples; i++) {
    table[i] = table[i] / maxPhi;
  }
  return table;
}

export function bendFromDepth(
  depth: number,
  bevelDepth: number,
  phiTable: Float32Array,
): number {
  if (bevelDepth <= 0 || depth >= bevelDepth || depth < 0) return 0;
  const t = 1 - depth / bevelDepth;
  const fIdx = Math.max(0, Math.min(1, t)) * (phiTable.length - 1);
  const lo = Math.floor(fIdx);
  const hi = Math.min(phiTable.length - 1, lo + 1);
  const frac = fIdx - lo;
  return phiTable[lo] * (1 - frac) + phiTable[hi] * frac;
}

/**
 * Generates an RG optical normal/displacement buffer for the squircle-dome bevel
 * while leaving the flat interior strictly neutral (128, 128) so text stays crisp.
 */
export function computeDisplacementData(
  width: number,
  height: number,
  radius: number,
  bevelDepth: number,
  options: DisplacementOptions = {},
): ImageData {
  const { verticalGain = 1.0, dpr = 2 } = options;
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const data = new Uint8ClampedArray(w * h * 4);

  const hw = w / 2;
  const hh = h / 2;
  const cr = Math.max(0, Math.min(radius, hw, hh));
  const bevel = Math.max(2, Math.min(bevelDepth, cr > 0 ? cr : Math.min(hw, hh)));
  const phiTable = buildPhiTable(bevel);
  const fadePx = Math.max(1, 1.5 * dpr);

  for (let y = 0; y < h; y++) {
    const py = y + 0.5 - hh;
    const qy = Math.abs(py) - (hh - cr);
    const outY = qy > 0 ? qy : 0;

    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const px = x + 0.5 - hw;
      const qx = Math.abs(px) - (hw - cr);
      const outX = qx > 0 ? qx : 0;

      const outLen = Math.hypot(outX, outY);
      const d = outLen + Math.min(Math.max(qx, qy), 0) - cr;

      if (d >= 0 || -d >= bevel) {
        data[idx] = 128;
        data[idx + 1] = 128;
        data[idx + 2] = 128;
        data[idx + 3] = 255;
        continue;
      }

      let nx = 0;
      let ny = 0;
      if (outLen > 1e-4) {
        nx = (px >= 0 ? 1 : -1) * (outX / outLen);
        ny = (py >= 0 ? 1 : -1) * (outY / outLen);
      } else if (qx > qy) {
        nx = px >= 0 ? 1 : -1;
      } else {
        ny = py >= 0 ? 1 : -1;
      }

      // Smooth 1.5px outer-edge taper prevents seam bleed; verticalGain attenuates short-axis pull
      const edgeFade = Math.min(1, -d / fadePx);
      const bend = bendFromDepth(-d, bevel, phiTable) * edgeFade;
      const dx = Math.max(-1, Math.min(1, -nx * bend));
      const dy = Math.max(-1, Math.min(1, -ny * bend * verticalGain));
      data[idx] = clampByte(Math.round(128 + dx * 127));
      data[idx + 1] = clampByte(Math.round(128 + dy * 127));
      data[idx + 2] = 128;
      data[idx + 3] = 255;
    }
  }

  return new ImageData(data, w, h);
}

export function generateDisplacementBlobUrl(
  width: number,
  height: number,
  radius: number,
  bevelDepth: number,
  options: DisplacementOptions = {},
): Promise<string> {
  return new Promise((resolve) => {
    const w = Math.max(1, Math.min(1024, Math.round(width)));
    const h = Math.max(1, Math.min(512, Math.round(height)));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      resolve("");
      return;
    }
    ctx.putImageData(
      computeDisplacementData(w, h, radius, bevelDepth, options),
      0,
      0,
    );
    canvas.toBlob((blob) => {
      resolve(blob ? URL.createObjectURL(blob) : "");
    }, "image/png");
  });
}

function prefersReducedTransparency(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(prefers-reduced-transparency: reduce)").matches;
}

function isSafariLike(): boolean {
  if (typeof navigator === "undefined") return false;
  return (
    /Safari/i.test(navigator.userAgent) &&
    !/Chrome|Chromium|Edg|CriOS|FxiOS/i.test(navigator.userAgent)
  );
}

function supportsUrlBackdropFilter(): boolean {
  if (typeof window === "undefined" || typeof navigator === "undefined") {
    return false;
  }
  if (isSafariLike() || /Firefox/i.test(navigator.userAgent)) return false;
  const isChromium = "chrome" in window || /Edg\//.test(navigator.userAgent);
  return (
    isChromium &&
    typeof CSS !== "undefined" &&
    CSS.supports("backdrop-filter", "url(#x)")
  );
}

function buildFilterSvg({
  filterId,
  blobUrl,
  width,
  height,
  scale,
  aberration,
  frost,
}: {
  filterId: string;
  blobUrl: string;
  width: number;
  height: number;
  scale: number;
  aberration: number;
  frost: number;
}) {
  const sourceIn = frost > 0 ? "blurred" : "SourceGraphic";
  return (
    <svg
      aria-hidden="true"
      width="0"
      height="0"
      style={{
        position: "fixed",
        width: 0,
        height: 0,
        overflow: "hidden",
        pointerEvents: "none",
        opacity: 0,
      }}
    >
      <defs>
        <filter
          id={filterId}
          x="0"
          y="0"
          width="100%"
          height="100%"
          colorInterpolationFilters="sRGB"
        >
          <feImage
            href={blobUrl}
            x="0"
            y="0"
            width={width}
            height={height}
            preserveAspectRatio="none"
            result="dispMap"
          />

          {frost > 0 && (
            <feGaussianBlur
              in="SourceGraphic"
              stdDeviation={frost}
              result="blurred"
            />
          )}

          <feDisplacementMap
            in={sourceIn}
            in2="dispMap"
            scale={scale + aberration}
            xChannelSelector="R"
            yChannelSelector="G"
            result="dispR"
          />
          <feDisplacementMap
            in={sourceIn}
            in2="dispMap"
            scale={scale}
            xChannelSelector="R"
            yChannelSelector="G"
            result="dispG"
          />
          <feDisplacementMap
            in={sourceIn}
            in2="dispMap"
            scale={Math.max(0, scale - aberration)}
            xChannelSelector="R"
            yChannelSelector="G"
            result="dispB"
          />

          <feColorMatrix
            in="dispR"
            type="matrix"
            values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0"
            result="rOnly"
          />
          <feColorMatrix
            in="dispG"
            type="matrix"
            values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0"
            result="gOnly"
          />
          <feColorMatrix
            in="dispB"
            type="matrix"
            values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0"
            result="bOnly"
          />

          <feBlend in="rOnly" in2="gOnly" mode="screen" result="rg" />
          <feBlend in="rg" in2="bOnly" mode="screen" result="rgb" />
          <feComposite in="rgb" in2="dispG" operator="atop" />
        </filter>
      </defs>
    </svg>
  );
}

interface CachedGlassMap {
  blobUrl: string;
  width: number;
  height: number;
}

const MAX_GLASS_CACHE = 24;
const glassMapCache = new Map<string, CachedGlassMap>();

function quantizePx(n: number): number {
  return Math.max(16, Math.round(n / 4) * 4);
}

function getCachedGlassMap(key: string): CachedGlassMap | undefined {
  const hit = glassMapCache.get(key);
  if (!hit) return undefined;
  // Refresh LRU recency
  glassMapCache.delete(key);
  glassMapCache.set(key, hit);
  return hit;
}

function setCachedGlassMap(key: string, value: CachedGlassMap): void {
  if (glassMapCache.has(key)) {
    glassMapCache.delete(key);
  } else if (glassMapCache.size >= MAX_GLASS_CACHE) {
    const oldestKey = glassMapCache.keys().next().value;
    if (oldestKey !== undefined) {
      const oldest = glassMapCache.get(oldestKey);
      glassMapCache.delete(oldestKey);
      if (oldest?.blobUrl) {
        URL.revokeObjectURL(oldest.blobUrl);
      }
    }
  }
  glassMapCache.set(key, value);
}

export interface LiquidGlassLensProps
  extends React.HTMLAttributes<HTMLDivElement> {
  radius?: number;
  bevelDepth?: number;
  scale?: number;
  aberration?: number;
  frost?: number;
  verticalGain?: number;
  overlay?: React.ReactNode;
  children?: React.ReactNode;
}

const lensBlobCache = new Map<string, string>();

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Refraction Mirror Lens using standard CSS `filter: url(#...)` + `contain: paint`
 * rather than `backdrop-filter: url(...)`. Works reliably in Chrome, Edge,
 * Firefox, and Safari with 1:1 coordinate lock via an exact-size sibling <svg>.
 */
export function LiquidGlassLens({
  radius = 999,
  bevelDepth = 10,
  scale = 18,
  aberration = 2.5,
  frost = 0,
  verticalGain = 1.0,
  overlay,
  className,
  style,
  children,
  ...rest
}: LiquidGlassLensProps) {
  const uid = useId().replace(/:/g, "");
  const filterId = `lg-mirror-${uid}`;
  const reducedMotion = useReducedMotion();
  const [mapUrl, setMapUrl] = useState<string>("");

  const mapW = 256;
  const mapH = 88;
  const mapRadius = radius >= 999 ? mapH / 2 : Math.min(radius, mapH / 2);
  // Scale UI pixel bevelDepth (~40px pill) onto the 2x HiDPI 88px displacement bitmap
  const scaledBevel = bevelDepth * (mapH / 40);
  const cacheKey = `${mapW}x${mapH}-${mapRadius}-${scaledBevel.toFixed(1)}-vg${verticalGain.toFixed(2)}`;
  const cachedMapUrl = lensBlobCache.get(cacheKey) ?? "";

  // Fixed high-res pill displacement map (256x88) built once & cached so dragging has zero rebuilds
  useEffect(() => {
    if (reducedMotion || prefersReducedTransparency() || prefersReducedMotion()) {
      return;
    }
    if (lensBlobCache.has(cacheKey)) return;

    let cancelled = false;
    void generateDisplacementBlobUrl(mapW, mapH, mapRadius, scaledBevel, {
      verticalGain,
      dpr: 2,
    }).then((url) => {
      if (cancelled || !url) return;
      lensBlobCache.set(cacheKey, url);
      setMapUrl(url);
    });

    return () => {
      cancelled = true;
    };
  }, [cacheKey, mapRadius, scaledBevel, verticalGain, reducedMotion]);

  const resolvedMapUrl =
    reducedMotion || prefersReducedTransparency() ? "" : cachedMapUrl || mapUrl;
  const activeFilter = resolvedMapUrl ? `url(#${filterId})` : undefined;
  const sourceIn = frost > 0 ? "blurred" : "SourceGraphic";

  return (
    <div
      className={cn("relative h-full w-full", className)}
      style={{
        borderRadius: radius >= 999 ? 9999 : radius,
        backgroundColor: "var(--cb-lens-bg)",
        ...style,
      }}
      {...rest}
    >
      {/* Exact-bounds sibling SVG so feImage 0%..100% stays locked 1:1 on every animation frame */}
      {resolvedMapUrl && (
        <svg
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full opacity-0"
        >
          <defs>
            <filter
              id={filterId}
              filterUnits="objectBoundingBox"
              x="0%"
              y="0%"
              width="100%"
              height="100%"
              colorInterpolationFilters="sRGB"
            >
              <feImage
                href={resolvedMapUrl}
                x="0%"
                y="0%"
                width="100%"
                height="100%"
                preserveAspectRatio="none"
                result="map"
              />

              {frost > 0 && (
                <feGaussianBlur
                  in="SourceGraphic"
                  stdDeviation={frost}
                  result="blurred"
                />
              )}

              <feDisplacementMap
                in={sourceIn}
                in2="map"
                scale={scale + aberration}
                xChannelSelector="R"
                yChannelSelector="G"
                result="dispR"
              />
              <feDisplacementMap
                in={sourceIn}
                in2="map"
                scale={scale}
                xChannelSelector="R"
                yChannelSelector="G"
                result="dispG"
              />
              <feDisplacementMap
                in={sourceIn}
                in2="map"
                scale={Math.max(0, scale - aberration)}
                xChannelSelector="R"
                yChannelSelector="G"
                result="dispB"
              />

              <feColorMatrix
                in="dispR"
                type="matrix"
                values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0"
                result="rOnly"
              />
              <feColorMatrix
                in="dispG"
                type="matrix"
                values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0"
                result="gOnly"
              />
              <feColorMatrix
                in="dispB"
                type="matrix"
                values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0"
                result="bOnly"
              />

              <feBlend in="rOnly" in2="gOnly" mode="screen" result="rg" />
              <feBlend in="rg" in2="bOnly" mode="screen" result="rgb" />
              <feComposite in="rgb" in2="dispG" operator="atop" />
            </filter>
          </defs>
        </svg>
      )}

      {/* Clipped Mirror Viewport with CSS contain:paint + standard SVG filter */}
      <div
        className="relative h-full w-full overflow-hidden"
        style={{
          borderRadius: radius >= 999 ? 9999 : radius,
          contain: "paint",
          filter: activeFilter,
        }}
      >
        {children}
      </div>

      {/* Specular Glass Rim Overlay above the filtered viewport */}
      {overlay}
    </div>
  );
}

/**
 * Snell's-law Liquid Glass optical container with squircle-dome displacement,
 * RGB chromatic dispersion on Chromium, quantized 4px LRU blob cache,
 * and automatic glossy fallbacks on Safari, Firefox, and reduced-transparency systems.
 */
export function LiquidGlass({
  radius = 999,
  bevelDepth = 10,
  scale = 16,
  aberration = 2.5,
  frost = 0.25,
  tint = 0.16,
  tintRgb = "255 255 255",
  verticalGain = 1.0,
  resizeDebounceMs = 80,
  className,
  style,
  children,
  ...rest
}: LiquidGlassProps) {
  const uid = useId().replace(/:/g, "");
  const filterId = `lg-snell-${uid}`;
  const hostRef = useRef<HTMLDivElement>(null);

  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [activeMap, setActiveMap] = useState<CachedGlassMap | null>(null);
  const [canRefract, setCanRefract] = useState<boolean>(false);

  // Measure host size with immediate first commit and debounced subsequent spring resizes
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const supported = supportsUrlBackdropFilter() && !prefersReducedTransparency();
    setCanRefract(supported);

    let timerId: number | null = null;
    let firstCommit = true;

    const commitSize = (rawW: number, rawH: number) => {
      const w = quantizePx(rawW);
      const h = quantizePx(rawH);
      setSize((prev) => (prev && prev.w === w && prev.h === h ? prev : { w, h }));
    };

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width: w, height: h } = entry.contentRect;
      if (w < 4 || h < 4) return;

      if (firstCommit) {
        firstCommit = false;
        commitSize(w, h);
        return;
      }

      if (timerId !== null) window.clearTimeout(timerId);
      timerId = window.setTimeout(() => {
        timerId = null;
        commitSize(w, h);
      }, resizeDebounceMs);
    });

    observer.observe(el);
    return () => {
      observer.disconnect();
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [resizeDebounceMs]);

  const cacheKey =
    canRefract && size
      ? `${size.w}x${size.h}-${radius}-${bevelDepth}-${scale}-${aberration}-${frost}-vg${verticalGain.toFixed(2)}`
      : "";
  const cachedHit = cacheKey ? glassMapCache.get(cacheKey) : undefined;

  // Serve cached quantized displacement maps in 0ms or decode new size while keeping previous map visible
  useEffect(() => {
    if (!canRefract || !size || !cacheKey) return;
    if (cachedHit) {
      getCachedGlassMap(cacheKey);
      return;
    }

    let cancelled = false;
    void generateDisplacementBlobUrl(size.w, size.h, radius, bevelDepth, {
      verticalGain,
      dpr: 1,
    }).then(
      (nextUrl) => {
        if (cancelled) {
          if (nextUrl) URL.revokeObjectURL(nextUrl);
          return;
        }
        if (!nextUrl) return;
        const entry: CachedGlassMap = {
          blobUrl: nextUrl,
          width: size.w,
          height: size.h,
        };
        setCachedGlassMap(cacheKey, entry);
        setActiveMap(entry);
      },
    );

    return () => {
      cancelled = true;
    };
  }, [canRefract, size, cacheKey, cachedHit, radius, bevelDepth, verticalGain]);

  const resolvedMap = cachedHit ?? activeMap;
  const useSvgFilter = canRefract && Boolean(resolvedMap?.blobUrl);
  const fallbackBlur = Math.max(2, frost * 10);
  const backdropValue = useSvgFilter
    ? `url(#${filterId}) brightness(1.04) saturate(1.22)`
    : `blur(${fallbackBlur}px) saturate(185%) brightness(1.06)`;

  const mergedStyle: React.CSSProperties = {
    borderRadius: radius >= 999 ? 9999 : radius,
    backgroundColor: `rgb(${tintRgb} / ${tint})`,
    backdropFilter: backdropValue,
    WebkitBackdropFilter: backdropValue,
    ...style,
  };

  return (
    <div
      ref={hostRef}
      className={cn("relative overflow-hidden", className)}
      style={mergedStyle}
      {...rest}
    >
      {useSvgFilter &&
        resolvedMap &&
        buildFilterSvg({
          filterId,
          blobUrl: resolvedMap.blobUrl,
          width: resolvedMap.width,
          height: resolvedMap.height,
          scale,
          aberration,
          frost,
        })}
      {children}
    </div>
  );
}
