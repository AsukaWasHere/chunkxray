"use client";

import React, { useEffect, useState } from "react";

export interface LiquidGlassLensFilterProps {
  filterId: string;
  scale?: number;
  aberration?: number;
  width?: number;
  height?: number;
  bezelRatio?: number;
  onSupportChange?: (supported: boolean) => void;
}

function clampByte(n: number): number {
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

/**
 * Procedurally builds an optical normal/displacement map for a rounded pill lens
 * using its exact Signed Distance Function (SDF).
 *
 * The inner flat center stays neutral (128, 128) so active tab text stays sharp,
 * while the curved outer bezel smoothly bends light toward the rim.
 */
export function buildPillDisplacementMap(
  width = 256,
  height = 104,
  bezelRatio = 0.34,
): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const img = ctx.createImageData(width, height);
  const data = img.data;

  const radius = height / 2;
  const halfW = width / 2;
  const halfH = height / 2;
  const hx = Math.max(0, halfW - radius);
  const hy = Math.max(0, halfH - radius);
  const bezelPx = Math.max(1, height * bezelRatio);

  for (let y = 0; y < height; y++) {
    const py = y + 0.5 - halfH;
    const ay = Math.abs(py);
    const qy = ay - hy;
    const outY = qy > 0 ? qy : 0;

    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const px = x + 0.5 - halfW;
      const ax = Math.abs(px);
      const qx = ax - hx;
      const outX = qx > 0 ? qx : 0;

      const outLen = Math.hypot(outX, outY);
      const sdf = outLen + Math.min(Math.max(qx, qy), 0) - radius;

      // Outside pill or inside flat center -> neutral zero displacement
      if (sdf > 0 || -sdf >= bezelPx) {
        data[idx] = 128;
        data[idx + 1] = 128;
        data[idx + 2] = 128;
        data[idx + 3] = 255;
        continue;
      }

      const distFromEdge = -sdf;
      const t = 1 - distFromEdge / bezelPx;
      const mag = Math.pow(t, 2.2);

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

      data[idx] = clampByte(Math.round(128 + nx * mag * 127));
      data[idx + 1] = clampByte(Math.round(128 + ny * mag * 127));
      data[idx + 2] = 128;
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}

/**
 * Hidden inline SVG filter providing 3-channel RGB chromatic dispersion
 * driven by the procedural rounded-pill SDF displacement map.
 */
export function LiquidGlassLensFilter({
  filterId,
  scale = 22,
  aberration = 5,
  width = 256,
  height = 104,
  bezelRatio = 0.34,
  onSupportChange,
}: LiquidGlassLensFilterProps) {
  const [mapUrl, setMapUrl] = useState<string>("");

  useEffect(() => {
    const isChromium =
      typeof window !== "undefined" &&
      ("chrome" in window || /Edg\//.test(navigator.userAgent)) &&
      !/Firefox/i.test(navigator.userAgent);

    const url = buildPillDisplacementMap(width, height, bezelRatio);
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setMapUrl(url);
    onSupportChange?.(Boolean(url) && isChromium);
  }, [width, height, bezelRatio, onSupportChange]);

  if (!mapUrl) return null;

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
          x="-10%"
          y="-10%"
          width="120%"
          height="120%"
          colorInterpolationFilters="sRGB"
        >
          <feImage
            href={mapUrl}
            x="0"
            y="0"
            width="100%"
            height="100%"
            preserveAspectRatio="none"
            result="dispMap"
          />

          <feDisplacementMap
            in="SourceGraphic"
            in2="dispMap"
            scale={scale + aberration}
            xChannelSelector="R"
            yChannelSelector="G"
            result="dispR"
          />
          <feDisplacementMap
            in="SourceGraphic"
            in2="dispMap"
            scale={scale}
            xChannelSelector="R"
            yChannelSelector="G"
            result="dispG"
          />
          <feDisplacementMap
            in="SourceGraphic"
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
          <feBlend in="rg" in2="bOnly" mode="screen" result="rgbDispersed" />
          <feComposite in="rgbDispersed" in2="dispG" operator="atop" />
        </filter>
      </defs>
    </svg>
  );
}

/**
 * Dedicated background silhouette merge filter (`#cb-liquid-merge`) inspired by
 * AppKit's `NSGlassEffectContainerView`. Applied ONLY to `aria-hidden="true"`
 * background shapes (`z-index: 0/1`) so foreground text and icons never blur.
 */
export function LiquidGlassMergeFilter({
  filterId = "cb-liquid-merge",
}: {
  filterId?: string;
}) {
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
        <filter id={filterId} colorInterpolationFilters="sRGB">
          <feGaussianBlur in="SourceGraphic" stdDeviation="6" result="blur" />
          <feColorMatrix
            in="blur"
            type="matrix"
            values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 18 -7"
            result="goo"
          />
          <feComposite in="SourceGraphic" in2="goo" operator="atop" />
        </filter>
      </defs>
    </svg>
  );
}
