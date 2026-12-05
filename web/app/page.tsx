import fs from "node:fs/promises";
import path from "node:path";

import { ChunkXRayDashboard } from "@/components/ui/chunkxray-dashboard";
import { parseXRayBundle, type XRayBundlePayload } from "@/lib/xray-types";

async function getInitialDemoData(): Promise<XRayBundlePayload> {
  "use cache";
  const bundlePath = path.join(process.cwd(), "public", "demo-xray.json");
  const rawText = await fs.readFile(bundlePath, "utf-8");
  return parseXRayBundle(JSON.parse(rawText) as unknown);
}

export default async function HomePage() {
  const initialData = await getInitialDemoData();
  return <ChunkXRayDashboard initialData={initialData} />;
}
