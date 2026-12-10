import { NextResponse } from "next/server";
import { getEngine, ncores } from "@/lib/engine";
import { isBusy } from "@/lib/jobs";
import { SPEC, type InfoResponse } from "@/lib/params";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  const e = await getEngine();
  const body: InfoResponse = {
    cores: ncores(),
    engine: e.kind,
    engineLabel: e.label,
    spec: Object.fromEntries(Object.entries(SPEC).map(([k, v]) => [k, { min: v.min, max: v.max, default: v.default }])),
    busy: isBusy(),
  };
  return NextResponse.json(body, { headers: { "Cache-Control": "no-store" } });
}
