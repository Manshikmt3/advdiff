import { NextResponse } from "next/server";
import { BusyError, startJob } from "@/lib/jobs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(req: Request) {
  try {
    const text = await req.text();
    if (text.length > 10_000) throw new Error("request too large");
    const { job, est } = await startJob(text ? JSON.parse(text) : {});
    return NextResponse.json({ id: job.id, estimate: est });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return NextResponse.json({ error: msg }, { status: e instanceof BusyError ? 409 : 400 });
  }
}
