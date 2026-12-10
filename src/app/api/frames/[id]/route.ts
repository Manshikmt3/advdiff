import { NextResponse } from "next/server";
import { getJob } from "@/lib/jobs";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** All frames as one gzip file containing a uint8 array of shape frames x ny x nx. */
export async function GET(_req: Request, ctx: { params: Promise<{ id: string }> }) {
  const { id } = await ctx.params;
  const job = getJob(id);
  if (!job?.frames) return NextResponse.json({ error: "no frames" }, { status: 404 });
  return new Response(new Uint8Array(job.frames), {
    // Served as a gzip *file* (no Content-Encoding header: Next strips it); the page inflates it with DecompressionStream.
    headers: { "Content-Type": "application/gzip", "Cache-Control": "no-store" },
  });
}
