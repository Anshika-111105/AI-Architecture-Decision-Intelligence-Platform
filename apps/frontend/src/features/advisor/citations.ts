import type { AdvisorResponse, Citation } from '../../types/proposed'

/** Citations in the order the answer first uses them, so the reader sees [1], [2], ... in sequence. */
export function numberedCitations(r: AdvisorResponse): { number: number; citation: Citation }[] {
  const byId = new Map(r.citations.map((c) => [c.id, c]))
  const order: string[] = []
  for (const s of r.segments) for (const id of s.citation_ids) if (byId.has(id) && !order.includes(id)) order.push(id)
  // Retrieved but unused evidence is still listed, after the cited ones.
  for (const c of r.citations) if (!order.includes(c.id)) order.push(c.id)
  return order.map((id, i) => ({ number: i + 1, citation: byId.get(id) as Citation }))
}

/** Share of answer sentences that have at least one citation (0 to 1). */
export function groundedShare(r: AdvisorResponse): number {
  if (r.segments.length === 0) return 0
  return r.segments.filter((s) => s.citation_ids.length > 0).length / r.segments.length
}