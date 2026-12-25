// One response carries the equity snapshot first, then the complete action values.
// Chunks can split a JSON line or contain both reports.
export async function loadInsights(id, revision, signal, update) {
  const url = `/v1/play/${id}/insights?revision=${revision}&progressive=true`
  const response = await fetch(url, { method: "GET", signal })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new Error(data?.detail || "Could not load analysis.")
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let pending = ""
  let complete = false
  try {
    while (!signal.aborted) {
      const { done, value } = await reader.read()
      pending += decoder.decode(value, { stream: !done })
      const lines = pending.split("\n")
      pending = done ? "" : lines.pop()
      for (const line of lines) {
        if (signal.aborted || !line.trim()) continue
        const report = JSON.parse(line)
        if (report.revision !== revision) throw new Error("This turn has changed.")
        update(report)
        complete = Array.isArray(report.values)
      }
      if (done) break
    }
    if (!complete && !signal.aborted) throw new Error("Action values could not be loaded.")
  } finally {
    reader.releaseLock()
  }
}
