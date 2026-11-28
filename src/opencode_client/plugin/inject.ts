// opencode plugin: deliver queued external updates into the next tool result.
//
// Queue protocol (shared with opencode_client/queue.py):
//   $OPENCODE_INJECT_ROOT/<sessionID>/<ns>_<item_id>.json
//   claim = rename .json -> .claimed (only one claimant wins), delete after use.
// The marker text must stay byte-identical to queue.format_marker().
import { readdirSync, readFileSync, renameSync, unlinkSync } from "node:fs"
import { join } from "node:path"

type Item = { id: string; text: string; wake: boolean; queued_at: string }

const marker = (item: Item) =>
  `\n\n[External update received while you were working | id=${item.id}]\n${item.text}`

function claimAll(dir: string): Item[] {
  let names: string[]
  try {
    names = readdirSync(dir).filter((n) => n.endsWith(".json")).sort()
  } catch {
    return [] // no queue for this session (or unreadable root)
  }
  const items: Item[] = []
  for (const name of names) {
    const src = join(dir, name)
    const claimed = src.slice(0, -".json".length) + ".claimed"
    try {
      renameSync(src, claimed)
    } catch {
      continue // another consumer won this item
    }
    try {
      items.push(JSON.parse(readFileSync(claimed, "utf8")))
    } finally {
      try { unlinkSync(claimed) } catch {}
    }
  }
  return items
}

export const InjectPlugin = async () => {
  const root = process.env.OPENCODE_INJECT_ROOT
  return {
    "tool.execute.after": async (input: { sessionID: string }, output: { output: unknown }) => {
      if (!root) return
      try {
        const items = claimAll(join(root, input.sessionID))
        if (items.length === 0) return
        output.output = String(output.output ?? "") + items.map(marker).join("")
      } catch (e) {
        console.error("[opencode-client inject plugin]", e)
      }
    },
  }
}
