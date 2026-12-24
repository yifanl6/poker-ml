export const positions = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
export const seats = positions.map((_, i) => "p" + (i + 1))
const six = ["MrPink", "MrBrown", "Pluribus", "MrBlue", "MrBlonde", "MrWhite"]
const demos = [
  [
    "100_45",
    "Chasing Hearts on the Button",
    "p6",
    "Ah8h",
    9,
    six,
    "p3 f|p4 cbr 225|p5 f|p6 cc|p1 f|p2 cc|d db KhTh6c|p2 cc|p4 cbr 362|p6 cc|p2 f|d db Qh|p4 cc|p6 cbr 724|p4 f",
  ],
  [
    "100_3",
    "King-High in a Three-Way Pot",
    "p2",
    "2hKc",
    8,
    six,
    "p3 f|p4 cbr 225|p5 f|p6 f|p1 cc|p2 cc|d db 3d6h9d|p1 cbr 170|p2 f|p4 cc|d db 5s|p1 cbr 600|p4 f",
  ],
  [
    "100_0",
    "A River Bet on Paired Sevens",
    "p4",
    "Ah4h",
    14,
    ["MrBlue", "MrBlonde", "MrWhite", "MrPink", "MrBrown", "Pluribus"],
    "p3 f|p4 cbr 210|p5 f|p6 f|p1 cc|p2 f|d db 7d5h9d|p1 cc|p4 cc|d db 7c|p1 cc|p4 cc|d db Qh|p1 cbr 230|p4 f",
  ],
  [
    "100_11",
    "Blind vs. Blind with Pluribus",
    "p2",
    "Ah6s",
    16,
    ["Pluribus", "MrBlue", "MrBlonde", "MrWhite", "MrPink", "MrBrown"],
    "p3 f|p4 f|p5 f|p6 f|p1 cc|p2 cc|d db 5d6h2h|p1 cc|p2 cbr 130|p1 cc|d db 3h|p1 cc|p2 cbr 300|p1 cc|d db Js|p1 cc|p2 cc",
  ],
]
export const examples = demos.map(([source, title, hero, cards, cursor, players, line]) => ({
  source,
  title,
  players,
  hand: { hero, cards, actions: line.split("|") },
  cursor,
}))
function recording(game) {
  return examples.find(
    (e) =>
      e.source === game.source && e.hand.hero === game.hand.hero && e.hand.cards === game.hand.cards,
  )
}

// Keep the PHH identifier for attribution and existing saves, even on alternate lines.
export function replayOrigin(game) {
  const source = recording(game)
  if (!source) return null
  const actions = game.hand.actions
  return source.hand.actions.length === actions.length &&
    source.hand.actions.every((a, i) => a === actions[i])
    ? "Recorded hand"
    : "Your variation"
}

export function displayTitle(game) {
  const source = recording(game)
  const oldTitle = "Hand #" + game.source
  if (source && (game.title === oldTitle || game.title === oldTitle + " · Variation"))
    return source.title + game.title.slice(oldTitle.length)
  return game.title
}

export function nameOf(game, seat) {
  if (game.names) return game.names[seat]
  if (game.hand.hero === seat) return "Hero"
  const i = seats.indexOf(seat)
  return recording(game)?.players[i] || "Player " + (i + 1)
}
export const fmt = (n) => n.toLocaleString("en-US")
export const pct = (n) => (100 * n).toFixed(1) + "%"
export const streetNames = ["Preflop", "Flop", "Turn", "River"]
export const suits = { h: "♥", d: "♦", c: "♣", s: "♠" }
export const pretty = (s) => s.charAt(0).toUpperCase() + s.slice(1)
export const describe = (actions) => {
  let highest = 100,
    paid = { p1: 50, p2: 100 },
    stage = 0
  return actions.map((raw, index) => {
    const [seat, verb, arg] = raw.split(" ")
    let text
    if (verb === "db") {
      stage++
      highest = 0
      paid = {}
      text = arg
        .match(/../g)
        .map((card) => card[0] + suits[card[1]])
        .join(" ")
    } else if (verb === "f") text = "Fold"
    else if (verb === "cc") {
      const amount = highest - (paid[seat] || 0)
      text = amount ? "Call " + fmt(amount) : "Check"
      paid[seat] = highest
    } else {
      text = (highest ? "Raise to " : "Bet ") + fmt(+arg)
      highest = paid[seat] = +arg
    }
    return { seat, text, stage, index: index + 1 }
  })
}
export async function request(path, body, method = body ? "POST" : "GET", signal) {
  const res = await fetch(path, {
    method,
    signal,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body && JSON.stringify(body),
  })
  if (res.status === 204) return
  const result = await res.json()
  if (!res.ok) {
    const error = new Error(result.detail?.[0]?.msg || result.detail || "Request failed")
    error.status = res.status
    throw error
  }
  return result
}
