import { personalities } from "./opponents"
import { PlayerReads } from "./PlayerReads"
import { Term } from "./Glossary"
import React, { useEffect, useRef, useState } from "react"
import { fmt, pct, pretty, request } from "./hands"

const chips = (n) => (n > 0 ? "+" : "") + fmt(Number(n.toFixed(2)))
const label = (move) => pretty(move.action) + (move.to ? " to " + fmt(move.to) : "")

export function DecisionSimulation({ endpoint, handNumber, cursor, game }) {
  const [probability, setProbability] = useState("adaptive")
  const adaptive = probability === "adaptive"
  const [report, setReport] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const pending = useRef(null)
  useEffect(() => () => pending.current?.abort(), [])

  async function simulate() {
    const controller = new AbortController()
    pending.current = controller
    setError("")
    setBusy(true)
    try {
      const data = await request(
        endpoint + "/simulate",
        {
          hand_number: handNumber,
          cursor,
          ...(adaptive
            ? { response_mode: "adaptive" }
            : { response_mode: "fixed", call_probability: Number(probability) }),
          range_mode: "bots",
        },
        "POST",
        controller.signal,
      )
      if (!controller.signal.aborted) setReport(data)
    } catch (e) {
      if (!controller.signal.aborted) setError(e.message)
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  const played = report?.values.find((v) => v.played)
  const comparison = report?.values[report.best_index]
  const wager = played?.reply
    ? played
    : comparison?.reply
      ? comparison
      : report?.values.find((v) => v.reply)
  const reply = wager?.reply
  const style = personalities[game.bot_personalities?.[reply?.seat]]?.[0]
  return (
    <section className="panel simulation" aria-label="Decision simulation">
      <h3>What if you played differently?</h3>
      <label className="spread">
        Opponent responses
        <select
          aria-label="Call rate vs your bet or raise"
          value={probability}
          disabled={busy}
          onChange={(e) => {
            setProbability(e.target.value)
            setReport(null)
            setError("")
          }}
        >
          <option value="adaptive">Adaptive betting</option>
          {[1, 0.75, 0.5, 0.25, 0].map((p) => (
            <option key={p} value={p}>
              Fixed · {100 * p}% call
            </option>
          ))}
        </select>
      </label>
      <p>
        {adaptive ? (
          <>
            {!game.table_mode
              ? "This older review uses balanced opponents."
              : game.table_mode === "hidden"
                ? "Hidden styles are estimated from prior public play."
                : "Each bot uses its table personality and prior results."}{" "}
            Players can fold, reraise and bet on later streets. Your follow-up moves use a balanced
            style.
          </>
        ) : (
          "Each opponent calls a new wager at the selected rate. After a check or call, players match the price. No further betting."
        )}
      </p>
      {!report && (
        <button className="primary" disabled={busy} onClick={simulate}>
          {busy ? "Simulating…" : "Simulate decision"}
        </button>
      )}
      {error && <p role="alert">{error}</p>}
      {report && (
        <>
          {!game.profiles && (
            <PlayerReads profiles={report.profiles} names={game.names} hero={game.state.hero} />
          )}
          <div className="spread">
            <strong>
              <Term name="Equity">Showdown equity</Term>
            </strong>
            <strong>{pct(report.equity)}</strong>
          </div>
          <small>
            Win {pct(report.win)} · Tie {pct(report.tie)} · Lose {pct(report.loss)}
          </small>
          {report.current_ahead !== null && (
            <div className="spread">
              <Term name="Ahead now" />
              {pct(report.current_ahead)}
            </div>
          )}
          {report.pot_odds !== null && (
            <div className="spread">
              <Term name="Pot odds">Pot odds before extra calls</Term>
              {pct(report.pot_odds)}
            </div>
          )}
          <table>
            <thead>
              <tr>
                <th>Action</th>
                <th>
                  <Term name="EV">EV in chips</Term>
                </th>
              </tr>
            </thead>
            <tbody>
              {report.values.map((v) => (
                <tr key={label(v)} className={v.played ? "played" : ""}>
                  <td>
                    {label(v)}
                    {v.played && " · You"}
                  </td>
                  <td>{chips(v.ev_chips)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {report.paths > 0 && (
            <>
              {reply && (
                <div className="replyReview">
                  <strong>
                    {game.names[reply.seat]}
                    {style && " · " + style}
                  </strong>
                  <p>
                    Facing {label(wager)} · {pct(reply.fold)} fold · {pct(reply.call)} call ·{" "}
                    {pct(reply.raise_to)} raise
                  </p>
                </div>
              )}
              {played.action !== "fold" && (
                <p>
                  After your move, opponents raised on this street in {pct(played.raise_rate)} of
                  simulations and bet on a later street in {pct(played.later_bet_rate)}.
                </p>
              )}
            </>
          )}
          <p>
            {played.gap_chips < 0.005
              ? "Your move tied for or had the highest estimated value in this scenario."
              : played.gap_chips < 2 * played.gap_mc_se_chips
                ? "The estimated gap is small relative to simulation noise. There is no clear advantage over your move."
                : label(comparison) +
                  " was worth an estimated " +
                  fmt(+played.gap_chips.toFixed(2)) +
                  " more chips than your move in this scenario."}
          </p>
          <small>
            Equity · {report.method === "exact" ? "Exact enumeration" : "Monte Carlo"} ·{" "}
            {fmt(report.deals)} deals
            {report.method === "monte_carlo" && " · Equity SE " + pct(report.equity_mc_se)}
            {report.paths > 0 && " · " + fmt(report.paths) + " betting simulations per move"}
            {(report.paths > 0 || report.method === "monte_carlo") &&
              " · Gap SE " + fmt(+played.gap_mc_se_chips.toFixed(2)) + " chips"}
          </small>
          <p>
            Equity splits ties against all live opponents. EV includes side pots and refunds. These
            estimates depend on your assumptions and can overvalue large bets.
          </p>
        </>
      )}
    </section>
  )
}
