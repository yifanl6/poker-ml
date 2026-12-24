import { Term } from "./Glossary"
import React, { useEffect, useRef, useState } from "react"
import { fmt, pct, pretty, request } from "./hands"

const chips = (n) => (n > 0 ? "+" : "") + fmt(Number(n.toFixed(2)))
const label = (move) => pretty(move.action) + (move.to ? " to " + fmt(move.to) : "")

export function DecisionSimulation({ endpoint, handNumber, cursor }) {
  const [probability, setProbability] = useState(1)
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
          call_probability: probability,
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
  return (
    <section className="panel simulation" aria-label="Decision simulation">
      <h3>What if you played differently?</h3>
      <label className="spread">
        Call rate vs your bet or raise
        <select
          value={probability}
          disabled={busy}
          onChange={(e) => {
            setProbability(+e.target.value)
            setReport(null)
            setError("")
          }}
        >
          {[1, 0.75, 0.5, 0.25, 0].map((p) => (
            <option key={p} value={p}>
              {100 * p}%
            </option>
          ))}
        </select>
      </label>
      <p>
        Each bot starts with equally likely card combinations. A model trained on practice bots updates
        those odds from earlier actions. Calls against your wager use the fixed rate above. After a check
        or call, everyone matches the price up to their stack. No further betting.
      </p>
      {!report && (
        <button className="primary" disabled={busy} onClick={simulate}>
          {busy ? "Simulating…" : "Simulate decision"}
        </button>
      )}
      {error && <p role="alert">{error}</p>}
      {report && (
        <>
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
          <p>
            {played.gap_chips < 0.005
              ? "Your move tied for or had the highest estimated value in this scenario."
              : label(report.values[report.best_index]) +
                " was worth an estimated " +
                fmt(+played.gap_chips.toFixed(2)) +
                " more chips than your move in this scenario."}
          </p>
          <small>
            {report.method === "exact" ? "Exact enumeration" : "Monte Carlo"} · {fmt(report.deals)} deals
            {report.method === "monte_carlo" &&
              " · Equity SE " +
                pct(report.equity_mc_se) +
                " · Gap SE " +
                fmt(+played.gap_mc_se_chips.toFixed(2)) +
                " chips"}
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
