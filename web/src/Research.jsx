import React, { useEffect, useState } from "react"
import { PageHeader } from "./PageHeader"
import { FlaskConical } from "lucide-react"
import { ResearchGuide } from "./ResearchGuide"
import { fmt, pct, request } from "./hands"

const name = (s) =>
  s === "LR_M1"
    ? "Logistic M1"
    : s.startsWith("XGB")
      ? "XGBoost"
      : s === "recalibrated"
        ? "Recalibrated"
        : "GRU"
function Calibration({ bins }) {
  const [hover, setHover] = useState(null)
  return (
    <section className="panel report">
      <h2>Probability calibration</h2>
      <p>Predicted probability vs. observed frequency</p>
      <svg viewBox="0 0 430 256" role="img" aria-label="Calibration plot">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path
              d={"M45 " + (220 - 205 * v) + "H408 M" + (45 + 363 * v) + " 15V220"}
              stroke="#263244"
              fill="none"
            />
            <text textAnchor="end" x={37} y={224 - v * 205}>
              {v * 100}%
            </text>
            <text x={45 + 363 * v} y={242} textAnchor="middle">
              {v * 100}%
            </text>
          </g>
        ))}
        <path d="M45 220L408 15" stroke="#78899e" strokeDasharray="5 5" />
        <polyline
          fill="none"
          stroke="var(--mint)"
          strokeWidth={2}
          points={bins.map((v) => [45 + v.predicted * 363, 220 - v.observed * 205].join(",")).join(" ")}
        />
        {bins.map((b) => (
          <circle
            key={b.bin}
            cx={45 + b.predicted * 363}
            cy={220 - b.observed * 205}
            r={hover === b ? 7 : 5}
            fill="var(--mint)"
            stroke="#101927"
            strokeWidth="2"
            tabIndex={0}
            onPointerEnter={() => setHover(b)}
            onFocus={() => setHover(b)}
            onPointerLeave={() => setHover(null)}
            onBlur={() => setHover(null)}
          />
        ))}
      </svg>
      <p aria-live="polite">
        {hover
          ? fmt(hover.n) +
            " cases · " +
            pct(hover.predicted) +
            " predicted · " +
            pct(hover.observed) +
            " observed"
          : "Select a point to inspect the bin. The dashed line marks perfect calibration."}
      </p>
    </section>
  )
}
function Validation({ data, target }) {
  const [model, setModel] = useState("GRU")
  const scores = data.scores.filter((d) => d.target === target),
    chosen = scores.find((d) => d.model === model)
  const gains = data.gains.find(
    (d) => d.target === target && d.metric === "log_loss" && d.control.startsWith("XGB"),
  )
  return (
    <>
      <div className="stats">
        {[
          ["Decisions", fmt(chosen.n)],
          ["ROC AUC", chosen.auc.toFixed(4)],
          ["Log loss", chosen.log_loss.toFixed(4)],
          ["Brier score", chosen.brier.toFixed(4)],
        ].map(([k, v]) => (
          <div className="panel" key={k}>
            <small>{k}</small>
            <strong>{v}</strong>
            {name(model)}
          </div>
        ))}
      </div>
      <div className="reports">
        <section className="panel report">
          <h2>Model comparison</h2>
          <p>Out-of-fold scores · {target === "target_bet" ? "Opponent bets" : "Hero ahead"}</p>
          <div className="modelGrid">
            <b>Model</b>
            <b>AUC ↑</b>
            <b>Loss ↓</b>
            <b>Brier ↓</b>
          </div>
          {scores.map((d) => (
            <button
              key={d.model}
              className={"modelGrid " + (model === d.model ? "active" : "")}
              aria-pressed={model === d.model}
              onClick={() => setModel(d.model)}
            >
              <strong>{name(d.model)}</strong>
              {[d.auc, d.log_loss, d.brier].map((v, i) => (
                <span key={i}>{v.toFixed(4)}</span>
              ))}
            </button>
          ))}
          <p className="finding">
            GRU log loss reduction against depth {gains.control[3]} XGBoost{" "}
            <b>{gains.gain.toFixed(4)}</b>. The paired 95% interval is {gains.low.toFixed(4)} to{" "}
            {gains.high.toFixed(4)}.{" "}
            {gains.low < 0 ? "The gain remains uncertain." : "All values in the interval favor the GRU."}
          </p>
        </section>
        <Calibration
          key={target + model}
          bins={data.calibration.filter((d) => d.target === target && d.model === model)}
        />
      </div>
    </>
  )
}
function Strategy({ data }) {
  const [defender, setDefender] = useState("Middle")
  const scores = data.strategy.filter((r) => r.defender === defender && !r.strategy.includes(" minus "))
  return (
    <>
      <div className="switcher">
        {["Loose", "Middle", "Tight"].map((n) => (
          <button key={n} className={defender === n ? "active" : ""} onClick={() => setDefender(n)}>
            {n} defender
          </button>
        ))}
      </div>
      <div className="reports">
        <section className="panel report">
          <h2>River strategy value</h2>
          <p>Difference from checking in BB per decision · 1,313 heads-up rivers</p>
          {scores.map((r) => (
            <div className="bars" key={r.strategy}>
              <div className="spread">
                <strong>{r.strategy}</strong>
                <span>{r.delta_bb.toFixed(2)} BB</span>
              </div>
              <div className="diverging">
                <i
                  style={{
                    left: 50 + Math.min(0, r.delta_bb) * 12 + "%",
                    width: Math.abs(r.delta_bb) * 12 + "%",
                    background: r.delta_bb < 0 ? "#f59184" : "var(--mint)",
                  }}
                />
              </div>
              <small>
                Paired 95% interval {r.delta_bb_low.toFixed(2)} to {r.delta_bb_high.toFixed(2)} · Regret{" "}
                {r.regret_bb.toFixed(2)} BB
              </small>
            </div>
          ))}
          <p>
            Synthetic defenders only. Just one of 408 unrestricted all-ins met the data screen. These
            results cannot establish a real win rate.
          </p>
        </section>
        <section className="panel report">
          <h2>Next-action prediction</h2>
          <p>
            Log loss reduction vs. historical frequencies. Positive values favor the public response
            model.
          </p>
          {data.response
            .filter(
              (d) =>
                d.metric === "log_loss" &&
                [
                  "All decisions",
                  "Heads-up postflop",
                  "Multiway postflop",
                  "Multiway facing bet",
                  "Multiway facing raise",
                ].includes(d.group),
            )
            .map((d) => (
              <div className="bars" key={d.group}>
                <div className="spread">
                  <strong>{d.group}</strong>
                  <span>{d.gain.toFixed(4)}</span>
                </div>
                <div className="diverging">
                  <i
                    style={{
                      left: 50 + Math.min(0, d.gain) * 500 + "%",
                      width: Math.abs(d.gain) * 500 + "%",
                      background: d.gain < 0 ? "#f59184" : "var(--mint)",
                    }}
                  />
                </div>
                <small>
                  {fmt(d.decisions)} decisions · 95% interval {d.low.toFixed(4)} to {d.high.toFixed(4)}
                </small>
              </div>
            ))}
          <p>
            Adding wager size reduced log loss by{" "}
            {data.sizing
              .find(
                (d) =>
                  d.control_model === "Without size" && d.group === "All" && d.metric === "log_loss",
              )
              .gain.toFixed(4)}{" "}
            across 6,739 responses. Multiway raises remain sparsely observed.
          </p>
        </section>
      </div>
    </>
  )
}
export function Research() {
  const [data, setData] = useState(null),
    [tab, setTab] = useState(false),
    [error, setError] = useState("")
  useEffect(() => {
    request("/v1/research")
      .then(setData)
      .catch((e) => setError(e.message))
  }, [])
  return (
    <main className="research">
      <PageHeader title={tab ? "Strategy simulation" : "Research notebook"}>
        <button className="secondary" onClick={() => setTab(!tab)}>
          <FlaskConical />
          {tab ? "Research notebook" : "Strategy simulation"}
        </button>
      </PageHeader>
      <div className="pageContent">
        {tab && <p>Development results · 57 recording families · Synthetic river decisions</p>}
        {error ? (
          <p role="alert">{error}</p>
        ) : !data ? (
          <p role="status">Loading results…</p>
        ) : tab ? (
          <Strategy data={data} />
        ) : (
          <ResearchGuide data={data}>
            {(target) => <Validation key={target} target={target} data={data} />}
          </ResearchGuide>
        )}
      </div>
    </main>
  )
}
