import React, { useState } from "react"
import { PlayerReads } from "./PlayerReads"
import { PageHeader } from "./PageHeader"
import { Term } from "./Glossary"
import { Card } from "./Table"
import { personalities, tableModes } from "./opponents"
import { Blinds } from "./Review"
import { fmt, pct, pretty, seats } from "./hands"

export function PracticeHeader({ small, big, number, mode, children }) {
  return (
    <PageHeader
      title={number ? "Live 6-max table" : "Set up your table"}
      details={
        <span>
          <Term name="NL">NL Hold’em</Term> · {fmt(+small)} / {fmt(+big)} ·{" "}
          <span>{number ? "Hand #" + number : "6-max"}</span>
          {mode && " · " + tableModes[mode][0]}
        </span>
      }
    >
      {children}
    </PageHeader>
  )
}

function Responses({ move, game }) {
  const r = move.reply
  return (
    <section>
      <div className="spread">
        <h3>Opponent response</h3>
        <span className="modelTag">
          {personalities[game.bot_personalities?.[r.seat]]?.[0] ?? "Bot model"}
        </span>
      </div>
      <p>
        {game.names[r.seat]} facing your {move.action} {move.action === "raise" ? "to " : ""}
        {fmt(move.to)}
      </p>
      {[
        [r.call, "Call"],
        [r.raise_to, "Raise"],
        [r.fold, "Fold"],
      ].map(([n, label]) => (
        <div key={label} className="forecast">
          <span>{label}</span>
          <div>
            <i style={{ width: pct(n) }} />
          </div>
          <span>{pct(n)}</span>
        </div>
      ))}
    </section>
  )
}

export function Insights({ game, report, retry }) {
  const [size, setSize] = useState(null)
  const s = game.state
  const me = s.players.find((p) => p.seat === s.hero)
  const best = report?.values?.reduce((a, b) =>
    b.ev_bb > a.ev_bb || (a.ev_bb === b.ev_bb && b.action === "check") ? b : a,
  )
  const selected =
    report?.values?.find((v) => v.to && v.to === size) ?? report?.values?.find((v) => v.reply)
  return (
    <aside className="playInsights">
      {!report ? (
        <section role="status">Estimating equity…</section>
      ) : report.deals ? (
        <>
          <section>
            <div className="spread">
              <h3>
                <Term name="Equity">Hero equity</Term>
              </h3>
              <span className="modelTag">
                <Term name="Sims">
                  {fmt(report.deals)} {report.exact ? "deals · exact" : "sims"}
                </Term>
              </span>
            </div>
            <div className="equityPair">
              <div>
                <b>{report.current_ahead == null ? "—" : pct(report.current_ahead)}</b>
                <small>
                  <Term name="Ahead now" />
                  {s.board.length === 0 ? " · postflop" : ""}
                </small>
              </div>
              <div>
                <b>{pct(report.equity)}</b>
                <small>
                  <Term name="Equity">Showdown equity</Term>
                </small>
              </div>
            </div>
          </section>
          <section>
            <div className="spread">
              <h3>Action values</h3>
              <small>
                <Term name="EV" /> in <Term name="BB" />
              </small>
            </div>
            {!report.values && !report.error && <p role="status">Simulating bets and raises…</p>}
            <div className="playValues">
              {report.values?.map((v) => {
                const Row = v.reply ? "button" : "div"
                const label =
                  pretty(v.action) +
                  (v.to ? " " + fmt(v.to) : v.action === "call" ? " " + fmt(s.to_call) : "")
                return (
                  <Row
                    key={label}
                    className={v === best ? "topEV" : ""}
                    {...(v.reply
                      ? {
                          "aria-label": "Preview response to " + label,
                          "aria-pressed": v === selected,
                          onClick: () => setSize(v.to),
                        }
                      : {})}
                  >
                    {label}
                    {v === best && <em>Best EV</em>}
                    <b>
                      {v.ev_bb > 0 ? "+" : ""}
                      {v.ev_bb.toFixed(2)} BB
                    </b>
                  </Row>
                )
              })}
            </div>
          </section>
          {selected && <Responses move={selected} game={game} />}
          <PlayerReads profiles={game.profiles} names={game.names} hero={s.hero} />
          {report.values && (
            <div className="assumptions">
              {game.table_mode === "hidden" && (
                <p>Forecasts use public actions without the hidden styles.</p>
              )}
              {selected && <p>Select a wager above to compare bot responses.</p>}
              <p>
                {report.paths ? (
                  <>
                    {fmt(report.paths)} simulated hands per move. Bots can reraise and bet on later
                    streets. Your later decisions use a balanced style.
                  </>
                ) : (
                  "This server uses simplified betting."
                )}
              </p>
            </div>
          )}
        </>
      ) : null}
      {report?.error && (
        <section>
          <p role="alert">{report.error}</p>
          <button className="secondary" onClick={retry}>
            Retry analysis
          </button>
        </section>
      )}
      <section className="mySeat">
        <div className="inline">
          {s.hero_cards.map((c) => (
            <Card key={c} code={c} small />
          ))}
          <strong>
            {game.names[s.hero]} · Seat {seats.indexOf(s.hero) + 1} · {me.position}
          </strong>
        </div>
        <Blinds game={game} />
      </section>
    </aside>
  )
}
