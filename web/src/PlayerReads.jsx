import React from "react"
import { seats } from "./hands"

const rate = (v) => (v == null ? "—" : Math.round(v * 100) + "%")
const bb = (v) => (v == null ? "—" : (v > 0 ? "+" : "") + Number(v.toFixed(2)))

export function PlayerReads({ profiles, names, hero }) {
  if (!profiles?.[hero]) return null
  const n = profiles[hero].hands
  return (
    <details className="playerReads">
      <summary>
        Table history · {n} prior {n === 1 ? "hand" : "hands"}
      </summary>
      {n === 0 ? (
        <p>Play a full hand to start tracking tendencies. Each new table starts fresh.</p>
      ) : (
        <>
          <div className="readScroll">
            <table>
              <thead>
                <tr>
                  <th>Player</th>
                  <th>VPIP</th>
                  <th>PFR</th>
                  <th>Agg.</th>
                  <th>Fold</th>
                  <th>Last BB</th>
                  <th>Net BB</th>
                </tr>
              </thead>
              <tbody>
                {seats.map((seat) => {
                  const p = profiles[seat]
                  return (
                    <tr key={seat} className={seat === hero ? "readHero" : ""}>
                      <th scope="row">{names[seat]}</th>
                      <td>{rate(p.vpip)}</td>
                      <td>{rate(p.pfr)}</td>
                      <td>{rate(p.aggression)}</td>
                      <td>{rate(p.fold_rate)}</td>
                      <td>{bb(p.last_bb)}</td>
                      <td>{bb(p.net_bb)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p>
            VPIP counts voluntary preflop entries. PFR counts hands raised preflop. Agg. counts bets and
            raises among postflop actions. Fold counts folds when facing a price. A dash means no
            observations.
          </p>
          <p>
            Bots react to your folds and aggression. Recent wins and losses can change their play
            temporarily. Small samples carry less weight.
          </p>
        </>
      )}
    </details>
  )
}
