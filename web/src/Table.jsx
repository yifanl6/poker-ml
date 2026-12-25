import React from "react"
import { Term } from "./Glossary"
import { personalities } from "./opponents"
import { fmt, seats, suits, nameOf, pretty } from "./hands"

export function Card({ code, small = false }) {
  if (!code) return <div className="card empty" />
  const [rank, suit] = code
  return (
    <span
      className={"card " + (small ? "mini " : "") + ("hd".includes(suit) ? "red" : "")}
      aria-label={code}
    >
      <b>{rank === "T" ? "10" : rank}</b>
      <span>{suits[suit]}</span>
    </span>
  )
}
export function CardPicker({ used = [], count = 2, selected, setSelected }) {
  return (
    <div className="deck">
      {Object.keys(suits).flatMap((s) =>
        "AKQJT98765432".split("").map((r) => {
          const card = r + s,
            on = selected.includes(card)
          return (
            <button
              type="button"
              key={card}
              aria-label={card}
              aria-pressed={on}
              disabled={used.includes(card) || (!on && selected.length >= count)}
              onClick={() => setSelected(on ? selected.filter((c) => c !== card) : [...selected, card])}
            >
              <Card code={card} small />
            </button>
          )
        }),
      )}
    </div>
  )
}

export function Chip({ color = "#ffc568", size = 16 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="11" fill={color} />
      <circle
        cx="12"
        cy="12"
        r="9.3"
        stroke="#142233"
        strokeWidth="3.4"
        strokeDasharray="3.65 3.65"
        fill="none"
      />
      <circle cx="12" cy="12" r="6.6" stroke="#142233" strokeWidth="1.6" fill="none" />
    </svg>
  )
}
function Stack() {
  return (
    <svg viewBox="0 0 42 30" width="35" height="26" aria-hidden="true">
      {["#ef6555", "#edb646", "#46a3ef"].map((color, i) =>
        Array.from({ length: [4, 6, 3][i] }, (_, j) => (
          <g key={j} transform={"translate(" + (10 + i * 11) + " " + (21 + i * 2 - j * 3) + ")"}>
            <ellipse cy="2.4" rx="9.2" ry="4" fill="#101624" opacity=".7" />
            <path d="M-9 0v2 A9 4 0 0 0 9 2V0" fill={color} />
            <path d="M-6 2v3M1 3v3M7 1v3" stroke="#f4f4ee" strokeWidth="2.3" />
            <ellipse rx="9" ry="4.1" fill={color} stroke="#0005" strokeWidth=".5" />
            <ellipse rx="6.6" ry="3" fill="none" stroke="white" strokeDasharray="2.8 3" />
          </g>
        )),
      )}
    </svg>
  )
}
export function Portrait({ id }) {
  const bg = ["#d87e95", "#758cc2", "#b29fe7", "#67afda", "#ddb379", "#54d9b0"][id]
  const skin = ["#e2a271", "#b5754d", "#dfa776", "#f2bb87", "#efc298", "#dda072"][id]
  const hair = ["#652e28", "#34262b", "#383852", "#212637", "#e0ac58", "#212c3c"][id]
  return (
    <svg viewBox="0 0 60 60" className="avatar" aria-hidden="true">
      <rect width="60" height="60" fill={bg} />
      <path d="M3 65 Q6 45 26 45H34Q54 45 57 65" fill={id === 5 ? "#283948" : "#26324b"} />
      <path d="M22 38v9q8 10 16 0v-9" fill={skin} />
      <path d="M21 43Q30 51 38 43V38H21Z" fill="#59251b" opacity=".36" />
      <g fill={skin}>
        <ellipse cx="15" cy="30" rx="4" ry="5" />
        <ellipse cx="45" cy="30" rx="4" ry="5" />
        <path d="M14 25Q14 8 30 8T46 25L43 37Q30 55 17 37Z" />
      </g>
      {id === 5 ? (
        <>
          <path fill={hair} d="M13 29L11 18Q13 5 29 4Q46 3 49 17L46 30L42 19H17Z" />
          <path d="M12 17Q26 13 46 16L56 21Q37 24 12 20Z" fill="#354654" />
          <text x="25" y="15" fontSize="13" fill="#60edbd">
            ♠
          </text>
        </>
      ) : (
        <path
          d={
            id === 1
              ? "M13 28Q5 21 13 12Q11 6 22 7Q33 -1 38 7Q51 6 48 15Q53 22 45 29L41 18Q31 22 17 18Z"
              : "M14 30Q5 20 14 14L10 8L22 9Q42 -2 44 12Q52 16 46 30L39 17Q31 24 19 21Z"
          }
          fill={hair}
        />
      )}
      {id === 1 || id === 3 ? (
        <path fill={hair} d="M15 30L22 38L30 35L38 38L45 30L42 41Q30 55 18 41Z" />
      ) : null}
      {id === 3 || id === 5 || id === 0 ? (
        <g fill="#142030">
          <path d="M13 24L28 25Q30 35 21 34Q16 34 15 27ZM47 24L32 25Q30 35 39 34Q44 34 45 27Z" />
          <path stroke="#142030" strokeWidth="2" d="M26 27h9" />
          <path stroke="#9fd7ec" d="M17 27h7m10 0h7" />
        </g>
      ) : (
        <g fill={hair}>
          <circle cx="23" cy="29" r="1.8" />
          <circle cx="37" cy="29" r="1.8" />
          <path stroke={hair} strokeWidth="2" d="M19 25h7m8 0h7" />
        </g>
      )}
      <path d="M30 30l-1 4h3" fill="none" stroke="#87462a" />
      <path d="M26 38q4 3 8 0" stroke="#502622" strokeWidth="1.5" fill="#fff" strokeLinecap="round" />
      <path d="M17 46L28 61M43 46L32 61" fill="none" stroke="#fff" opacity=".35" strokeWidth="2" />
    </svg>
  )
}
export function HoleCards({ cards }) {
  return (
    <span className={"hole " + (cards?.length ? "face" : "back")}>
      {[0, 1].map((i) => (cards?.[i] ? <Card key={i} code={cards[i]} /> : <i key={i} />))}
    </span>
  )
}

function Seat({ player: p, state: s, game, spot, choose }) {
  const hero = p.seat === s.hero,
    turn = s.actor === p.seat
  const cards = hero ? s.hero_cards : s.result?.shown[p.seat]?.cards
  const style = personalities[game.bot_personalities?.[p.seat]]
  const hidden = !hero && game.table_mode === "hidden"
  const name = nameOf(game, p.seat)
  const blind = p.position === "BB" ? s.big : p.position === "SB" ? s.small : null
  const example =
    blind > 0 && s.big > s.small
      ? "At this table, " + p.position + " is " + fmt(blind) + (blind === 1 ? " chip." : " chips.")
      : undefined
  const bot = game.names ? seats.filter((seat) => seat !== s.hero).indexOf(p.seat) : spot - 1
  return (
    <div
      className={[
        "seat",
        "spot" + spot,
        turn ? "turn" : "",
        hero ? "hero" : "",
        p.folded ? "folded" : "",
      ].join(" ")}
    >
      {!p.folded && (!choose || hero) && <HoleCards cards={cards} />}
      <div className="badge">
        <Portrait id={hero ? 5 : bot} />
        <div className="identity">
          <strong title={name}>{name}</strong>
          <div>
            <Chip size={13} />
            {fmt(p.stack)}
          </div>
          {(style || hidden) && (
            <small className="botStyle" title={hidden ? undefined : style[1]}>
              {hidden ? "Hidden" : style[0]}
            </small>
          )}
        </div>
        <span className={"position " + p.position}>
          <Term name={p.position} example={example} />
        </span>
        {choose && (
          <button
            type="button"
            className="takeSeat"
            aria-label={"Take seat " + (seats.indexOf(p.seat) + 1)}
            aria-pressed={hero}
            onClick={() => choose(p.seat)}
          />
        )}
      </div>
      {p.folded ? (
        <div className="foldLabel">Folded</div>
      ) : turn ? (
        <div className="turnLabel">{hero ? "Your turn" : "To act"}</div>
      ) : p.all_in ? (
        <div className="turnLabel">
          <Term name="All-in" />
        </div>
      ) : s.result?.awards[seats.indexOf(p.seat)] ? (
        <div className="turnLabel">Paid</div>
      ) : null}
    </div>
  )
}
export function StreetBar({ state, children }) {
  return (
    <div className="streetBar">
      <span>
        <Term name={pretty(state.street)} /> · {state.players.filter((p) => !p.folded).length} active
      </span>
      {children}
    </div>
  )
}

export function TableStage({ label, pot, paid, board, children }) {
  return (
    <div className="stage" aria-label={label}>
      <div className="rail">
        <div className="felt">
          <div className="line" />
        </div>
      </div>
      <div className="centerBoard">
        <div className="pot">
          <Stack /> {paid ? "Paid" : <Term name="Pot" />} <strong>{pot == null ? "—" : fmt(pot)}</strong>
        </div>
        <div className="board">{board}</div>
        <div className="tablePrint">♠ &nbsp; RIVERLENS</div>
      </div>
      {children}
    </div>
  )
}

export function PokerTable({ state: s, game, choose }) {
  const heroIndex = seats.indexOf(s.hero)
  const spotFor = (i) => (game.names ? (i + 1) % 6 : (i - heroIndex + 6) % 6)
  const dealer = s.players.findIndex((p) => p.position === "BTN")
  return (
    <TableStage
      label="Six-seat poker table"
      paid={s.result}
      pot={s.result?.total ?? s.pot}
      board={Array.from({ length: 5 }, (_, i) => (
        <Card key={i} code={s.board[i]} />
      ))}
    >
      {dealer >= 0 && (
        <span
          className="buttonChip feltDealer"
          data-spot={spotFor(dealer)}
          aria-label={"Dealer · " + nameOf(game, s.players[dealer].seat)}
          role="group"
        >
          <Term name="BTN">D</Term>
        </span>
      )}
      {s.players.map((p, i) => {
        const spot = spotFor(i)
        return (
          <React.Fragment key={p.seat}>
            <Seat player={p} state={s} game={game} spot={spot} choose={choose} />
            {p.street_commitment > 0 && (
              <div className={"stake stake" + spot}>
                <Chip color="#ff776d" size={15} />
                {fmt(p.street_commitment)}
              </div>
            )}
            {p.last_action === "check" &&
              !p.folded &&
              s.actor !== p.seat &&
              !p.street_commitment &&
              !s.result &&
              (game.names ||
                game.hand.actions
                  .slice(0, game.cursor)
                  .slice()
                  .reverse()
                  .find((a) => a.startsWith("d ") || a.startsWith(p.seat + " "))
                  ?.startsWith(p.seat)) && <div className={"stake stake" + spot}>Check</div>}
          </React.Fragment>
        )
      })}
    </TableStage>
  )
}
