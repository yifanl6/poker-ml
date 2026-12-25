import React, {
  createContext,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react"
import { createPortal } from "react-dom"
import { BookOpen, ChevronDown, Search } from "lucide-react"
import { Modal } from "./Modal"
import "./glossary.css"

const sections = {
  "Seats and blinds": {
    SB: [
      "Small blind",
      "The player immediately left of the dealer posts the smaller forced bet. When only two players are seated, the dealer posts it.",
      "At a 50 / 100 table, the small blind posts 50 chips.",
    ],
    BB: [
      "Big blind",
      "The seat to the left of the small blind. This player posts the larger forced bet. BB also measures stacks, bets and results in units of that bet.",
      "With blinds of 50 / 100, 1 BB is 100 chips and a stack of 2,000 chips is 20 BB.",
    ],
    UTG: [
      "Under the gun",
      "The first player to act before the flop. At this table, that’s the seat immediately left of the big blind.",
    ],
    HJ: [
      "Hijack",
      "The seat two places to the right of the dealer button. At a full six-player table, the hijack acts second before the flop.",
      "Before the flop, the order is UTG → HJ → CO → BTN → SB → BB.",
    ],
    CO: [
      "Cutoff",
      "The seat immediately to the right of the dealer button. The cutoff acts just before the button when both are still in the hand.",
    ],
    BTN: [
      "Button (dealer)",
      "The D chip marks the dealer position. The button acts last after the flop if still in the hand. It moves one seat clockwise each hand.",
    ],
    Position: [
      "",
      "Where you sit relative to the dealer. Acting later lets you see more of the other players’ decisions before making yours.",
    ],
    Hero: [
      "",
      "The player whose cards and decisions you’re looking at. In Play, that’s you. In Replay, it’s the player whose perspective you’ve selected.",
    ],
    "6-max": [
      "Six-handed table",
      "A table with up to six players. A hand can start with six and finish with fewer as players fold.",
    ],
  },
  "Cards and betting rounds": {
    NL: [
      "No-limit Hold’em",
      "Each player gets two private cards and shares up to five community cards. The best five-card hand wins at showdown. You can bet up to your entire stack when betting is allowed.",
    ],
    "Hole cards": [
      "",
      "Your two private cards. You can use both, one or neither when making your best five-card hand.",
    ],
    Board: ["Community cards", "The face-up cards in the middle of the table that all players can use."],
    Street: ["", "One betting round. The four streets are preflop, flop, turn and river."],
    Preflop: [
      "",
      "The first betting round, after players receive their hole cards and before any community cards appear.",
    ],
    Flop: ["", "The first three community cards and the betting round that follows."],
    Turn: [
      "",
      "The fourth community card and the betting round that follows. One community card remains.",
    ],
    River: [
      "",
      "The fifth and final community card. After river betting ends, the remaining players compare hands.",
    ],
    Showdown: [
      "",
      "Two or more players compare their best five-card hands to decide who wins. Tied winners split the pot.",
    ],
    "Heads-up": ["", "Only two players remain in the hand, even if more players started it."],
    Multiway: ["", "Three or more players are still competing for the pot."],
    Kicker: [
      "",
      "A side card that can break a tie between hands of the same rank.",
      "With a pair of sevens each, an ace kicker beats a queen kicker if it’s the first difference in the best five cards.",
    ],
  },
  "Chips and actions": {
    Pot: [
      "",
      "The chips players have put into the hand. A player who folds leaves their chips in the pot.",
    ],
    Stack: ["", "The chips a player still has available to bet."],
    Fold: ["", "Give up your hand. You pay nothing more and lose your chance to win the pot."],
    Check: [
      "",
      "Pass the action without betting. You stay in the hand. You can check only when there’s nothing to call.",
    ],
    Call: [
      "",
      "Match the current bet, or put in your remaining chips if you have less.",
      "If you’ve put in 100 this round and the bet is 300, calling costs 200 more.",
    ],
    Bet: [
      "",
      "Put in the first wager of a betting round. Other players can fold, call or raise if eligible.",
    ],
    Raise: [
      "",
      "Increase an existing bet. In RiverLens, “raise to” means your total contribution for this round.",
      "If you’ve already put in 100 and raise to 350, you add 250 chips.",
    ],
    "All-in": [
      "",
      "Commit all your remaining chips. You stay eligible for the part of the pot you can match, even if others bet more.",
    ],
    "Side pot": [
      "",
      "A separate pot for chips that an all-in player could not match. Only players who contributed to it and haven’t folded can win it.",
    ],
    Rebuy: [
      "",
      "Get a new stack after running out of chips. In Play, a player who busts returns with their starting stack on the next hand.",
    ],
    Bluff: ["", "A bet or raise intended to make a stronger hand fold."],
  },
  "Reading the analysis": {
    Equity: [
      "Showdown equity",
      "Your estimated share of the pot if the remaining cards are dealt and everyone still in the hand reaches showdown. Split pots count for your share.",
      "If you win 40 out of 100 deals and split another 10 evenly with one opponent, your equity is 45%.",
    ],
    "Ahead now": [
      "Current hand strength",
      "The estimated chance that your hand is strictly stronger than every opponent’s right now. It uses only the board so far and excludes ties.",
      "You can be ahead on the flop and still lose when the turn or river improves someone else’s hand.",
    ],
    "Pot odds": [
      "",
      "Compare what you can win with what it costs to call. With no further betting, the break-even share is the call divided by the pot after your call.",
      "If the pot is 300 and calling costs 100, the odds are 3 to 1. You need 100 ÷ 400 = 25% equity to break even.",
    ],
    EV: [
      "Expected value",
      "The estimated average gain or loss from a decision over many similar hands. It depends on what the simulation assumes opponents will do. Best EV marks the highest ranked estimate among the options considered.",
      "At a 100-chip big blind, +0.5 BB means an average gain of 50 chips from this decision. You can still lose this hand.",
    ],
    Range: [
      "Opponent range",
      "The hands an opponent could hold, with an estimated probability for each. Visible cards rule out impossible combinations. Earlier actions can change the estimates.",
    ],
    "Hand class": [
      "Suited and offsuit",
      "A shorthand for starting hands. The letter s means both cards share a suit, and o means different suits.",
      "AKs is ace-king suited. AKo is ace-king offsuit. QQ is a pair of queens.",
    ],
    Sims: [
      "Monte Carlo simulations",
      "The number of possible deals sampled to estimate a result. An exact calculation considers every legal possibility in the model.",
    ],
    SE: [
      "Standard error",
      "An estimate of how much a simulation result can vary because it uses a sample of possible deals. It does not measure whether the opponent model is correct.",
    ],
    OOF: [
      "Out-of-fold prediction",
      "A prediction made for a hand by a model trained on other groups of hands. It helps measure performance on data the model did not train on.",
    ],
    MLP: [
      "Multilayer perceptron",
      "A neural network that combines a fixed set of inputs, such as pot size and hand strength, to estimate an outcome.",
    ],
    XGBoost: [
      "Extreme gradient boosting",
      "A model that builds decision trees one at a time. Each new tree helps correct errors from earlier trees.",
    ],
    GRU: [
      "Gated recurrent unit",
      "A neural network that reads actions in order. RiverLens uses it to estimate who is ahead or the chance of an opponent betting.",
    ],
    VPIP: [
      "Voluntarily put money in pot",
      "The fraction of hands where someone called or raised before the flop. Posting a forced blind alone doesn’t count.",
    ],
    PFR: [
      "Preflop raise rate",
      "The fraction of hands where someone raised at least once before the flop.",
    ],
    AUC: [
      "Area under the receiver operating characteristic curve",
      "A measure of how well predictions rank positive cases above negative ones. A score of 0.5 means chance-level ranking and 1 means perfect ranking.",
    ],
    Calibration: [
      "",
      "How closely predicted chances match what happens over many examples.",
      "If a well-calibrated model predicts 70% for 100 similar decisions, about 70 should have that outcome.",
    ],
    "Log loss": [
      "",
      "A score that penalizes incorrect probability predictions, especially confident mistakes. Lower scores are better.",
    ],
    "Brier score": [
      "",
      "The average squared difference between a predicted probability and the actual outcome, coded as zero or one. Lower scores are better.",
    ],
  },
}

const entries = Object.assign({}, ...Object.values(sections))
const normalize = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, "")

export const GlossaryContext = createContext(null)

const shortMeaning = {
  SB: "The player left of the dealer posts the smaller forced bet. Heads-up, the dealer posts it.",
  BB: "The player left of the small blind posts the larger forced bet. BB also measures bets and stacks.",
  Equity: "Your expected share of the pot at showdown, including your share of any ties.",
  "Pot odds": "The amount you can win compared with the cost of calling.",
  EV: "How many chips a decision gains or loses on average over repeated hands.",
}

function usePreview(name, enabled = true) {
  const id = useId()
  const [anchor, setAnchor] = useState(null)
  const tip = useRef(null)
  const dismiss = () => setAnchor(null)
  useLayoutEffect(() => {
    if (!anchor) return
    if (!enabled) {
      setAnchor(null)
      return
    }
    const box = tip.current
    const rect = anchor.getBoundingClientRect()
    const below = rect.bottom + 8
    const above = below + box.offsetHeight > window.innerHeight - 8 && rect.top > box.offsetHeight + 16
    box.style.top = (above ? rect.top - box.offsetHeight - 8 : below) + "px"
    box.style.left =
      Math.max(
        8,
        Math.min(
          rect.left + rect.width / 2 - box.offsetWidth / 2,
          window.innerWidth - box.offsetWidth - 8,
        ),
      ) + "px"
    box.dataset.side = above ? "above" : "below"
    const escape = (event) => {
      if (event.key === "Escape") {
        event.preventDefault()
        dismiss()
      }
    }
    window.addEventListener("keydown", escape, true)
    window.addEventListener("scroll", dismiss, true)
    window.addEventListener("resize", dismiss)
    return () => {
      window.removeEventListener("keydown", escape, true)
      window.removeEventListener("scroll", dismiss, true)
      window.removeEventListener("resize", dismiss)
    }
  }, [anchor, enabled, name])

  const trigger = {
    "aria-describedby": anchor ? id : undefined,
    onPointerEnter: (e) => {
      if (enabled && e.pointerType !== "touch") setAnchor(e.currentTarget)
    },
    onPointerLeave: (e) => {
      if (e.relatedTarget instanceof Node && tip.current?.contains(e.relatedTarget)) return
      dismiss()
    },
    onFocus: (e) => {
      if (enabled) setAnchor(e.currentTarget)
    },
    onBlur: dismiss,
    onClick: dismiss,
  }
  // Render outside clipped badges, but keep previews in the top layer of an open dialog.
  const preview =
    anchor &&
    enabled &&
    createPortal(
      <div
        className="termPreview"
        ref={tip}
        id={id}
        role="tooltip"
        onPointerLeave={(e) => {
          if (e.relatedTarget !== anchor) dismiss()
        }}
      >
        <strong>{titleFor(name)}</strong>
        {shortMeaning[name] || entries[name][1].split(/(?<=\.)\s/)[0]}
      </div>,
      anchor.closest("dialog") || document.body,
    )
  return { trigger, preview, dismiss }
}

export function Term({ name, children, example }) {
  const glossary = useContext(GlossaryContext)
  const { trigger, preview, dismiss } = usePreview(name, !glossary?.reading)
  if (!glossary || !entries[name]) return children ?? name
  return (
    <>
      <button
        {...trigger}
        type="button"
        className="term"
        aria-label={"Define " + (typeof children === "string" ? children : name)}
        aria-haspopup="dialog"
        onClick={() => {
          dismiss()
          glossary.define(name, example)
        }}
      >
        {children ?? name}
      </button>
      {preview}
    </>
  )
}

function GlossaryRow({ name, expanded }) {
  const [open, setOpen] = useState(expanded)
  const { trigger, preview } = usePreview(name, !open)
  return (
    <details open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary {...trigger}>
        {titleFor(name)} <ChevronDown aria-hidden="true" />
      </summary>
      {preview}
      <Definition name={name} />
    </details>
  )
}

function Definition({ name, example }) {
  const [, meaning, standardExample] = entries[name]
  const illustration = example || standardExample
  return (
    <div className="definition">
      <p>{meaning}</p>
      {illustration && <p className="termExample">{illustration}</p>}
    </div>
  )
}

function titleFor(name) {
  const [expanded] = entries[name]
  if (name === "Equity") return expanded
  return expanded ? name + " · " + expanded : name
}

export function Glossary({ initial, close }) {
  const [browse, setBrowse] = useState(!initial.name)
  const [query, setQuery] = useState("")
  const input = useRef(null)
  useEffect(() => {
    if (browse) input.current?.focus()
  }, [browse])
  const search = normalize(query)
  const groups = Object.entries(sections)
    .map(([section, terms]) => [
      section,
      Object.keys(terms).filter(
        (name) =>
          normalize(titleFor(name)).includes(search) ||
          (name === "Equity" && "heroequity".includes(search)),
      ),
    ])
    .filter(([, names]) => names.length)

  return (
    <Modal title={browse ? "Poker glossary" : titleFor(initial.name)} close={close}>
      {browse ? (
        <div className="glossary">
          <label className="termSearch">
            <Search aria-hidden="true" />
            <input
              ref={input}
              type="search"
              aria-label="Search poker terms"
              placeholder="Search BB, hijack, equity…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <div className="termList" key={search}>
            {groups.length === 0 && <p role="status">No matches. Try a shorter word or abbreviation.</p>}
            {groups.map(([section, names]) => (
              <section key={section}>
                <h3>{section}</h3>
                {names.map((name) => (
                  <GlossaryRow key={name} name={name} expanded={!!search} />
                ))}
              </section>
            ))}
          </div>
        </div>
      ) : (
        <>
          <Definition {...initial} />
          <button type="button" className="secondary" onClick={() => setBrowse(true)}>
            <BookOpen /> Browse all terms
          </button>
        </>
      )}
    </Modal>
  )
}
