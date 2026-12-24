import { Term } from "./Glossary"
import React, { useEffect, useState } from "react"
import { ArrowUpRight, BookOpen } from "lucide-react"
import { examples, fmt, pct } from "./hands"
import { Card } from "./Table"
import "./research.css"

const chapters = [
  ["questions", "Two predictions"],
  ["logistic", "Logistic regression"],
  ["trees", "XGBoost"],
  ["pytorch", "PyTorch & sequences"],
  ["tuning", "GRU optimization"],
  ["validation", "Final comparison"],
]
const features = ["Table context", "Player tendencies", "Recent results", "Behavior changes"]
const candidates = {
  original: "Original GRU",
  extended: "Longer training",
  hidden8: "8 hidden units",
  hidden32: "32 hidden units",
  dropout10: "10% dropout",
  dropout40: "40% dropout",
  lr_half: "Half learning rate",
}
const fixed = (n) => n.toFixed(4)
const signed = (n) => (n > 0 ? "+" : "") + n.toFixed(5)
const interval = (row) => "95% interval " + signed(row.low) + " to " + signed(row.high)

function Notebook({ file }) {
  return (
    <a
      className="sourceBook"
      href={"https://github.com/yifanl6/poker-ml/blob/main/notebooks/" + file + ".ipynb"}
      target="_blank"
      rel="noreferrer"
    >
      Notebook {file.split("_")[0]}
      <ArrowUpRight size={13} aria-hidden="true" />
    </a>
  )
}

function Chapter({ index, title, files, children }) {
  const [id, name] = chapters[index]
  return (
    <section className="lesson" id={"research/" + id} aria-labelledby={id + "-title"}>
      <div className="lessonMeta">
        <span>
          0{index + 1} / {name}
        </span>
        <div>
          {files.map((file) => (
            <Notebook key={file} file={file} />
          ))}
        </div>
      </div>
      <h2 id={id + "-title"}>{title}</h2>
      {children}
    </section>
  )
}

function ScoreTable({ scores, rows }) {
  return (
    <table className="studyTable">
      <thead>
        <tr>
          <th>Model</th>
          <th>
            <Term name="Log loss" /> ↓
          </th>
          <th>
            <Term name="Brier score">Brier</Term> ↓
          </th>
          <th>
            <Term name="AUC" /> ↑
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([key, label]) => (
          <tr key={key}>
            <th scope="row">{label}</th>
            {["log_loss", "brier", "auc"].map((metric) => (
              <td key={metric}>{fixed(scores[key][metric])}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Questions({ bet, sample }) {
  const hand = examples.find((e) => e.source === "100_0").hand
  const board = hand.actions.filter((a) => a.startsWith("d db ")).flatMap((a) => a.slice(5).match(/../g))
  return (
    <Chapter
      index={0}
      title="What can a bet tell us?"
      files={["02_replay", "03_hand_strength", "06_enhanced_dataset"]}
    >
      <p>
        In the 2019 Pluribus study, a poker AI played 10,000 hands against five professionals at a time.
        We reconstructed those games one action at a time. In this example, you hold ace-four. Only two
        players remain, and both checked the flop and turn. Switch the prediction target to see how a
        single river bet changes the question.
      </p>
      <div className="riverExample">
        <div className="riverDeal">
          <div>
            <small>Your hand</small>
            <div>
              {hand.cards.match(/../g).map((c) => (
                <Card small code={c} key={c} />
              ))}
            </div>
          </div>
          <div>
            <small>River</small>
            <div>
              {board.map((c) => (
                <Card small code={c} key={c} />
              ))}
            </div>
          </div>
        </div>
        <div className="riverQuestion">
          <small>{bet ? "Before the bet · Pot 520" : "Facing a 230 bet · Pot 750"}</small>
          <strong>{bet ? "Will the opponent bet or check?" : "Are you ahead right now?"}</strong>
          <p>
            {bet
              ? "The model sees the checks and the river card. The next action is hidden."
              : "The bet is now visible. We compare the hands on this board to score the prediction. A tie counts as zero."}
          </p>
        </div>
      </div>
      <p>
        {bet
          ? "We collected every heads-up postflop opportunity to open the betting. An opening bet counts as 1 and a check counts as 0."
          : "We paused immediately after a heads-up postflop opening bet. The bettor’s hidden cards determine the label. The model only gets information available to the player facing the bet."}{" "}
        In the development data, {bet ? "the opponent bet" : "hero was strictly ahead"} in{" "}
        <b>{pct(sample.observed)}</b> of {fmt(sample.n)} decisions.
      </p>
      <details className="studyNote">
        <summary>How did we keep future information out?</summary>
        <p>
          Each public action updates the pot, stacks and active seats. We stop before the decision being
          predicted. Historical features use completed hands only, including early folds. We group
          related recordings into families so a family stays together when we split the data.
        </p>
        <p>
          Each of five rounds holds out one group of families. We choose training settings inside the
          other four, refit and predict the held-out group. Pooling those predictions gives each decision
          one out-of-fold score. All comparisons here use 57 development families. The 10 families
          examined earlier in Notebook 07 stay excluded.
        </p>
        <div className="bookRow">
          {["01_exploration", "04_targets", "05_opponent_behavior"].map((f) => (
            <Notebook key={f} file={f} />
          ))}
        </div>
      </details>
      <details className="studyNote">
        <summary>How should I read the scores?</summary>
        <p>
          <b>Log loss</b> penalizes confident mistakes. When a bet happens, predicting a 90% chance costs
          0.105 in log loss. Predicting 10% costs 2.303. We minimize average log loss.
        </p>
        <p>
          <b>Brier score</b> averages the squared distance from the 0 or 1 outcome. Lower is better.{" "}
          <b>ROC AUC</b> measures how often a positive case ranks above a negative one, counting ties as
          half. Higher is better. Good ranking alone cannot tell you whether a 70% forecast happens seven
          times in ten.
        </p>
      </details>
    </Chapter>
  )
}

function SigmoidDemo({ bet }) {
  const [score, setScore] = useState(0)
  const p = 1 / (1 + Math.exp(-score))
  return (
    <details className="studyNote">
      <summary>Try the sigmoid and log loss</summary>
      <p>
        Move the weighted score <b>z</b> in this example. The sigmoid maps it to a probability p = 1 / (1
        + exp(−z)). At zero the model gives both outcomes equal odds.
      </p>
      <label className="scoreDemo">
        Weighted score · {score.toFixed(1)}
        <input
          type="range"
          min="-5"
          max="5"
          step="0.1"
          value={score}
          onChange={(e) => setScore(+e.target.value)}
        />
      </label>
      <div className="lossDemo" aria-live="polite">
        <span>
          {bet ? "Bet probability" : "Probability ahead"}
          <b>{pct(p)}</b>
        </span>
        <span>
          {bet ? "Loss if bet" : "Loss if ahead"}
          <b>{fixed(-Math.log(p))}</b>
        </span>
        <span>
          {bet ? "Loss if check" : "Loss if tied or behind"}
          <b>{fixed(-Math.log1p(-p))}</b>
        </span>
      </div>
      <p>
        During training, the model adjusts its weights to reduce the average loss for the outcomes that
        actually occurred.
      </p>
    </details>
  )
}

function Logistic({ scores, bet, sample }) {
  const [spec, setSpec] = useState(0)
  const explanations = [
    bet
      ? "Hand strength, ties, street, pot, positions, board texture and prior aggression. The size of the next bet is still unknown."
      : "Hand strength, ties, street, pot, positions and the fraction of the pot that the opponent just bet.",
    "Add how often the opponent voluntarily enters a pot or raises preflop, postflop aggression, average bet size and hands observed. Players with little history get estimates pulled toward training averages.",
    "Add the previous result, net chips in big blinds over 10, 20 and 50 hands, volatility and flags for large wins or losses.",
    bet
      ? "Add recent changes in participation, aggression and sizing, profit momentum and interactions with whether the opponent was checked to."
      : "Add bet size relative to the bettor’s usual size, changes in participation and aggression, profit momentum and interactions between bet size, losses and aggression.",
  ]
  return (
    <Chapter
      index={1}
      title="Do past wins and losses help?"
      files={["07_logistic_regression", "08_grouped_validation", "09_two_probabilities"]}
    >
      <p>
        First we count how many legal two-card holdings our hand beats on the visible board. On the river
        above, ace-four beats 404 of 990 possible holdings, ties 57 and loses to 529. With equally likely
        holdings, that gives a 40.8% chance of being strictly ahead. An opponent’s actions can change
        which holdings are plausible.
      </p>
      <p>
        Logistic regression learns a weight for each input. It adds the weighted values to an intercept,
        then uses a sigmoid to turn the total into a probability. We fit each model from scratch with a
        penalty on large weights.
      </p>
      <SigmoidDemo bet={bet} />
      {!bet && (
        <div className="studyCallout">
          <b>Why the baseline changed</b>
          <p>
            Random holdings put hero ahead {pct(scores.baseline.predicted)} of the time on average. The
            recorded rate was {pct(sample.observed)}. Recalibrating strength alone cut log loss from{" "}
            {fixed(scores.baseline.log_loss)} to {fixed(scores.recalibrated.log_loss)}. Adding table
            context with raw strength scored {fixed(scores.M1.log_loss)}. Replacing raw strength with its
            log-odds, log(S / (1 − S)), brought that to {fixed(scores.LR_M1.log_loss)}. We use this last
            version for M1 below.
          </p>
        </div>
      )}
      <p>Each row adds a feature group to the previous one. Select a row to see what changed.</p>
      <div className="specList">
        {features.map((label, i) => {
          const loss = scores["LR_M" + (i + 1)].log_loss
          return (
            <button key={label} aria-pressed={spec === i} onClick={() => setSpec(i)}>
              <b>M{i + 1}</b>
              <span>
                {i > 0 ? "+ " : ""}
                {label}
              </span>
              <span>
                {loss.toFixed(5)} <small>loss</small>
              </span>
            </button>
          )
        })}
        <p aria-live="polite">
          <b>M{spec + 1}</b> · {explanations[spec]}
        </p>
      </div>
      <p>
        <b>M1 had the lowest log loss.</b> The added history did little for this question. Perhaps it
        only matters in certain situations, like a large pot after a loss. Trees let us explore those
        combinations.
      </p>
    </Chapter>
  )
}

function Trees({ scores, bet }) {
  const [cell, choose] = useState([bet ? 4 : 3, 1])
  const [depth, spec] = cell
  const values = Object.entries(scores)
    .filter(([key]) => key.startsWith("XGB"))
    .map(([, v]) => v.log_loss)
  const lo = Math.min(...values),
    hi = Math.max(...values)
  const selected = scores["XGB" + depth + "_M" + spec]
  const gain = scores["LR_M" + spec].log_loss - selected.log_loss
  return (
    <Chapter index={2} title="How deep should a tree grow?" files={["09_xgboost"]}>
      <p>
        XGBoost adds small decision trees one at a time. Each new tree tries to correct errors left by
        earlier trees. A depth-one tree can split on a single feature. A second split can make the effect
        of position depend on pot size.
      </p>
      <div className="studyFigure">
        <div className="figureTitle">
          <h3>Log loss by depth and feature set</h3>
          <small>Lower is better</small>
        </div>
        <div className="depthGrid">
          <span>Depth</span>
          {features.map((f, i) => (
            <span key={f} title={f}>
              M{i + 1}
            </span>
          ))}
          {[1, 2, 3, 4].map((d) => (
            <React.Fragment key={d}>
              <b>{d}</b>
              {[1, 2, 3, 4].map((m) => {
                const loss = scores["XGB" + d + "_M" + m].log_loss
                return (
                  <button
                    key={m}
                    style={{
                      backgroundColor:
                        "rgba(75,225,177," + (0.05 + (0.34 * (hi - loss)) / (hi - lo)) + ")",
                    }}
                    aria-label={"Depth " + d + ", M" + m + ", log loss " + fixed(loss)}
                    aria-pressed={depth === d && spec === m}
                    onClick={() => choose([d, m])}
                  >
                    {fixed(loss)}
                  </button>
                )
              })}
            </React.Fragment>
          ))}
        </div>
        <p aria-live="polite">
          <b>
            Depth {depth} · M{spec}
          </b>{" "}
          · AUC {fixed(selected.auc)} · Brier {fixed(selected.brier)}. Log loss was{" "}
          {fixed(Math.abs(gain))} {gain >= 0 ? "lower" : "higher"} than logistic M{spec}.
        </p>
      </div>
      <p>
        {bet
          ? "Depth two produced the largest drop in M1 loss. Further splits still helped, with depth four scoring best."
          : "Depth three with M1 scored best. A fourth split increased loss slightly."}{" "}
        The winning depth is an exploratory choice made on development results.
      </p>
      <details className="studyNote">
        <summary>How did early stopping work?</summary>
        <p>
          We tried up to 600 rounds at a learning rate of 0.05. Inside each training split, three grouped
          validation runs stopped after 30 rounds without improvement. The median of their best rounds
          set the length of the outer refit.
        </p>
      </details>
    </Chapter>
  )
}

function Sequences({ guide, bet }) {
  const { scores, order } = guide
  return (
    <Chapter
      index={3}
      title="Does the order of play matter?"
      files={["10_sequence_engineering", "11_pytorch_training", "12_sequence_analysis"]}
    >
      <p>
        A snapshot tells us the current pot. It can hide how the chips got there. In PyTorch we compared
        a feedforward network (MLP) trained on M1 with a gated recurrent unit (GRU) that also reads
        earlier events in this hand.
      </p>
      <div className="actionTape" aria-label="Public events leading to the prediction">
        {[
          "Flop",
          "Check",
          "Check",
          "Turn",
          "Check",
          "Check",
          "River",
          ...(bet ? [] : ["Bet 230"]),
          "Predict",
        ].map((v, i) => (
          <span key={i}>{v}</span>
        ))}
      </div>
      <p>
        Each event carries 19 numbers describing action, player role, street, betting amounts and active
        players. The GRU updates a 16-number memory after each event. We combine its last real state with
        the snapshot and average probabilities from three independent training runs.
      </p>
      <ScoreTable
        scores={scores}
        rows={[
          ["MLP", "Snapshot MLP"],
          ["shuffled", "Shuffled GRU"],
          ["GRU", "Ordered GRU"],
        ]}
      />
      <p>
        We trained a second GRU with events shuffled within each decision. It still sees street and pot
        information, so it can recover some chronology. Keeping the original order reduced log loss by{" "}
        <b>{order.gain.toFixed(5)}</b> ({interval(order)}).
      </p>
      <p>
        Comparing these two GRUs isolates the benefit of preserving order more closely than comparing a
        GRU with a tree. The next question is whether a different training setup can improve the same
        network.
      </p>
    </Chapter>
  )
}

function LearningCurve({ fold }) {
  const { train, validation, best } = fold
  const [epoch, setEpoch] = useState(best)
  const low = Math.floor(Math.min(...train, ...validation) * 100) / 100
  const high = Math.ceil(Math.max(...train, ...validation) * 100) / 100
  const x = (i) => 45 + (i * 420) / (train.length - 1)
  const y = (v) => 172 - (150 * (v - low)) / (high - low)
  return (
    <div className="learningCurve">
      <div className="figureTitle">
        <h3>Loss per epoch</h3>
        <small>Seed 42 · {candidates[fold.selected]}</small>
      </div>
      <svg
        role="img"
        aria-label={
          "Training and inner validation log loss for fold " +
          fold.fold +
          ". Lowest validation loss at epoch " +
          best
        }
        viewBox="0 0 480 193"
      >
        {[low, (low + high) / 2, high].map((v) => (
          <g key={v}>
            <path d={"M45 " + y(v) + "H465"} stroke="#344254" />
            <text x="36" y={y(v) + 4} textAnchor="end">
              {v.toFixed(3)}
            </text>
          </g>
        ))}
        <path d={"M" + x(best - 1) + " 12V172"} stroke="#9cacc1" strokeDasharray="3 4" />
        <path d={"M" + x(epoch - 1) + " 12V172"} stroke="#bfcde4" opacity=".6" />
        {[train, validation].map((a, j) => (
          <g key={j} stroke={j ? "var(--mint)" : "#b9b6ff"}>
            <polyline
              points={a.map((v, i) => x(i) + "," + y(v)).join(" ")}
              strokeWidth="2"
              fill="none"
            />
            <circle cx={x(epoch - 1)} cy={y(a[epoch - 1])} r="4" fill="#101927" strokeWidth="2" />
          </g>
        ))}
        <text x="45" y="189">
          1
        </text>
        <text x="255" y="189" textAnchor="middle">
          Epoch
        </text>
        <text x="465" y="189" textAnchor="end">
          {train.length}
        </text>
      </svg>
      <input
        type="range"
        min={1}
        max={train.length}
        value={epoch}
        aria-label="Inspect epoch"
        onChange={(e) => setEpoch(+e.target.value)}
      />
      <div className="curveReadout">
        <b>Epoch {epoch}</b>
        <span>Train {fixed(train[epoch - 1])}</span>
        <span>Validation {fixed(validation[epoch - 1])}</span>
      </div>
      <p>
        Validation loss reached its minimum at epoch <b>{best}</b>. This run ended at epoch{" "}
        {train.length}. The refit used {best} epochs.
      </p>
    </div>
  )
}

function Optimization({ guide, bet }) {
  const [index, select] = useState(3)
  const { tuning, folds, scores } = guide
  const fold = folds[index]
  return (
    <Chapter
      index={4}
      title="When should training stop?"
      files={["13_probability_audit", "13b_gru_optimization"]}
    >
      <p>
        One epoch is a pass through the training examples. The network can keep fitting those hands
        better even after its predictions on unseen families start getting worse. We tracked validation
        loss to decide when to stop.
      </p>
      <p>
        The original GRU ran for up to 50 epochs with a patience of seven. We tried a longer schedule of
        100 epochs with patience ten and a smaller memory.{" "}
        {bet
          ? "For betting we also tried a larger memory, two dropout rates and a slower learning rate. "
          : ""}
        We only switched if the best candidate reduced mean inner validation loss by at least 0.001
        across seeds 42, 123 and 456.
      </p>
      <div className="studyFigure">
        <div className="foldPicker">
          <strong>Outer fold</strong>
          {folds.map((r, i) => (
            <button
              key={r.fold}
              aria-label={"Inspect fold " + r.fold}
              aria-pressed={i === index}
              onClick={() => select(i)}
            >
              {r.fold}
            </button>
          ))}
        </div>
        <div className="trialGrid">
          <div>
            <h3>Mean inner loss</h3>
            {Object.entries(fold.losses).map(([key, loss]) => (
              <div key={key} className={key === fold.selected ? "trialChosen" : ""}>
                <span>{candidates[key]}</span>
                <b>{loss.toFixed(5)}</b>
              </div>
            ))}
            <p>
              Selected · <b>{candidates[fold.selected]}</b>
            </p>
          </div>
          <LearningCurve key={index} fold={fold} />
        </div>
      </div>
      <p>
        Only fold 4 changed settings. It selected{" "}
        <b>{bet ? "32 hidden units" : "the longer schedule"}</b>. The chart shows one seed for the
        selected configuration. The results below pool all five outer folds.
      </p>
      <ScoreTable
        scores={scores}
        rows={[
          ["GRU", "Original GRU"],
          ["tuned", "Tuned GRU"],
        ]}
      />
      <p>
        Original loss minus tuned loss was <b>{signed(tuning.gain)}</b> ({interval(tuning)}).{" "}
        {bet
          ? "The tuned network ranked observations slightly better but gave slightly worse log loss. The interval includes zero."
          : "The interval favors tuning, but the improvement comes from a single fold. Longer training deserves another test on fresh families."}
      </p>
      <details className="studyNote">
        <summary>Training recipe</summary>
        <p>
          We standardized continuous features using the fitting split. Each network used a 16-unit
          snapshot layer, a 16-unit combined layer and 20% dropout by default. We used AdamW, batches of
          64, learning rate 0.001, weight decay 0.001 and gradient clipping at 1.0. All alternatives used
          the longer training schedule.
        </p>
      </details>
    </Chapter>
  )
}

function Conclusions({ guide, bet, children }) {
  return (
    <Chapter
      index={5}
      title="Which forecasts can we trust?"
      files={["17_final_evaluation", "18_inference"]}
    >
      <p>
        We kept the original current-hand GRU for both tasks. Select a model to see how its probabilities
        compare with observed frequencies. The dashed line represents perfect calibration.
      </p>
      {children}
      <p>
        To estimate uncertainty we resampled whole recording families 5,000 times, comparing the same
        decisions for each model. A positive log loss reduction favors the GRU. An interval spanning zero
        leaves the direction uncertain.
      </p>
      <div className="studyCallout">
        <b>
          {bet ? "Action history helped predict bets." : "The advantage over trees is still uncertain."}
        </b>
        <p>
          {bet
            ? "The GRU improved probability estimates over the tree benchmark. Keeping public events in order explained part of the improvement."
            : "Although the GRU had the lowest log loss among these benchmarks, the paired interval includes zero. The small AUC improvement alone would be a weak reason to replace the tree model."}{" "}
          These are internal results. Independent confirmation requires fresh recording families.
        </p>
      </div>
      <details className="studyNote">
        <summary>What did the follow-up experiments teach us?</summary>
        <p>
          <b>Previous hands.</b> Adding the opponent’s prior hands increased log loss by{" "}
          {(-guide.history.gain).toFixed(5)} (95% interval for the increase {signed(-guide.history.high)}{" "}
          to {signed(-guide.history.low)}).{" "}
          {bet ? "There was no clear gain." : "The extra history hurt performance."} A previous loss
          alone cannot establish tilt.
        </p>
        <p>
          <b>Interpretability.</b>{" "}
          {bet
            ? "Shuffling actor roles disrupted the betting forecast most. Because roles and event patterns are linked, this does not isolate the effect of role alone."
            : "Shuffling mathematical strength disrupted the lead forecast most. The card calculation still matters even with a sequence model."}
        </p>
        <p>
          <b>Calibration.</b> Platt scaling, temperature scaling and isotonic regression failed to
          reliably improve log loss. We kept the original probabilities and packaged three refits per
          task for inference. The dashboard reports held-out forecasts from development.
        </p>
        <div className="bookRow">
          {["14_cross_hand_sequences", "15_model_interpretability", "16_probability_calibration"].map(
            (f) => (
              <Notebook key={f} file={f} />
            ),
          )}
        </div>
      </details>
    </Chapter>
  )
}

export function ResearchGuide({ data, children }) {
  const [target, setTarget] = useState("target_bet")
  const bet = target === "target_bet"
  const guide = data.guide[target]
  const sample = data.scores.find((s) => s.target === target && s.model === "GRU")
  useEffect(() => {
    // The browser may have looked for a chapter before the API finished loading.
    document.getElementById(window.location.hash.slice(1))?.scrollIntoView?.()
  }, [])
  return (
    <div className="researchReader">
      <aside className="readerIndex">
        <div className="readingTargets">
          <small>Prediction target</small>
          {[
            ["target_bet", "Opponent bets"],
            ["target_ahead", "Hero ahead"],
          ].map(([key, label]) => (
            <button key={key} aria-pressed={key === target} onClick={() => setTarget(key)}>
              {label}
            </button>
          ))}
        </div>
        <div className="chapterLinks" role="navigation" aria-label="Research chapters">
          <small>
            <BookOpen size={14} /> In this guide
          </small>
          {chapters.map(([id, title], i) => (
            <a key={id} href={"#research/" + id}>
              <span>0{i + 1}</span>
              {title}
            </a>
          ))}
        </div>
        <p>
          57 development families
          <br />5 grouped folds
          <br />
          10 families excluded
        </p>
      </aside>
      <article className="readerBody">
        <Questions bet={bet} sample={sample} />
        <Logistic scores={guide.scores} bet={bet} sample={sample} />
        <Trees key={target} scores={guide.scores} bet={bet} />
        <Sequences guide={guide} bet={bet} />
        <Optimization key={"tuning" + target} guide={guide} bet={bet} />
        <Conclusions guide={guide} bet={bet}>
          {children(target)}
        </Conclusions>
      </article>
    </div>
  )
}
