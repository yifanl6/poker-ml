export const tableModes = {
  mixed: [
    "Mixed",
    "Each bot draws independently from all six styles with equal odds. Repeats are possible.",
  ],
  beginner: [
    "Beginner",
    "Practice against tight-passive players and calling stations who rarely raise.",
  ],
  aggressive: [
    "Aggressive",
    "Expect more pressure from tight-aggressive players, loose-aggressive players and maniacs.",
  ],
  hidden: [
    "Hidden",
    "Same equal odds as Mixed. Learn each bot’s style from its actions. Styles stay hidden in review.",
  ],
  custom: ["Custom", "Choose each bot’s style. Assign the same style to as many bots as you like."],
}

export const personalities = {
  tight_aggressive: ["Tight-aggressive", "Plays fewer hands and bets strong hands hard."],
  loose_aggressive: ["Loose-aggressive", "Plays a wider range and raises often."],
  tight_passive: ["Tight-passive", "Folds marginal hands and rarely raises."],
  calling_station: ["Calling station", "Calls with weaker hands and seldom raises."],
  maniac: ["Maniac", "Raises frequently and can bet more than the pot."],
  balanced: ["Balanced", "Mixes calls, raises and folds according to hand strength."],
}
