"""Six-seat continuation engine for sampled deals only.

Use the same price, policy, RNG and payouts as Hand. A branch needs no event
history, display state, deck, or showdown descriptions. src.rollouts.finish
is the executable reference for this fast path.
"""
from random import Random
import eval7

from src.bots import POLICIES, STYLES, adjustments, card_grade
from src.play import payouts
from src.replay import SEATS
from src.strength import DECK


from src._choices cimport policy_action

ctypedef long long Chips

cdef struct Round:
    Chips stacks[6]
    Chips paid[6]
    Chips acted[6]  # -1 means raise rights still open
    Chips pot, increment, high
    int live, pending  # seat masks
    int count, actor, aggressor, street


cdef int following(int mask, int seat) noexcept:
    """First pending seat clockwise after seat. Only called for nonempty masks."""
    while True:
        seat = (seat + 1) % 6
        if mask & (1 << seat):
            return seat


cdef int with_chips(Round *s) noexcept:
    cdef int i, mask = 0
    for i in range(6):
        if s.stacks[i]:
            mask |= 1 << i
    return mask & s.live


cdef void apply(Round *s, object action, Chips total) noexcept:
    cdef int i = s.actor
    cdef Chips cost
    s.pending &= ~(1 << i)
    if action == "fold":
        s.live &= ~(1 << i)
        s.count -= 1
        return
    cost = total - s.paid[i]
    s.stacks[i] -= cost
    s.pot += cost
    s.paid[i] = total
    s.acted[i] = total
    if action == "raise" or action == "bet":
        s.aggressor = i
        s.increment = max(s.increment, total - s.high)
        s.high = total
        s.pending = with_chips(s) & ~(1 << i)


cdef class Betting:
    cdef Round initial
    cdef int hero, button
    cdef Chips big
    cdef object starts, reads, boards, holes, styles
    cdef double grades[6][6]
    cdef int scores[6]

    def __init__(self, table):
        cdef int i
        cdef Round *s = &self.initial
        self.hero, self.button, self.big = table.hero, table.button, table.big
        if not 0 <= self.hero < 6 or table.actor != table.hero or len(table.board) not in (0, 3, 4, 5):
            raise ValueError("Invalid simulation cutoff")
        self.starts = table.start
        s.pot, s.increment, s.actor = table.pot, table.increment, self.hero
        s.high = table.options()["high"]
        s.live = s.pending = 0
        s.aggressor = -1 if table.aggressor is None else table.aggressor
        s.street, s.count = len(table.board), len(table.live)
        self.boards = {s.street: tuple(table.board)}
        self.reads = {}
        for i in range(6):
            s.stacks[i], s.paid[i] = table.stacks[i], table.paid[i]
            s.acted[i] = table.acted_at.get(i, -1)
            if i in table.live:
                s.live |= 1 << i
            if i in table.pending:
                s.pending |= 1 << i
            if table.profiles and i != self.hero:
                own = table.profiles[SEATS[i]]
                hero = table.profiles[SEATS[self.hero]]
                for style in STYLES:
                    self.reads[i, style] = (
                        adjustments(style, own, hero, False),
                        adjustments(style, own, hero, True),
                        adjustments(style, own, dict(hero, hands=0, faced=0), False),
                    )

    def run(self, holes, future, styles, seed, moves):
        """Share sampled holdings and memoize only exposed-street grades across branches."""
        cdef int i, street, base = self.initial.street
        if len(future) != 5 - base or len(holes) != 6:
            raise ValueError("Invalid sampled deal")
        self.holes = [tuple(pair) if pair else None for pair in holes]
        self.styles = [styles.get(seat, "balanced") for seat in SEATS]
        for street in (3, 4, 5):
            if street > base:
                self.boards[street] = self.boards[base] + tuple(future[:street-base])
        for i in range(6):
            self.scores[i] = -1
            for street in range(6):
                self.grades[i][street] = -1
        return [None if move[0] == "fold" else self.finish(move, Random(seed)) for move in moves]

    cdef object decide(self, Round *s, object rng, Chips call, bint other):
        cdef int i = s.actor, j, opponents = s.count - 1
        cdef Chips limit = s.stacks[i] + s.paid[i], pending = 0
        cdef Chips target = s.paid[i] + call
        cdef bint raised = s.aggressor != -1
        cdef bint reopen = s.acted[i] < 0 or s.high - s.acted[i] >= s.increment
        cdef double grade = self.grades[i][s.street]
        if grade < 0:
            grade = card_grade(self.holes[i], self.boards[s.street])
            self.grades[i][s.street] = grade
        for j in range(6):
            if j != i and s.pending & (1 << j):
                pending += min(s.stacks[j], max(<Chips>0, target - s.paid[j]))
        style = self.styles[i]
        adjustment = (0., 0.)
        if self.reads and i != self.hero:
            if s.aggressor == self.hero:
                j = 1
            elif s.stacks[self.hero] == 0:
                j = 2
            else:
                j = 0
            adjustment = self.reads[i, style][j]
        cdef Chips minimum = 0
        if other and reopen and limit > s.high:
            minimum = min(s.high + s.increment, limit)
        return policy_action((.08 + .053 * grade) / (1 + .31 * (opponents - 1)),
                             opponents, s.pot, call, s.high, minimum, limit,
                             "raise" if s.high else "bet", rng, POLICIES[style],
                             adjustment[0], adjustment[1], s.street == 0 and s.high == self.big,
                             pending, raised)

    cdef object finish(self, object move, object rng):
        cdef Round s = self.initial
        cdef int i = self.hero, j, funded
        cdef Chips call = min(s.stacks[i], s.high - s.paid[i])
        cdef bint raised = False, later = False, other
        reply = None
        apply(&s, move[0], move[1] if move[1] is not None else s.paid[i] + call)
        while s.live & (1 << self.hero) and s.count > 1:
            funded = with_chips(&s)
            if s.pending:
                i = following(s.pending, i)
                s.actor = i
                other = (funded & ~(1 << i)) != 0
                if not other:
                    # No dry side bet. Short blind uses the actual price once everyone else is all-in.
                    s.high = 0
                    for j in range(6):
                        s.high = max(s.high, s.paid[j])
                    if s.high <= s.paid[i]:
                        break
                call = min(s.stacks[i], s.high - s.paid[i])
                action, total = self.decide(&s, rng, call, other)
                if i != self.hero:
                    if s.street == self.initial.street:
                        if move[1] is not None and reply is None:
                            reply = (SEATS[i], action)
                        if action == "raise":
                            raised = True
                    elif action == "bet" or action == "raise":
                        later = True
                apply(&s, action, total if total is not None else s.paid[i] + call)
            else:
                if s.street == 5 or (funded & (funded - 1)) == 0:
                    break
                s.street = 3 if not s.street else s.street + 1
                s.aggressor, s.increment, s.high = -1, self.big, 0
                s.pending = funded
                for j in range(6):
                    s.acted[j], s.paid[j] = -1, 0
                i = self.button
        return self.settle(&s), reply, raised, later

    cdef Chips settle(self, Round *s) except -1:
        cdef int i, hero = self.hero
        if not s.live & (1 << hero):
            return s.stacks[hero]
        if s.count == 1:
            return s.stacks[hero] + s.pot
        # Fast single pot. Side pots and asymmetric commitments still use Play's splitter.
        cdef Chips cap = self.starts[hero] - s.stacks[hero]
        cdef Chips contribution
        cdef int best = -1, tied = 0, before = 0
        cdef bint simple = True
        for i in range(6):
            contribution = self.starts[i] - s.stacks[i]
            if contribution > cap:
                simple = False
            if not s.live & (1 << i):
                continue
            if contribution != cap:
                simple = False
            if self.scores[i] < 0:
                self.scores[i] = eval7.evaluate([DECK[c] for c in self.holes[i] + self.boards[5]])
            if self.scores[i] > best:
                best = self.scores[i]
                tied = before = 0
            if self.scores[i] == best:
                tied += 1
                if (i - self.button + 5) % 6 < (hero - self.button + 5) % 6:
                    before += 1
        if simple:
            if self.scores[hero] < best:
                return s.stacks[hero]
            return s.stacks[hero] + s.pot // tied + (s.pot % tied > before)
        live = {i for i in range(6) if s.live & (1 << i)}
        committed = [self.starts[i] - s.stacks[i] for i in range(6)]
        awards, _ = payouts(committed, live, [self.scores[i] for i in range(6)], self.button)
        return s.stacks[hero] + awards[hero]
