"""Exam 6: a world. A brain is born into a walled land it has never seen and has to eat.

    python -m tissue.world GENOME.pt ... [--side 6] [--sizes 256] [--arm thinks|numb]
    python -m tissue.world --yardsticks [--side 6]
    python -m tissue.world GENOME.pt --why [--side 8] [--lives 4]     why a thought fails

THE LAND is a square grid of rooms. Between two rooms that touch there is a wall or there is
none, and the land hangs together. Every room has a LOOK of its own, a random item, and no
two rooms look alike. The body goes north, east, south or west; going into a wall it stays
where it is. On a few rooms stands a TREE, and one tree at a time bears a fruit. A body that
comes to it eats, and another tree, drawn at random, bears the next.

THE BRAIN is the tissue of exam 5. Its eyes see the look of the room it stands in, they
never close, and its body feels the way it has just gone (BY HAND: a dendrite per way).
Nobody leads it: there is no study and there are no trials, one life from birth to the last
tick, and all it ever learns of the land it learns by going about in it.

THE WILL, BY HAND: it wants the room where the fruit is, and is told what that room looks
like (as in exam 5 a wanted room is named: a call of the fruit, if you like). Before every
step it THINKS; if the thought finds a road it takes the first way of it, if not, a way at
random (switches, all by hand and off unless asked for: `--curious`, with no road the way the
brain speaks most quietly of; `--keep`, a road thought of is walked while it comes true;
`--explore`, with no road the thought leads to the nearest way the brain does not know). So a
newborn, whose wires hold nothing, wanders; and what it wanders through is what it later
thinks with.

THE THINKING, BY HAND, on the map in the brain's own wires: copies of what its cells are
saying now walk in the dark, wires still, one hop along every way, then one hop on from
every room so reached, and so on (the nearest rooms first). What a copy says it would see
is its room; a room already thought of is not thought of again; the first copy to say the
wanted look ends the thought and the first way of its road is the plan.

Arms: `thinks` as above; `numb`, the same in a brain that does not feel its body.
Yardsticks, the same will with another memory: `blind` never has a plan and walks at
random; `perfect` remembers every way it has ever gone and thinks on that; `seeker` is `perfect`
that, with no road, takes a way it has never gone out of the room it is in, if there is
one; `explorer` is `seeker` that, when there is none, goes by the ways it knows to the nearest
room that has one; `oracle` was born knowing every way of the land (`--doubt T` adds
`doubter`, an `explorer` that no longer knows a way it has not gone for T ticks). In one land
the fruit goes from tree to tree in the same order whoever lives there.

Per life: meals; meals in each third of it; and per TRIP (from one meal to the next) the
shortest road and the steps taken.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, replace

import torch

from tissue import fork
from tissue.train import load

WAYS = ((-1, 0), (0, 1), (1, 0), (0, -1))       # north, east, south, west: (row, column)
ARMS = ("thinks", "numb")
YARDSTICKS = ("blind", "perfect", "seeker", "explorer", "oracle")


@dataclass(frozen=True)
class Land:
    """The shape of a land and of a life in it."""
    side: int = 6
    walls: float = 0.3      # the share of the places between two rooms where a wall stands
    trees: int = 0          # 0: one to every six rooms
    ticks: int = 0          # the length of a life; 0: forty ticks to every room
    shift: float = 0.0      # at the half of a life this share of the walls opens and as many open places close
    reborn: bool = False    # a look: at that change the body is born again, its memory empty
    alike: float = 0.0      # this share of the rooms wear the look of another room
    anyroom: bool = False   # with `alike`: the rooms with a tree too (off: every tree's room looks like no other)
    noise: float = 0.0      # eyes that err: the chance, a tick, that a bit of the look seen is wrong
    eye: int = 0            # a wider eye: the bits of a look (0: as many as the genome was searched with)

    @property
    def rooms(self) -> int:
        return self.side * self.side

    @property
    def n_trees(self) -> int:
        return self.trees or max(2, self.rooms // 6)

    @property
    def life(self) -> int:
        return self.ticks or 40 * self.rooms


def land(bits: int, shape: Land, gen: torch.Generator):
    """One land: looks (rooms, bits), all distinct; nxt (rooms, 4), where each way leads (the
    room itself: a wall); trees (K,), the rooms with a tree; the room a body is born in."""
    s, n = shape.side, shape.rooms
    if n > 2 ** bits:
        raise ValueError(f"{n} distinct looks do not fit in {bits} bits")
    idx = torch.rand(2 ** bits, generator=gen).argsort()[:n]
    looks = ((idx.unsqueeze(-1) >> torch.arange(bits)) & 1).float() * 2 - 1
    gaps = [(r * s + c, r * s + c + 1) for r in range(s) for c in range(s - 1)]
    gaps += [(r * s + c, (r + 1) * s + c) for r in range(s - 1) for c in range(s)]
    gaps = [gaps[i] for i in torch.randperm(len(gaps), generator=gen).tolist()]
    root = list(range(n))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    open_, spare = set(), []
    for a, b in gaps:                           # a tree of open gaps first: the land hangs together
        if find(a) != find(b):
            root[find(a)] = find(b)
            open_.add((a, b))
        else:
            spare.append((a, b))
    walled = min(len(spare), round(shape.walls * len(gaps)))
    open_.update(spare[walled:])
    nxt = torch.arange(n).unsqueeze(1).repeat(1, 4)
    for a, b in open_:
        way = 1 if b == a + 1 else 2            # b lies east of a, or south of it
        nxt[a, way], nxt[b, (way + 2) % 4] = b, a
    trees = torch.randperm(n, generator=gen)[:shape.n_trees]
    return looks, nxt, trees, int(torch.randint(n, (1,), generator=gen))


def moved(nxt: torch.Tensor, shape: Land, gen: torch.Generator) -> torch.Tensor:
    """The land after a change in mid-life: a share `shape.shift` of its walls open, and as
    many places that were open close, each only if the land still hangs together. The looks,
    the trees and the room the body stands in stay as they were."""
    n, s = nxt.shape[0], shape.side
    gaps = [(r * s + c, r * s + c + 1) for r in range(s) for c in range(s - 1)]
    gaps += [(r * s + c, (r + 1) * s + c) for r in range(s - 1) for c in range(s)]
    way = lambda a, b: 1 if b == a + 1 else 2
    walls = [(a, b) for a, b in gaps if int(nxt[a, way(a, b)]) == a]
    opens = [(a, b) for a, b in gaps if int(nxt[a, way(a, b)]) == b]
    new = nxt.clone()

    def put(a, b, open_):
        new[a, way(a, b)], new[b, (way(a, b) + 2) % 4] = (b, a) if open_ else (a, b)

    def whole():
        seen, edge = {0}, [0]
        while edge:
            edge = [int(new[r, w]) for r in edge for w in range(4) if int(new[r, w]) not in seen]
            seen.update(edge)
        return len(seen) == n

    k = round(shape.shift * len(walls))
    for i in torch.randperm(len(walls), generator=gen)[:k].tolist():
        put(*walls[i], True)
    closed = 0
    for i in torch.randperm(len(opens), generator=gen).tolist():
        if closed == k:
            break
        put(*opens[i], False)
        if whole():
            closed += 1
        else:
            put(*opens[i], True)
    return new


def wide(rooms: int, bits: int, gen: torch.Generator) -> torch.Tensor:
    """Looks of `bits` bits for the rooms of a land, at random, all distinct: a wider eye than
    the genome was searched with. The brain is grown with as many sensory and output cells."""
    if not 1 <= bits <= 60:
        raise ValueError("a look is kept as one number: 60 bits at most")
    while True:
        looks = (torch.rand(rooms, bits, generator=gen) < 0.5).float() * 2 - 1
        if len(set(keys(looks))) == rooms:
            return looks


def twins(looks: torch.Tensor, trees: torch.Tensor, shape: Land, gen: torch.Generator) -> torch.Tensor:
    """The looks of a land in which a share `shape.alike` of the rooms wear the look of another
    room: each of them takes the look of one of the rooms left as they were, at random. Unless
    `shape.anyroom` no room with a tree is among them or among those they look like. The
    ways, the trees and the room the body is born in are the land's as before."""
    n = len(looks)
    free = torch.ones(n, dtype=torch.bool)
    if not shape.anyroom:
        free[trees] = False
    rooms = free.nonzero().flatten()
    rooms = rooms[torch.randperm(len(rooms), generator=gen)]
    k = min(round(shape.alike * n), len(rooms) - 1)
    out = looks.clone()
    out[rooms[:k]] = looks[rooms[k:][torch.randint(len(rooms) - k, (k,), generator=gen)]]
    return out


def roads(nxt: torch.Tensor) -> torch.Tensor:
    """(rooms, rooms): the fewest steps from a room to a room."""
    n = nxt.shape[0]
    far = torch.full((n, n), n, dtype=torch.long)
    for a in range(n):
        far[a, a], edge, k = 0, [a], 0
        while edge:
            k += 1
            new = {int(b) for r in edge for b in nxt[r] if far[a, b] > k}
            for b in new:
                far[a, b] = k
            edge = list(new)
    return far


def keys(looks: torch.Tensor) -> list:
    """Looks (N, bits) as one number each: the bits by sign."""
    return ((looks > 0).long() << torch.arange(looks.shape[-1])).sum(-1).tolist()


def key(look: torch.Tensor) -> int:
    return keys(look.unsqueeze(0))[0]


class Trust:
    """BY HAND, between the eyes and the memory: the look a body said it would see by the way
    it went, weighed against the look it sees. It counts how often each look was seen. When
    the two differ by `reach` bits or fewer and the look it said has been seen more often than
    the look it sees, the body takes what it sees for what it said. `mended`: how often."""

    def __init__(self, reach: int):
        self.reach, self.count, self.mended = reach, {}, 0

    def __call__(self, look: torch.Tensor, said: int | None) -> torch.Tensor:
        k = key(look)
        n = self.count.get(k, 0)
        self.count[k] = n + 1
        if said is None or said == k or bin(said ^ k).count("1") > self.reach or self.count.get(said, 0) <= n:
            return look
        self.mended += 1
        return ((torch.tensor(said) >> torch.arange(look.shape[-1])) & 1).float() * 2 - 1


class Blind:
    """A body with no memory at all: it never has a plan."""

    def see(self, look: torch.Tensor, way: int) -> None:
        pass

    def think(self, wanted: torch.Tensor, gen: torch.Generator, trace: list | None = None):
        return None

    def wonder(self, gen: torch.Generator) -> int:
        """The way taken when no road was thought of: at random."""
        return int(torch.randint(4, (1,), generator=gen))


class Table(Blind):
    """A perfect memory of every way gone: (look, way) -> look. With `whole` it was born
    knowing every way of the land. `curious`: with no road it takes a way it has never gone
    out of the room it is in; `far`: and when that room has none, the first way of the
    shortest road it knows to a room that has one. `doubt`: a way it has not gone for this
    many ticks it no longer knows (0: it never forgets): a memory that doubts what it has
    not met for long. `trust`, BY HAND (`Trust`): what it sees within so many bits of what its
    map said it would see is taken for that, if that was seen more often."""

    def __init__(self, whole: tuple | None = None, curious: bool = False, far: bool = False, doubt: int = 0,
                 trust: int = 0):
        self.trust = Trust(trust) if trust else None
        self.map: dict = {}
        self.at = None
        self.curious, self.far = curious, far
        self.doubt, self.clock, self.met = doubt, 0, {}     # met: (look, way) -> the tick it was last gone
        if whole:
            looks, nxt = whole
            ks = keys(looks)
            self.map = {(ks[r], w): ks[int(nxt[r, w])] for r in range(len(ks)) for w in range(4)}

    def see(self, look, way):
        if self.trust:
            look = self.trust(look, self.map.get((self.at, way)) if way >= 0 else None)
        now = key(look)
        if way >= 0 and self.at is not None:
            self.map[(self.at, way)] = now
            if self.doubt:
                self.clock += 1
                self.met[(self.at, way)] = self.clock
                for old in [k for k, t in self.met.items() if self.clock - t >= self.doubt]:
                    del self.met[old], self.map[old]
        self.at = now

    def think(self, wanted, gen, trace=None):
        goal, seen = key(wanted), {self.at}
        edge = [(self.at, -1)]                  # (a room, the first way of the road to it)
        while edge:
            new, hits = [], []
            for room, first in edge:
                for w in range(4):
                    to = self.map.get((room, w))
                    if to is None or to in seen:
                        continue
                    f = w if first < 0 else first
                    if to == goal:
                        hits.append(f)
                    new.append((to, f))
            if hits:
                return hits[int(torch.randint(len(hits), (1,), generator=gen))]
            seen.update(to for to, _ in new)
            edge = list({to: (to, f) for to, f in new}.values())
        return None

    def wonder(self, gen):
        new = [w for w in range(4) if (self.at, w) not in self.map] if self.curious else []
        if new:                                 # a way it has never gone out of this room
            return new[int(torch.randint(len(new), (1,), generator=gen))]
        way = self.seek(gen) if self.far else None
        return int(torch.randint(4, (1,), generator=gen)) if way is None else way

    def seek(self, gen):
        """The first way of a shortest road, by ways it has gone, to a room out of which there
        is a way it has never gone; None: it has gone every way of every room it can reach."""
        seen, edge = {self.at}, [(self.at, -1)]
        while edge:
            new, hits = [], []
            for room, first in edge:
                for w in range(4):
                    to = self.map.get((room, w))
                    if to is None or to in seen:
                        continue
                    f = w if first < 0 else first
                    if any((to, v) not in self.map for v in range(4)):
                        hits.append(f)
                    new.append((to, f))
            if hits:
                return hits[int(torch.randint(len(hits), (1,), generator=gen))]
            seen.update(to for to, _ in new)
            edge = list({to: (to, f) for to, f in new}.values())
        return None


class Mind(Blind):
    """The tissue in a body: it sees the look of its room, feels the way just gone and thinks
    in the dark. `depth`: how many hops a thought may go; `budget`: how many rooms it may
    think of; `slack`: the bits of the wanted look a thought may get wrong. `imagery`, BY
    HAND: in thought a copy is SHOWN what it has just said, as if its eyes saw that room (and
    no wire changes), so every hop of a thought starts from a sight and not from the hop
    before it. `mumble`, BY HAND: a copy that says its room more quietly than this (the mean
    size of the bits it says) is not followed: the brain speaks low of what it does not know.
    `curious`, BY HAND: with no road, the body takes the way of which the brain speaks most
    quietly one hop ahead, if that is quieter than this share of the loudest of the four (0:
    a way at random, always). The dice are replaced by what the brain itself does not know.
    `keep`, BY HAND: a road once thought of is kept and walked, a way a tick with no new
    thought, for as long as each room the body comes to is the room a copy said it would be
    and the wanted look is the same; at the first room that is not, the brain thinks afresh
    (off: it thinks afresh on every tick and takes the first way only).
    `explore`, BY HAND: a thought that finds no road to the wanted look is not lost: the
    nearest copy that spoke QUIETLY of its room (under this share of how loud the brain says
    the room it stands in) marks a way the brain does not know, and the body takes the first
    way of the road to it (kept as a road is, with `keep`). The will is given a second want:
    with no road to the fruit, to know. It is not counted as a plan (`sought` counts it).
    `sure`, BY HAND, with `explore`: what a copy says quietly (under that same share) is not
    believed. It is no road to the fruit, and no copy goes on from it: the brain thinks only
    with what it is sure of, and what it is not sure of is what it goes to look at.
    `wave`, BY HAND, a thought with NO copies (`ripple`): four states, one per first way out
    of the room the brain stands in, each stepped a hop at a time by all four ways at once
    and averaged, so that a state is a superposition of every room a walk of that length may
    have reached; a wave is kept clear of what the waves before it were (a front) and brought
    back to the size of one copy's state. The first wave to lie along the code of the wanted
    look (what the interneurons say when the brain is shown that look in thought) by more
    than `wave` (a cosine) gives the way. No road comes of it, so none is kept: the brain
    thinks afresh on every tick, `depth` waves deep at most.
    `dreams`, BY HAND, a thought with no list of rooms (`dream`): that many walks in the dark
    from the room the brain stands in, each by ways drawn at random (never straight back by
    the way just come), all a step at a time, `depth` steps at most. The first walk to come
    upon the wanted look gives its first way, and its ways are the road (kept with `keep`).
    Nothing in it knows what rooms there are or which were thought of already; what is by
    hand is the dice of the walks and the noting of which walk met the look first. With
    `explore`, the first walk to speak quietly marks a way not known; with `sure`, what a
    walk says quietly is not the wanted look, and the walk ENDS there (what it would say
    after is of rooms the brain does not know): a new walk begins from the room the brain
    stands in, so a road is always through what the brain is sure of.
    `cut`, BY HAND, with `dreams`: the road a walk gives has its loops cut. Where the walk
    says a room it has said before (or the room it began in), what lay between is left out.
    `again`, BY HAND, with `dreams` and `keep`: with a road in hand the brain dreams on, on
    every tick. A road to the wanted look takes the place of a road to a way not known, and
    a shorter road (walks no longer than what is left of the one in hand, less a step) the
    place of a longer. A thought is never done; the road in hand is only the best so far.
    `hops` counts what thinking costs: every tick of every copy or walk in the dark.
    GROWTH IN MID-LIFE, BY HAND (`more`): the brain is given new cells (`Grown.more`), every
    dendrite of its body room for them, and it goes on with what it knew. `grow`: by the
    examiner's clock, ((tick, cells), ...). `grows`: by ITSELF. On every step the brain is
    SURPRISED or not: what it said it would see by the way it went is, or is not, what it
    sees (`shocks`; kept in every life, it costs two hops a tick that are not counted).
    Every `pace` ticks per cell since it was born or last grew it looks back over the last
    half of that time, and if it was surprised on more than the share `grows` of those
    steps, it gives itself as many cells again, up to `most`. A brain too small for its
    land goes on being wrong about ways it has gone; one that fits stops. By hand: the
    counting, the clock, the doubling; not by hand: what it is surprised by."""

    def __init__(self, brain, gen: torch.Generator, numb: bool = False, depth: int = 24,
                 budget: int = 256, slack: int = 0, imagery: bool = False, mumble: float = 0.0,
                 curious: float = 0.0, keep: bool = False, explore: float = 0.0, sure: bool = False,
                 wave: float = 0.0, dreams: int = 0, cut: bool = False, again: bool = False,
                 grow: tuple = (), grows: float = 0.0, most: int = 0, pace: int = 4, scaled: bool = True,
                 trust: int = 0):
        self.trust = Trust(trust) if trust else None    # BY HAND: what it said it would see weighed against what it sees
        if not brain.t.plan.still:
            raise ValueError("a thought needs its wires still: load the genome with still=True")
        if grows and most <= brain.n["I"]:
            raise ValueError("a brain that gives itself cells needs `most`, the size it may grow to")
        self.grow, self.grows, self.most, self.pace, self.scaled = dict(grow), grows, most, pace, scaled
        self.gen, self.age, self.clock = gen, 0, 0  # its own dice for new cells; ticks lived; ticks since born or grown
        self.shocks: list = []                      # per step: was it surprised by what it saw
        self.grew: list = []                        # (tick, cells) of every growth
        self.cell_ticks = 0                         # what the brain cost: cells, summed over its ticks
        if dreams and (wave or imagery or mumble):
            raise ValueError("a thought of dreams is walks in the dark, nothing else")
        if (cut or again) and not dreams:
            raise ValueError("`cut` and `again` are of a thought of dreams")
        if again and not keep:
            raise ValueError("`again` betters the road in hand: it needs `keep`")
        self.dreams, self.cut, self.again = dreams, cut, again
        self.hops = 0                           # ticks of thought: one copy (or walk), one hop in the dark
        if wave and (keep or explore or imagery or mumble or slack):
            raise ValueError("a thought of waves has no copies: no road to keep, no copy to hear or to show")
        self.wave = wave
        if sure and not explore:
            raise ValueError("`sure` needs the line `explore` draws between loud and quiet")
        self.sure = sure
        self.brain, self.depth, self.budget, self.slack = brain, depth, budget, slack
        self.imagery, self.mumble, self.curious = imagery, mumble, curious
        self.voice = None                       # how loud it spoke one hop ahead by each way, last thought
        self.keep, self.road, self.goal, self.due = keep, [], None, None
        self.explore, self.lead, self.roam = explore, None, False   # roam: the road in hand leads to a way not known
        self.sought = 0                         # steps taken toward a way it does not know
        self.aim: tuple = ()                    # the ways of the road to it, this tick (for a picture)
        self.thoughts = 0                       # thoughts thought afresh, from where the brain is
        self.state = brain.born(1, gen)
        self.body = fork.Dendrites(brain, self.state, 4, numb=numb)
        self.bits = brain.n["O"]
        self.before = None                      # the look of the tick before
        deaf = copy.copy(brain.t)               # the examiner's twin: it sees and does not learn
        deaf.plan = replace(deaf.plan, learn=False)
        self.deaf = type(brain)(deaf, dict(brain.n))

    def more(self, cells: int) -> None:
        """BY HAND: the brain grows to `cells` interneurons and goes on with what it knew."""
        old = self.brain.n["I"]
        if cells <= old:
            return
        louder = cells / old if self.scaled and not self.brain.t.plan.spoken else 1.0
        self.brain, self.state = self.brain.more(self.state, cells - old, self.gen, scale=self.scaled)
        self.body.more(old, cells, louder)
        self.deaf = type(self.brain)(self.deaf.t, dict(self.brain.n))
        self.grew.append((self.age, cells))
        self.clock = 0

    def see(self, look, way):
        if way >= 0:                    # was it surprised? what it said it would see by this way, and what it sees
            spent = self.hops
            said = self.hop(self.hop(self.state[0], way)[0], 0)[1][0]
            self.hops = spent
            if self.trust:
                look = self.trust(look, key(said))
            self.shocks.append(not bool(((said > 0) == (look > 0)).all()))
        elif self.trust:
            self.trust(look, None)
        look = look.unsqueeze(0)
        teach = torch.zeros_like(look) if self.before is None else self.before
        self.state, _ = self.body.tick(self.brain, self.state, look, torch.tensor([way]), teach,
                                       float(self.before is not None), 1.0)
        self.before = look
        self.age, self.clock = self.age + 1, self.clock + 1
        cells = self.brain.n["I"]
        self.cell_ticks += cells
        if self.age in self.grow:       # the examiner's clock
            self.more(self.grow[self.age])
        elif self.grows and self.clock >= self.pace * cells:
            late = self.shocks[-(self.pace * cells // 2):]
            if cells < self.most and sum(late) > self.grows * len(late):
                self.more(min(2 * cells, self.most))
            self.clock = 0

    def hop(self, act: dict, way: int):
        """Every copy in `act` goes one hop in the dark by `way`: (what its cells say after,
        what it said it saw BEFORE the hop: the room it was in)."""
        f = act["I"].shape[0]
        self.hops += f
        bank = self.body.bank[:, 0 if self.body.numb else way]
        wires = {**self.state[1], self.body.inner: bank}
        silent = torch.zeros(f, self.bits)
        state, out = self.brain.tick((act, wires, self.state[2]), silent, silent, 0.0, 0.0)
        return state[0], out

    @staticmethod
    def trim(road: list, here: int) -> list:
        """A road, [(way, the room said)], from the room `here`, with its loops cut."""
        rooms, out = [here], []
        for way, room in road:
            if room in rooms:                   # it has been here: what lay between is left out
                at = rooms.index(room)
                rooms, out = rooms[:at + 1], out[:at]
            else:
                rooms.append(room)
                out.append((way, room))
        return out or road

    def dream(self, wanted, gen, most: int | None = None):
        """The first way by walks in the dark (`dreams`), or None when no walk comes upon
        the `wanted` look within `depth` steps (then, with `explore`, toward the first way a
        walk spoke quietly of). `most`: a dream dreamt AGAIN with a road in hand: walks of so
        many steps at most, only a road to the wanted look counts, and with none nothing is
        touched."""
        k = self.dreams
        act = {t: x.expand(k, -1).clone() for t, x in self.state[0].items()}
        loud = float(self.hop(self.state[0], 0)[1].abs().mean())
        way = torch.randint(4, (k,), generator=gen)
        took, said = [], []                     # per step: the way each walk took, the room it said it reached
        since = torch.zeros(k, dtype=torch.long)        # per walk: the step it began at (`sure`: walks end and begin)
        unknown = None
        if most is None:
            self.ended = "depth"
        for step in range(self.depth if most is None else most):
            new = {t: torch.empty_like(x) for t, x in act.items()}
            for v in range(4):                  # every walk goes by its own way
                pick = (way == v).nonzero().flatten()
                if len(pick):
                    kid = self.hop({t: x[pick] for t, x in act.items()}, v)[0]
                    for t in new:
                        new[t][pick] = kid[t]
            act = new
            says = self.hop(act, 0)[1]
            took.append(way)
            said.append(says)
            quiet = says.abs().mean(-1) < self.explore * loud
            hit = ((says > 0) == (wanted > 0)).sum(-1) >= self.bits - self.slack
            if self.sure:
                hit = hit & ~quiet
            if bool(hit.any()) or (self.explore and most is None and unknown is None and bool(quiet.any())):
                found = bool(hit.any())
                some = (hit if found else quiet).nonzero().flatten()
                some = some[since[some] == since[some].max()]           # the walks that came by the fewest steps
                j = int(some[int(torch.randint(len(some), (1,), generator=gen))])
                road = [(int(took[i][j]), key(said[i][j])) for i in range(int(since[j]), step + 1)]
                if found:
                    if self.cut:
                        road = self.trim(road, key(self.before[0]))
                    if self.keep:
                        self.due, self.road, self.roam = road[0][1], road[1:], False
                    return road[0][0]
                unknown = road
            back = (way + 2) % 4                # the next way: any but straight back
            way = (back + 1 + torch.randint(3, (k,), generator=gen)) % 4
            if self.sure and bool(quiet.any()):         # a walk that has spoken quietly ends; one begins where the brain is
                for t in act:
                    act[t][quiet] = self.state[0][t]
                since[quiet] = step + 1
                way[quiet] = torch.randint(4, (int(quiet.sum()),), generator=gen)
        return self.toward(unknown, None) if most is None else None

    def ripple(self, wanted):
        """The first way by four waves and no copies (`wave`), or None when none of them
        comes to lie along the code of the `wanted` look within `depth` hops."""
        calm = {**self.state[1], self.body.inner: torch.zeros_like(self.body.bank[:, 0])}
        shown, _ = self.deaf.tick((self.state[0], calm, self.state[2]), wanted.unsqueeze(0), self.before, 1.0, 1.0)
        code = shown[0]["I"][0]
        code = code / code.norm().clamp_min(1e-9)
        waves = {t: torch.cat([self.hop(self.state[0], w)[0][t] for w in range(4)]) for t in self.state[0]}
        size = {t: x.pow(2).mean().sqrt() for t, x in waves.items()}
        past = []
        for _ in range(self.depth):
            front = waves["I"] / waves["I"].norm(dim=1, keepdim=True).clamp_min(1e-9)
            along = front @ code
            if float(along.max()) > self.wave:
                return int(along.argmax())
            past.append(front)
            kids = [self.hop(waves, v)[0] for v in range(4)]
            waves = {t: torch.stack([kid[t] for kid in kids]).mean(0) for t in waves}
            for old in past:                    # no way back: what a wave was, it is not again
                waves["I"] = waves["I"] - (waves["I"] * old).sum(1, keepdim=True) * old
            for t, x in waves.items():          # back to the size of one copy's state
                if float(size[t]) > 0:
                    waves[t] = x * (size[t] / x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-9))
        return None

    def think(self, wanted, gen, trace=None, root=None):
        """The first way of the shortest road the brain can think of to the `wanted` look, or
        None (`self.ended` then says why: "rooms", nothing new to think of; "budget"; "depth").
        `trace`: a list that gets (hops, the room a copy came from, the way, the room it said
        it reached) for every copy, rooms as `key`s, and last, if a road was found, (0, None,
        the ways of that road, None). `root`: think from this (activity, look) and not from
        where the brain is (the examiner's: a copy carried somewhere)."""
        act, here = root or (self.state[0], self.before[0])
        if root is None:
            self.lead, self.aim = None, ()
            if self.keep:                       # the road in hand holds: its next way, and no thought
                goal = key(wanted)
                if self.road and goal == self.goal and key(here) == self.due:
                    if self.again and (self.roam or len(self.road) > 1):        # it dreams on, the road in hand
                        better = self.dream(wanted, gen, most=self.depth if self.roam else len(self.road) - 1)
                        if better is not None:
                            return better
                    (way, self.due), self.road = self.road[0], self.road[1:]
                    if self.roam:               # a road to a way not known is no plan: `wonder` takes it
                        self.lead, self.aim = way, (way,) + tuple(w for w, _ in self.road)
                        return None
                    if trace is not None:
                        trace.append((0, None, (way,) + tuple(w for w, _ in self.road), None))
                    return way
                self.road, self.goal = [], goal
            self.thoughts += 1
            if self.wave:
                self.ended = "waves"
                return self.ripple(wanted)
            if self.dreams:
                return self.dream(wanted, gen)
        act = {t: a.clone() for t, a in act.items()}        # one copy, in the room it is in
        first = torch.tensor([-1])              # per copy: the first way of its road
        came = [(key(here), -1)]                # per copy: (the room it came from, by which way)
        self.ended = "depth"
        seen, spent = {came[0][0]}, 0
        ways, said = [()], [()]                 # per copy: the ways of its road, the rooms it said on it
        unknown, loud = None, 0.0               # the road to the nearest way spoken of quietly; how loud the brain is here
        for hops in range(self.depth + 1):
            north, says = self.hop(act, 0)      # what a copy says of its room is the same whatever the way
            keep, rooms = [0], [came[0][0]]
            if not hops:
                loud = float(says.abs().mean())
            if hops:                            # only now is it known what room each copy is in
                rooms = keys(says)
                if hops == 1:
                    self.voice = says.abs().mean(-1)
                if trace is not None:
                    trace.extend((hops, a, w, b) for (a, w), b in zip(came, rooms))
                hit = ((says > 0) == (wanted > 0)).sum(-1) >= self.bits - self.slack
                quiet = says.abs().mean(-1) < self.explore * loud
                if self.sure:                   # what is said quietly is no road to the fruit
                    hit = hit & ~quiet
                if bool(hit.any()):
                    hits = hit.nonzero().flatten()
                    j = int(hits[int(torch.randint(len(hits), (1,), generator=gen))])
                    if trace is not None:
                        trace.append((0, None, ways[j], None))
                    if self.keep and root is None:
                        road = list(zip(ways[j], said[j] + (rooms[j],)))
                        self.due, self.road, self.roam = road[0][1], road[1:], False
                    return int(first[j])
                if self.explore and unknown is None:        # the nearest copies that do not know where they are
                    low = quiet.nonzero().flatten()
                    if len(low):
                        j = int(low[int(torch.randint(len(low), (1,), generator=gen))])
                        unknown = list(zip(ways[j], said[j] + (rooms[j],)))
                keep = []
                clear = ((says.abs().mean(-1) >= self.mumble) & ~(quiet if self.sure else torch.zeros_like(quiet))).tolist()
                for j, room in enumerate(rooms):
                    if clear[j] and room not in seen:
                        seen.add(room)
                        keep.append(j)
            spent += len(keep)
            if not keep or spent > self.budget:
                self.ended = "budget" if keep else "rooms"
                return self.toward(unknown, root)
            pick = torch.tensor(keep)           # only the copies in new rooms go on, by every way
            act = {t: a[pick] for t, a in act.items()}
            if self.imagery and hops:           # each is shown the room it said, and goes on from that sight
                shown = torch.where(says[pick] > 0, 1.0, -1.0)
                calm = {**self.state[1], self.body.inner: torch.zeros_like(self.body.bank[:, 0])}
                act = self.deaf.tick((act, calm, self.state[2]), shown, torch.zeros_like(shown), 0.0, 1.0)[0][0]
                kids = [self.hop(act, w)[0] for w in range(4)]
            else:
                kids = [{t: a[pick] for t, a in north.items()}] + [self.hop(act, w)[0] for w in (1, 2, 3)]
            act = {t: torch.cat([kid[t] for kid in kids]) for t in kids[0]}
            first = torch.cat([first[pick] if hops else torch.full((1,), w) for w in range(4)])
            came = [(rooms[j], w) for w in range(4) for j in keep]
            ways = [ways[j] + (w,) for w in range(4) for j in keep]
            said = [said[j] + ((rooms[j],) if hops else ()) for _ in range(4) for j in keep]
        return self.toward(unknown, root)

    def toward(self, unknown: list | None, root) -> None:
        """A thought has found no road to the wanted look. If it thought of a way the brain
        does not know, the first way of the road to it is what `wonder` will take, and with
        `keep` the rest of that road is kept. Always None: it is not a plan."""
        if unknown and root is None:
            self.lead, self.aim = unknown[0][0], tuple(w for w, _ in unknown)
            if self.keep:
                self.due, self.road, self.roam = unknown[0][1], unknown[1:], True
        return None

    def wonder(self, gen):
        if self.lead is not None:               # toward the nearest way it does not know
            way, self.lead = self.lead, None
            self.sought += 1
            return way
        if self.curious and self.voice is not None:
            way = int(self.voice.argmin())
            if float(self.voice[way]) < self.curious * float(self.voice.max()):
                return way
        return int(torch.randint(4, (1,), generator=gen))

    def atlas(self, looks: torch.Tensor):
        """The examiner asks, the brain is not touched: a copy is carried into every room,
        sees it and goes one hop in the dark by every way. (rooms, 4, bits): what it says it
        would see there."""
        n = looks.shape[0]
        act = {t: a.expand(n, -1) for t, a in self.state[0].items()}
        wires = {**self.state[1], self.body.inner: torch.zeros_like(self.body.bank[:, 0])}
        teach = (torch.zeros_like(looks) if self.before is None else self.before.expand(n, -1))
        state, _ = self.deaf.tick((act, wires, self.state[2]), looks, teach,
                                  float(self.before is not None), 1.0)
        says = []
        for w in range(4):
            there, _ = self.hop(state[0], w)
            says.append(self.hop(there, 0)[1])
        return torch.stack(says, dim=1)


def live(mind, looks: torch.Tensor, nxt: torch.Tensor, trees: torch.Tensor, start: int, ticks: int,
         gen: torch.Generator, fruits: int = 0, watch=None, later: tuple | None = None, reborn=None,
         noise: float = 0.0) -> dict:
    """One life. {"meals": [the tick of each], "trips": [(shortest road, steps taken, the tick
    it ended)], "planned": ticks on which a thought found a road, "walked": (rooms, 4) how
    often each way out of each room was gone, "early": the share of ways gone by an eighth of
    the life, "thoughts": thoughts thought afresh, "sought": steps toward a way not known,
    "hops": what its thinking cost (ticks of copies or walks in the dark), and of a brain
    "cells": its interneurons at the end, "grew": [(tick, cells)] of every growth,
    "cell_ticks": its cells summed over its ticks, "shocks": by eighths of the life, the
    share of steps on which what it saw was not what it had said it would see,
    "body": the body at the end}. `fruits`: the seed of the order in which the
    trees bear. `watch(tick, room, fruit, way, planned)` is called before every step. `later`: (a tick,
    the land's ways from that tick on): the land changes in mid-life. `reborn`: at that tick
    the body is born again: this is called and gives the new one, where the old one stands,
    and the ways gone are counted afresh. `noise`: the body's eyes err, each bit of the look it
    sees is wrong on a tick with this chance (dice of their own); the look of the fruit's room
    it is told is never wrong."""
    far = roads(nxt)
    order = torch.Generator().manual_seed(fruits)       # the land's own dice, not the body's
    eyes = torch.Generator().manual_seed(fruits + 15_485_863)

    def seen(at: int) -> torch.Tensor:
        if not noise:
            return looks[at]
        return torch.where(torch.rand(looks.shape[-1], generator=eyes) < noise, -looks[at], looks[at])

    other = lambda room: int(trees[trees != room][torch.randint(int((trees != room).sum()), (1,), generator=order)])
    room, fruit, since = start, other(start), 0
    trip = int(far[room, fruit])
    out = {"meals": [], "trips": [], "planned": 0, "walked": torch.zeros(len(looks), 4)}
    gone = {"thoughts": 0, "sought": 0, "hops": 0}      # of a body that was, before it was born again
    mind.see(seen(room), -1)
    for t in range(ticks):
        if later is not None and t == later[0]:         # the land changes under the body's feet
            nxt, far = later[1], roads(later[1])
            if reborn is not None:
                gone = {k: n + getattr(mind, k, 0) for k, n in gone.items()}
                mind, out["walked"] = reborn(), torch.zeros(len(looks), 4)
                mind.see(seen(room), -1)
        if room == fruit:                       # it eats, and another tree bears
            out["meals"].append(t)
            out["trips"].append((trip, t - since, t))
            fruit, since = other(room), t
            trip = int(far[room, fruit])
        plan = mind.think(looks[fruit], gen)
        out["planned"] += plan is not None
        way = mind.wonder(gen) if plan is None else plan
        if t == ticks // 8:
            out["early"] = float((out["walked"] > 0).float().mean())
        if watch:
            watch(t, room, fruit, way, plan is not None)
        out["walked"][room, way] += 1
        room = int(nxt[room, way])
        mind.see(seen(room), way)
    out["thoughts"] = gone["thoughts"] + getattr(mind, "thoughts", 0)
    out["sought"] = gone["sought"] + getattr(mind, "sought", 0)
    out["hops"] = gone["hops"] + getattr(mind, "hops", 0)
    if hasattr(mind, "shocks"):         # a brain: what it cost in cells, how it grew, how often it was surprised
        n = len(mind.shocks)
        out["cells"], out["grew"], out["cell_ticks"] = mind.brain.n["I"], list(mind.grew), mind.cell_ticks
        out["shocks"] = [sum(mind.shocks[k * n // 8:(k + 1) * n // 8]) / max(1, (k + 1) * n // 8 - k * n // 8)
                         for k in range(8)]
    out["body"] = mind
    return out


def body_for(arm: str, model, m: int, looks, nxt, gen, **think):
    """The memory an arm lives with."""
    if arm == "blind":
        return Blind()
    if arm in ("perfect", "seeker", "explorer", "doubter", "oracle"):
        return Table((looks, nxt) if arm == "oracle" else None, curious=arm in ("seeker", "explorer", "doubter"),
                     far=arm in ("explorer", "doubter"), doubt=think.get("doubt", 0) if arm == "doubter" else 0,
                     trust=think.get("trust", 0))
    eye = looks.shape[-1]               # as many sensory and output cells as a look has bits
    return Mind(model.grow({"I": m, "S": eye, "O": eye}), gen, numb=arm == "numb", **think)


def known_map(mind: Mind, looks, nxt, walked) -> dict:
    """What the brain knows of its land at this tick, asked by the examiner: the share of
    ways it says the right room behind (every bit), among the ways it has gone and among
    those it never went; and how LOUD it speaks of each (the mean size of what it says)."""
    says = mind.atlas(looks)
    right = ((says > 0) == (looks[nxt] > 0)).all(-1)
    loud = says.abs().mean(-1)
    gone = walked > 0
    share = lambda x, mask: float(x[mask].float().mean()) if bool(mask.any()) else 0.0
    return {"gone": float(gone.float().mean()), "right_gone": share(right, gone),
            "right_never": share(right, ~gone), "loud_gone": share(loud, gone),
            "loud_never": share(loud, ~gone)}


COLS = ("gone", "map", "thinks", "thinks_right", "rooms", "budget", "wide", "wide_right",
        "seeing", "seeing_right", "seeing_wide", "seeing_wide_right")


def why(mind: Mind, looks, nxt, trees, walked, gen: torch.Generator) -> dict:
    """The examiner looks at a grown brain: a copy is carried into every room and asked for a
    road to every tree. Per band of the true shortest road, shares of those pairs:
      gone      there is a road through ways the body has gone;
      map       there is one on the brain's own map taken a hop at a time (a copy carried into
                a room says what lies one hop by each way: `atlas`), through rooms that exist;
      thinks    the thought finds a road; thinks_right: and its first way lies on a shortest road;
      rooms / budget   it finds none, with nothing new left to think of / at its limit of rooms;
      wide      the same thought allowed sixteen times the rooms finds a road, wide_right;
      seeing, seeing_right   with `imagery`, as `thinks`; seeing_wide: both."""
    n, far = len(looks), roads(nxt)
    room_of = {k: r for r, k in enumerate(keys(looks))}
    said = [[room_of.get(k) for k in keys(x)] for x in mind.atlas(looks)]
    gone = walked > 0

    def reach(step) -> torch.Tensor:            # (n, n): is there a road from a room to a room by `step`
        can = torch.eye(n, dtype=torch.bool)
        for a in range(n):
            edge = [a]
            while edge:
                new = {b for r in edge for b in step(r) if b is not None and not can[a, b]}
                for b in new:
                    can[a, b] = True
                edge = list(new)
        return can

    by_feet = reach(lambda r: [int(nxt[r, w]) for w in range(4) if gone[r, w]])
    by_map = reach(lambda r: said[r])
    act = {t: a.expand(n, -1) for t, a in mind.state[0].items()}
    calm = {**mind.state[1], mind.body.inner: torch.zeros_like(mind.body.bank[:, 0])}
    carried = mind.deaf.tick((act, calm, mind.state[2]), looks, mind.before.expand(n, -1), 1.0, 1.0)[0][0]
    budget, imagery = mind.budget, mind.imagery
    rows = []
    for tree in trees.tolist():
        for room in range(n):
            if room == tree:
                continue
            root = ({t: a[room:room + 1] for t, a in carried.items()}, looks[room])
            row = {"far": int(far[room, tree]), "gone": bool(by_feet[room, tree]), "map": bool(by_map[room, tree])}
            for name, see, most in (("thinks", False, budget), ("wide", False, 16 * budget),
                                    ("seeing", True, budget), ("seeing_wide", True, 16 * budget)):
                mind.imagery, mind.budget = see, most
                way = mind.think(looks[tree], gen, root=root)
                row[name] = way is not None
                row[name + "_right"] = way is not None and int(far[int(nxt[room, way]), tree]) == row["far"] - 1
                if name == "thinks" and way is None:
                    row[mind.ended] = True
            rows.append(row)
    mind.budget, mind.imagery = budget, imagery
    out = {}
    for lo, hi in BANDS:
        band = [r for r in rows if lo <= r["far"] <= hi]
        if band:
            out[f"{lo}-{hi}" if hi < 99 else f"{lo}+"] = {"n": len(band), **{
                c: sum(r.get(c, False) for r in band) / len(band) for c in COLS}}
    return out


BANDS = ((1, 2), (3, 4), (5, 8), (9, 99))      # trips by the shortest road to the wanted room


def banded(trips: list) -> dict:
    """Trips by the length of their shortest road: how many, the share that went by a
    shortest road, and the steps taken per step of it."""
    bands = {}
    for lo, hi in BANDS:
        rows = [(far, steps) for far, steps, _ in trips if lo <= far <= hi]
        if rows:
            bands[f"{lo}-{hi}" if hi < 99 else f"{lo}+"] = {
                "n": len(rows), "straight": sum(steps == far for far, steps in rows) / len(rows),
                "steps_per_far": sum(steps for _, steps in rows) / sum(far for far, _ in rows)}
    return bands


def summary(lives: list, ticks: int) -> dict:
    """Over the lives of one arm: meals a life and in each third of it; the trips by band,
    all of them and those that ended in the last third (`late`)."""
    n = len(lives)
    third = [sum(sum(1 for t in life["meals"] if k * ticks // 3 <= t < (k + 1) * ticks // 3) for life in lives) / n
             for k in range(3)]
    trips = [trip for life in lives for trip in life["trips"]]
    res = {"meals": sum(len(life["meals"]) for life in lives) / n, "thirds": third,
           "trips": banded(trips), "late": banded([trip for trip in trips if trip[2] >= 2 * ticks // 3]),
           "per_life": [len(life["meals"]) for life in lives],
           "meal_ticks": [life["meals"] for life in lives],         # from 2026-11-17: when each meal was eaten
           "late_per_life": [sum(1 for t in life["meals"] if t >= 2 * ticks // 3) for life in lives],
           "planned": sum(life["planned"] for life in lives) / (n * ticks),
           "early": sum(life.get("early", 0.0) for life in lives) / n,
           "thoughts": sum(life.get("thoughts", 0) for life in lives) / (n * ticks),
           "sought": sum(life.get("sought", 0) for life in lives) / (n * ticks),
           "hops": sum(life.get("hops", 0) for life in lives) / (n * ticks)}    # from 2026-11-22: the cost of thought a tick
    if "cells" in lives[0]:             # from 2026-11-23: the size of the brain through its life, its surprise
        res.update({"cells": sum(life["cells"] for life in lives) / n, "sizes": [life["cells"] for life in lives],
                    "grew": [life["grew"] for life in lives],
                    "mean_cells": sum(life["cell_ticks"] for life in lives) / (n * ticks),
                    "surprise": [sum(life["shocks"][k] for life in lives) / n for k in range(8)]})
    maps = [life["map"] for life in lives if "map" in life]
    if maps:
        res["map"] = {k: sum(m[k] for m in maps) / len(maps) for k in maps[0]}
    return res


def examine(arm: str, shape: Land, lives: int = 16, path: str | None = None, m: int = 256,
            seed: int = 90_000, bits: int = 12, fade: float = 0.0, **think) -> dict:
    """`lives` lives of one arm, each in a land of its own: the same lands whatever the arm.
    `fade`, BY HAND (`Plan.fade`): the share of itself every plastic wire of the brain loses
    on a tick it sees."""
    model = None
    if arm in ARMS:
        model, task, _ = load(path, still=True, **({"fade": fade} if fade else {}))
        bits = task.d_out
    rows = []
    for i in range(lives):
        gen = torch.Generator().manual_seed(seed + 1000 * shape.side + i)
        looks, nxt, trees, start = land(bits, shape, gen)
        if shape.eye:                           # dice of their own: the land's ways, trees and fruits as before
            looks = wide(len(looks), shape.eye, torch.Generator().manual_seed(seed + 1000 * shape.side + i + 611_953))
        if shape.alike:                         # dice of their own: the ways, trees and fruits of the land of rooms all unlike
            looks = twins(looks, trees, shape, torch.Generator().manual_seed(seed + 1000 * shape.side + i + 104_729))
        later, end = None, nxt
        if shape.shift:                         # the change has dice of its own: the land is the same up to it
            end = moved(nxt, shape, torch.Generator().manual_seed(seed + 1000 * shape.side + i + 7919))
            later = (shape.life // 2, end)
        with torch.no_grad():
            mind = body_for(arm, model, m, looks, nxt, gen, **think)
            # born again at the change: the same make of body, its memory empty (one born knowing: the new land)
            again = (lambda: body_for(arm, model, m, looks, end, gen, **think)) if later and shape.reborn else None
            life = live(mind, looks, nxt, trees, start, shape.life, gen, fruits=seed + i, later=later, reborn=again,
                        noise=shape.noise)
            mind = life.pop("body")
            if arm in ARMS:
                life["map"] = known_map(mind, looks, end, life["walked"])
        rows.append(life)
    return summary(rows, shape.life)


def show(name: str, res: dict) -> str:
    trips = lambda bands: " ".join(f"{band}: {r['straight']:.2f} x{r['steps_per_far']:.1f} ({r['n']})"
                                   for band, r in bands.items())
    line = (f"{name:>18} | meals {res['meals']:6.1f} | by third " + " ".join(f"{x:5.1f}" for x in res["thirds"])
            + f" | plan {res['planned']:.2f}, a thought afresh {res['thoughts']:.2f}"
            + (f", toward a way not known {res['sought']:.2f}" if res.get("sought") else "")
            + (f", hops of thought a tick {res['hops']:.0f}" if res.get("hops") else "")
            + f" | ways gone by an eighth of the life {res['early']:.2f}"
            + (f" | cells at the end {res['cells']:.0f} ({min(res['sizes'])}-{max(res['sizes'])}), over the life"
               f" {res['mean_cells']:.0f}; surprised, by eighths: " + " ".join(f"{x:.2f}" for x in res["surprise"])
               if "cells" in res else "")
            + f" | lives with no meal in the last third {sum(x == 0 for x in res['late_per_life'])}"
            + " | trips, straight and steps per step of the shortest road:"
            + f" {trips(res['trips'])} | in the last third: {trips(res['late'])}")
    if "map" in res:
        k = res["map"]
        line += (f" | ways gone {k['gone']:.2f}, right of them {k['right_gone']:.2f}, of the rest"
                 f" {k['right_never']:.2f}; loud {k['loud_gone']:.2f} / {k['loud_never']:.2f}")
    return line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("genomes", nargs="*")
    p.add_argument("--side", type=int, default=6)
    p.add_argument("--walls", type=float, default=0.3)
    p.add_argument("--trees", type=int, default=0, help="0: one to every six rooms")
    p.add_argument("--ticks", type=int, default=0, help="the length of a life; 0: forty to a room")
    p.add_argument("--shift", type=float, default=0.0,
                   help="at the half of a life this share of the walls opens and as many open places close")
    p.add_argument("--reborn", action="store_true",
                   help="a look, with --shift: at the change the body is born again, its memory empty")
    p.add_argument("--alike", type=float, default=0.0,
                   help="this share of the rooms wear the look of another room (no room with a tree among them)")
    p.add_argument("--anyroom", action="store_true",
                   help="with --alike: the rooms with a tree may look like another room too")
    p.add_argument("--noise", type=float, default=0.0,
                   help="eyes that err: the chance, a tick, that a bit of the look the body sees is wrong")
    p.add_argument("--eye", type=int, default=0,
                   help="a wider eye: looks of this many bits (0: the 12 the genome was searched with); the brain"
                        " is grown with as many sensory and output cells, nothing searched again")
    p.add_argument("--trust", type=int, default=0,
                   help="by hand: what the body sees within this many bits of what it said it would see by the way"
                        " it went is taken for that, if that look was seen more often (the yardsticks too)")
    p.add_argument("--sizes", type=int, nargs="*", default=[256])
    p.add_argument("--lives", type=int, default=16)
    p.add_argument("--arm", choices=ARMS, default="thinks")
    p.add_argument("--yardsticks", action="store_true", help="blind, perfect and oracle in the same lands")
    p.add_argument("--doubt", type=int, default=0,
                   help="with --yardsticks, one more: `doubter`, an explorer that no longer knows a way"
                        " it has not gone for this many ticks")
    p.add_argument("--why", action="store_true",
                   help="a look, no exam: after each life, why a thought to a tree finds a road or does not")
    p.add_argument("--depth", type=int, default=24, help="how many hops a thought may go")
    p.add_argument("--budget", type=int, default=256, help="how many rooms a thought may think of")
    p.add_argument("--slack", type=int, default=0, help="bits of the wanted look a thought may get wrong")
    p.add_argument("--mumble", type=float, default=0.0,
                   help="by hand: a copy that says its room more quietly than this is not followed")
    p.add_argument("--curious", type=float, default=0.0,
                   help="by hand: with no road, the way it speaks most quietly of, if under this share of the loudest")
    p.add_argument("--keep", action="store_true",
                   help="by hand: a road thought of is walked with no new thought while every room is as a copy said")
    p.add_argument("--explore", type=float, default=0.0,
                   help="by hand: with no road to the fruit, toward the nearest way a copy speaks quietly of"
                        " (under this share of how loud the brain says the room it stands in)")
    p.add_argument("--sure", action="store_true",
                   help="by hand, with --explore: what a copy says quietly is not believed (no road, and no copy"
                        " goes on from it)")
    p.add_argument("--wave", type=float, default=0.0,
                   help="by hand: a thought of four waves and no copies; the first wave to lie along the wanted"
                        " look's code by more than this (a cosine) gives the way; --depth waves deep")
    p.add_argument("--dreams", type=int, default=0,
                   help="by hand: a thought of this many walks in the dark by ways at random, --depth steps"
                        " long; the first to come upon the wanted look gives its first way and its road"
                        " (with --sure a walk that speaks quietly ends and a new one begins)")
    p.add_argument("--cut", action="store_true",
                   help="by hand, with --dreams: the road a walk gives has its loops cut")
    p.add_argument("--again", action="store_true",
                   help="by hand, with --dreams and --keep: with a road in hand the brain dreams on, on every"
                        " tick, and takes a road to the fruit over one to a way not known, a shorter over a longer")
    p.add_argument("--grow", type=int, nargs="*", default=[],
                   help="by hand, the examiner's clock: the brain, born with --sizes cells, is given cells up"
                        " to each of these sizes at the shares of the life --at")
    p.add_argument("--at", type=float, nargs="*", default=[], help="with --grow: the share of the life for each size")
    p.add_argument("--grows", type=float, default=0.0,
                   help="by hand: the brain gives itself as many cells again when, looking back every 4 ticks per"
                        " cell, it was surprised on more than this share of its late steps; up to --most")
    p.add_argument("--most", type=int, default=0, help="with --grows: the most cells it may give itself")
    p.add_argument("--pace", type=int, default=4, help="with --grows: it looks back every so many ticks per cell")
    p.add_argument("--unscaled", action="store_true",
                   help="growth without making the old wires louder (the off-switch of that part)")
    p.add_argument("--imagery", action="store_true",
                   help="by hand: in thought a copy is shown what it has just said, as if it saw it")
    p.add_argument("--fade", type=float, default=0.0,
                   help="by hand, forgetting: the share of itself every plastic wire loses on a tick the brain sees")
    p.add_argument("--seed", type=int, default=90_000)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.reborn and not a.shift:
        p.error("--reborn is a look at a land that changes: give --shift")
    if a.anyroom and not a.alike:
        p.error("--anyroom is of rooms that look alike: give --alike")
    if a.why and (a.alike or a.noise or a.eye):
        p.error("--why looks at a land of rooms all unlike, seen as they are")
    if a.sure and not a.explore:
        p.error("--sure needs the line --explore draws between loud and quiet")
    if (a.cut or a.again) and not a.dreams:
        p.error("--cut and --again are of a thought of dreams: give --dreams")
    if a.again and not a.keep:
        p.error("--again betters the road in hand: give --keep")
    if len(a.grow) != len(a.at):
        p.error("--grow SIZE ... needs --at SHARE ..., one for each")
    if a.grows and not a.most:
        p.error("--grows needs --most, the size the brain may grow to")
    shape = Land(a.side, a.walls, a.trees, a.ticks, a.shift, a.reborn, a.alike, a.anyroom, a.noise, a.eye)
    think = {"depth": a.depth, "budget": a.budget, "slack": a.slack, "imagery": a.imagery, "mumble": a.mumble,
             "curious": a.curious, "keep": a.keep, "explore": a.explore, "sure": a.sure, "wave": a.wave,
             "dreams": a.dreams, "cut": a.cut, "again": a.again,
             "grow": tuple((round(share * shape.life), size) for share, size in zip(a.at, a.grow)),
             "grows": a.grows, "most": a.most, "pace": a.pace, "scaled": not a.unscaled, "trust": a.trust}
    pilot = "" if a.seed == 90_000 else f".seed{a.seed}"        # not the exam's lands: a look
    # a land not of the default make is named in every record of it
    ground = ((f".walls{a.walls:g}" if a.walls != 0.3 else "") + (f".trees{a.trees}" if a.trees else "")
              + (f".ticks{a.ticks}" if a.ticks else "") + (f".shift{a.shift:g}" if a.shift else "")
              + (".reborn" if a.reborn else "") + (f".alike{a.alike:g}" if a.alike else "")
              + (".anyroom" if a.anyroom else "") + (f".noise{a.noise:g}" if a.noise else "")
              + (f".eye{a.eye}" if a.eye else ""))
    print(f"{shape.side}x{shape.side} rooms ({4 * shape.rooms} ways), {shape.n_trees} trees,"
          f" {shape.life} ticks a life, {a.lives} lives")
    if a.why:
        for path in a.genomes:
            model, task, _ = load(path, still=True)
            for m in a.sizes:
                bands: dict = {}
                for i in range(a.lives):
                    gen = torch.Generator().manual_seed(a.seed + 1000 * shape.side + i)
                    looks, nxt, trees, start = land(task.d_out, shape, gen)
                    with torch.no_grad():
                        mind = Mind(model.grow(m), gen, **think)
                        life = live(mind, looks, nxt, trees, start, shape.life, gen, fruits=a.seed + i)
                        for band, row in why(mind, looks, nxt, trees, life["walked"], gen).items():
                            bands.setdefault(band, []).append(row)
                print(f"{path} {m} cells, {a.lives} lives; pairs of a room and a tree by their shortest road, shares:")
                print(f"{'road':>5} {'pairs':>6} " + " ".join(f"{c:>12}" for c in COLS))
                for band, rows in bands.items():
                    n = sum(r["n"] for r in rows)
                    print(f"{band:>5} {n:>6} " + " ".join(
                        f"{sum(r[c] * r['n'] for r in rows) / n:>12.2f}" for c in COLS), flush=True)
        return
    if a.yardsticks:
        res = {arm: examine(arm, shape, a.lives, seed=a.seed, trust=a.trust) for arm in YARDSTICKS}
        if a.doubt:                             # one more, in a file of its own: an explorer that forgets
            res["doubter"] = examine("doubter", shape, a.lives, seed=a.seed, doubt=a.doubt, trust=a.trust)
        for arm, row in res.items():
            print(show(arm, row))
        with open(f"runs/tissue/world{shape.side}{ground}.yardsticks"
                  + (f".doubt{a.doubt}" if a.doubt else "") + (f".trust{a.trust}" if a.trust else "")
                  + f"{pilot}.json", "w") as f:
            json.dump(res, f)
    tag = (f".world{shape.side}{ground}.{a.arm}" + (f".slack{a.slack}" if a.slack else "")
           + (".imagery" if a.imagery else "") + (f".mumble{a.mumble:g}" if a.mumble else "")
           + (f".budget{a.budget}" if a.budget != 256 else "")
           + (f".wave{a.wave:g}.depth{a.depth}" if a.wave else "")
           + (f".dreams{a.dreams}.depth{a.depth}" if a.dreams else "")
           + (".cut" if a.cut else "") + (".again" if a.again else "")
           + (f".curious{a.curious:g}" if a.curious else "") + (f".explore{a.explore:g}" if a.explore else "")
           + (".sure" if a.sure else "") + (".keep" if a.keep else "") + (f".fade{a.fade:g}" if a.fade else "")
           + (f".grow{'-'.join(map(str, a.grow))}at{'-'.join(f'{x:g}' for x in a.at)}" if a.grow else "")
           + (f".grows{a.grows:g}.most{a.most}" + (f".pace{a.pace}" if a.pace != 4 else "") if a.grows else "")
           + (".unscaled" if a.unscaled else "") + (f".trust{a.trust}" if a.trust else "")
           # sizes other than the default are named too (from 2026-11-16: two runs of one genome at
           # two sizes wrote one file, and the later one took the other's place)
           + ("" if a.sizes == [256] else ".m" + "-".join(map(str, a.sizes))) + pilot)
    for path in a.genomes:
        res = {}
        for m in a.sizes:
            res[m] = examine(a.arm, shape, a.lives, path, m, seed=a.seed, fade=a.fade, **think)
            print(show(f"{path.split('/')[-1][:-3]} {m}", res[m]), flush=True)
        with open(path.rsplit(".", 1)[0] + tag + ".json", "w") as f:
            json.dump({str(m): row for m, row in res.items()}, f)


if __name__ == "__main__":
    main()
