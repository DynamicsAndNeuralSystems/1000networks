"""Class J: social and adaptive networks: who people are, whom they meet, and how each changes the other."""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.optimize import brentq

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import equal_blocks, exact_edges, until_matched

IU = np.triu_indices(N, 1)


def _exact_draw(p, rng, tries=4000):
    """Independent links with probabilities p over the pairs IU, redrawn until there are exactly M."""
    for _ in range(tries):
        hit = np.flatnonzero(rng.random(p.size) < p)
        if hit.size == M:
            return np.stack([IU[0][hit], IU[1][hit]], 1)
    raise ValueError("no draw with exactly M links")


def _bisect(count, lo, hi, reps=6, steps=9):
    """Bisection on a noisy link count that grows with x: finds the parameter that only sets the number of links."""
    for _ in range(steps):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if np.mean([count(x) for _ in range(reps)]) < M else (lo, x)
    return (lo + hi) / 2


# -- choice by similarity ----------------------------------------------------------------------------------------------


@family("J", "social_distance", "Social-distance attachment", 7, order="position", domain="social", tags=dict(communities="partly", clustered="yes", spatial="partly"))
def social_distance(i, rng, S):
    """People have positions on one or more social scales, and know each other with a probability that falls with social distance."""
    alpha, om = [(1.2, (1,)), (1.6, (1,)), (2.2, (1,)), (3.2, (1,)), (2.5, (.5, .5)), (2.5, (.85, .15)), (4, (.4, .3, .3))][i]
    h = rng.random((N, len(om))) * N                                # one person per unit length on every scale
    h = h[np.argsort(h[:, 0])]
    d = [np.abs(h[IU[0], j] - h[IU[1], j]) for j in range(len(om))]

    def prob(lb):
        return sum(w / (1 + (x / math.exp(lb)) ** alpha) for w, x in zip(om, d))
    lb = brentq(lambda y: prob(y).sum() - M, -8, 8)
    f = 2 * math.pi / (alpha * math.sin(math.pi / alpha))
    return Net(_exact_draw(prob(lb), rng), params=dict(homophily=alpha, scale_weights=list(om), length=math.exp(lb), length_infinite_size=8 / f),
               node={f"h{j}": h[:, j] for j in range(len(om))}, pos=h[:, :2] if len(om) > 1 else None)


@family("J", "segregation", "Segregation by rewiring", 6, order="position", domain="social", fragmented=True,
        tags=dict(adaptive="yes", from_dynamics="yes", communities="partly", clustered="partly"))
def segregation(i, rng, S):
    """Links between unlike people are dropped and replaced at random, a little more often the more unlike the two are."""
    name, T = [("one trait, early", 8), ("one trait", 3000), ("two traits", 3000), ("five types", 4), ("five types", 12), ("five types", math.inf)][i]
    dim = 2 if name == "two traits" else 1
    if name == "five types":
        x = equal_blocks(5)[:, None] / 4
    else:
        x = rng.random((N, dim))
        x = x[np.argsort(x[:, 0])]
    X = (x / math.sqrt(dim)).tolist()                               # so that the largest possible distance is 1
    nb = [set() for _ in range(N)]
    E = exact_edges(np.ones((N, N)), rng).tolist()
    for u, v in E:
        nb[u].add(v), nb[v].add(u)
    dist = lambda u, v: math.dist(X[u], X[v])
    # Exact event-driven form of the rule "pick a link; with probability p * distance move one end to a random person":
    # in units of M / p steps, a link of length d is hit at rate d.
    q = [(rng.exponential() / d, j) for j, (u, v) in enumerate(E) if (d := dist(u, v)) > 0]
    heapq.heapify(q)
    R, r, moves = None, 0, 0
    while q and q[0][0] < T:
        t, j = q[0]
        if r % 20000 == 0:
            R, Z = rng.random((20000, 2)).tolist(), rng.exponential(size=20000).tolist()
        (a, b), z = R[r % 20000], Z[r % 20000]
        r += 1
        u, v = E[j] if a < .5 else E[j][::-1]                       # u keeps the link
        w = int(b * N)
        if w != u and w not in nb[u]:                               # an impossible move leaves the link as it was
            nb[u].remove(v), nb[v].remove(u), nb[u].add(w), nb[w].add(u)
            E[j] = [u, w]
            v, moves = w, moves + 1
        d = dist(u, v)
        if d > 0:
            heapq.heapreplace(q, (t + z / d, j))
        else:
            heapq.heappop(q)
    node = {f"trait{j}": x[:, j] for j in range(dim)}
    if name == "five types":
        node["block"] = equal_blocks(5)
    return Net(np.array(E), params=dict(traits=name, duration=T if T < math.inf else "until nothing changes", moves_per_link=moves / M, at_equilibrium=T >= 3000), node=node,
               pos=x if dim == 2 else None, truth=dict(n_blocks=5) if name == "five types" else {})


@family("J", "coevolving_voter", "Coevolving voter model", 9, order="block", domain="social", fragmented=True,
        tags=dict(adaptive="yes", from_dynamics="yes", communities="yes"))
def coevolving_voter(i, rng, S):
    """People either copy a neighbour's opinion or replace a neighbour by someone who already agrees, until every link joins two who agree."""
    phi, gamma = [(.4, 50), (.65, 50), (.72, 50), (.75, 50), (.78, 50), (.85, 50), (.97, 50), (.95, 25), (.95, 100)][i]
    G = N // gamma
    g = rng.integers(G, size=N).tolist()
    camp = [[u for u in range(N) if g[u] == c] for c in range(G)]
    at = [0] * N
    for c in camp:
        for j, u in enumerate(c):
            at[u] = j
    nb = [[] for _ in range(N)]
    for u, v in exact_edges(np.ones((N, N)), rng).tolist():
        nb[u].append(v), nb[v].append(u)
    clash, t = sum(g[u] != g[v] for u in range(N) for v in nb[u]) // 2, 0
    while clash:
        if t % 50000 == 0:
            R = rng.random((50000, 4)).tolist()
            if t > 12_000_000:
                raise ValueError("no consensus in 12000 updates per person")
        a, b, c, d = R[t % 50000]
        t += 1
        u = int(a * N)
        k = len(nb[u])
        if not k:
            continue
        j = int(c * k)
        v = nb[u][j]
        gu, gv = g[u], g[v]
        if b < phi:                                                 # move this link to a random person of the same opinion
            w = camp[gu][int(d * len(camp[gu]))]
            if w != u and w not in nb[u]:
                nb[u][j] = w
                nb[v].remove(u), nb[w].append(u)
                clash -= gu != gv
        elif gu != gv:                                              # adopt this neighbour's opinion
            for x in nb[u]:
                clash += (g[x] == gu) - (g[x] == gv)
            last = camp[gu].pop()
            if last != u:
                camp[gu][at[u]], at[last] = last, at[u]
            at[u] = len(camp[gv])
            camp[gv].append(u)
            g[u] = gv
    size = np.bincount(g, minlength=G)
    rank = np.empty(G, int)
    rank[np.lexsort((np.arange(G), -size))] = np.arange(G)          # nodes in blocks of opinion, largest first
    lab = rank[np.array(g)]
    order = np.argsort(lab, kind="stable")
    new = np.empty(N, int)
    new[order] = np.arange(N)
    e = np.array([(u, v) for u in range(N) for v in nb[u] if u < v])
    return Net(new[e], params=dict(phi=phi, people_per_opinion=gamma, updates_per_person=t / N, consensus=True), node=dict(opinion=lab[order]))


# -- introductions and growth ------------------------------------------------------------------------------------------


@family("J", "triadic_closure", "Acquaintance network by introductions", 3, order="age", domain="social",
        tags=dict(adaptive="yes", from_dynamics="yes", clustered="yes", small_world="yes", heavy_tailed="partly"))
def triadic_closure(i, rng, S):
    """People introduce two of their acquaintances to each other; now and then someone leaves and a newcomer arrives knowing one person."""
    p, burn = 0.0785, 30                                            # p gives 4000 links on average; burn: lifetimes to forget the start
    nb = [[] for _ in range(N)]
    born = list(range(N))
    m, t, B = 0, 0, 40000
    while True:
        if t % B == 0:
            R = rng.random((B, 6)).tolist()
        a, b, c, d, e, f = R[t % B]
        t += 1
        u = int(a * N)
        k = len(nb[u])
        if k < 2:
            v, w = u, int(b * N)
        else:
            x = int(b * k)
            v, w = nb[u][x], nb[u][(x + 1 + int(c * (k - 1))) % k]
        if v != w and w not in nb[v]:
            nb[v].append(w), nb[w].append(v)
            m += 1
        if d < p:
            u, v = int(e * N), int(f * N)
            for w in nb[u]:
                nb[w].remove(u)
            m -= len(nb[u])
            nb[u] = []
            born[u] = N + t
            if v != u:
                nb[u].append(v), nb[v].append(u)
                m += 1
        if m == M and t > burn * N / p:
            break
        if t > 3 * burn * N / p:
            raise ValueError("never exactly 4000 links")
    order = np.argsort(born, kind="stable")
    new = np.empty(N, int)
    new[order] = np.arange(N)
    return Net(new[np.array([(u, v) for u in range(N) for v in nb[u] if u < v])], params=dict(turnover_probability=p, steps=t, lifetimes=t * p / N),
               node=dict(steps_since_arrival=t + N - np.array(born)[order]))


@family("J", "toivonen", "Toivonen social growth", 7, size="stop", order="age", domain="social", tags=dict(growing="yes", clustered="yes", communities="partly"))
def toivonen(i, rng, S):
    """A newcomer meets one or a few people at random, and then some of their friends."""
    mr = [1.05, 1.2, 1.4, 1.7, 2.0, 2.5, 3.2][i]

    def grow(ms):
        nb = [[] for _ in range(N)]
        for u in range(9):                                          # seed: a chain of ten
            nb[u].append(u + 1), nb[u + 1].append(u)
        lo = int(2 * ms)                                            # secondary contacts: uniform on 0..k, k = lo or lo + 1, mean ms
        U = rng.random((N, 1)).tolist()
        for u in range(10, N):
            n = int(mr) + (U[u][0] < mr - int(mr))
            first = rng.choice(u, n, replace=False).tolist()
            got = set(first)
            for v in first:
                k = lo + (rng.random() < 2 * ms - lo)
                n2 = min(int(rng.random() * (k + 1)), len(nb[v]))
                got |= {nb[v][x] for x in (rng.permutation(len(nb[v]))[:n2].tolist() if n2 else ())}
            for v in sorted(got):
                nb[u].append(v), nb[v].append(u)
        return np.array([(u, v) for u in range(N) for v in nb[u] if u < v])

    ms = _bisect(lambda x: len(grow(x)), 4 / mr - 1, 4 / mr - .5, reps=3, steps=6)
    return Net(until_matched(lambda: grow(ms), tol=.003), params=dict(initial_contacts=mr, secondary_contacts=ms), truth=dict(degree_exponent=3 + 2 / ms) if ms > .6 else {}, node=dict(age=np.arange(N)))


@family("J", "popularity_similarity", "Popularity versus similarity", 7, size="stop", order="age", domain="information",
        tags=dict(growing="yes", heavy_tailed="yes", clustered="yes", spatial="partly", communities="partly"))
def popularity_similarity(i, rng, S):
    """Newcomers link to nodes that are old, and so popular, or close to them on a circle of interests: they trade one against the other."""
    gamma, T = [(2.15, 0), (2.5, 0), (3.0, 0), (6.0, 0), (2.5, .4), (2.5, .8), (3.0, .8)][i]
    beta, m = 1 / (gamma - 1), 4
    th = rng.random(N) * 2 * math.pi
    lnt = np.log(np.arange(1, N + 1))
    E = []
    for u in range(1, N):
        gap = np.abs(th[:u] - th[u])
        gap = np.minimum(gap, 2 * math.pi - gap)
        x = beta * lnt[:u] + (1 - beta) * lnt[u] + lnt[u] + np.log(gap / 2)      # hyperbolic distance after fading
        if u <= m:
            pick = np.arange(u)
        elif T == 0:
            pick = np.argpartition(x, m - 1)[:m]
        else:
            R = lnt[u] - math.log(2 * T / math.sin(T * math.pi) * (1 - math.exp(-(1 - beta) * lnt[u])) / (m * (1 - beta)))
            clock = rng.exponential(size=u) * (1 + np.exp(np.minimum((x - R) / T, 600)))   # trying random nodes until m accept
            pick = np.argpartition(clock, m - 1)[:m]
        E += [(v, u) for v in pick.tolist()]
    r = beta * lnt + (1 - beta) * lnt[-1]
    return Net(np.array(E), params=dict(gamma=gamma, popularity_fading=beta, temperature=T, links_per_node=m),
               truth=dict(degree_exponent=gamma, temperature=T), node=dict(age=np.arange(N), angle=th, radius=r),
               pos=np.stack([r * np.cos(th), r * np.sin(th)], 1))


# -- repeated contact: weights are counts or time ----------------------------------------------------------------------


@family("J", "collaboration", "Collaboration network", 9, kind="W", size="stop", order="age", domain="social", fragmented=True,
        tags=dict(growing="yes", clustered="yes", communities="partly"))
def collaboration(i, rng, S):
    """Teams write papers together, mixing newcomers, old hands and old hands' past co-authors; a tie is stronger if the papers had few authors."""
    size, q, mixed = [(3, .1, False), (3, .9, False), (4, .5, True), (5, .1, False), (5, .9, False), (6, .5, True), (7, .1, False), (7, .9, False), (3.5, .97, True)][i]

    def run(p):
        nb, w, n, papers = [], {}, 0, 0
        U, u = rng.random(60000).tolist(), 0
        while n < N:
            k = 2 + int(rng.poisson(size - 2)) if mixed else size
            team, old = [], []
            while len(team) < k:
                if u > 59000:
                    return None
                if n and (n == N or U[u] < p):                      # an old hand
                    pool = nb[old[int(U[u + 1] * len(old))]] if old and U[u + 2] < q else None
                    pool = [x for x in pool if x not in team] if pool else None
                    x = pool[int(U[u + 3] * len(pool))] if pool else int(U[u + 3] * n)
                    if x in team:
                        u += 4
                        continue
                    old.append(x)
                else:
                    x, n = n, n + 1
                    nb.append([])
                u += 4
                team.append(x)
            papers += 1
            for a in range(len(team)):
                for b in range(a):
                    x, y = sorted((team[a], team[b]))
                    if (x, y) not in w:
                        nb[x].append(y), nb[y].append(x)
                        w[x, y] = 0.0
                    w[x, y] += 1 / (len(team) - 1)
        return np.array(list(w)), np.array(list(w.values())), papers

    p = _bisect(lambda x: 1e5 if (o := run(x)) is None else len(o[0]), .01, .95)
    for _ in range(100):
        o = run(p)
        if o is not None and abs(len(o[0]) - M) <= .002 * M:
            break
    else:
        raise ValueError("no run near 4000 links")
    return Net(o[0], o[1], params=dict(team_size=size, mixed_sizes=mixed, incumbent_probability=p, repeat_probability=q, n_papers=o[2]), node=dict(age=np.arange(N)))


@family("J", "activity_driven", "Activity-driven contacts", 9, kind="W", order="degree", domain="social", tags=dict(heavy_tailed="partly", from_dynamics="partly"))
def activity_driven(i, rng, S):
    """At each moment a few people are active and contact others at random, or, with memory, mostly those they already know; contacts are counted."""
    g, m, c = [(2.1, 1, None), (2.8, 5, None), (2.1, 5, None), (2.1, 1, 8), (2.8, 1, 8), (2.1, 1, 2), (2.8, 1, 2), (2.1, 1, .7), (2.8, 1, .7)][i]
    eps = .01                                                       # least activity relative to the greatest
    x = np.sort((eps ** (1 - g) + rng.random(N) * (1 - eps ** (1 - g))) ** (1 / (1 - g)))[::-1]   # density x^-g on [eps, 1]
    eta = min(1.0, 20 / (m * x.sum()))                              # about 20 contacts per step at most, so the count can stop close to 4000
    nb, w, t = [[] for _ in range(N)], {}, 0
    while len(w) < M:
        t += 1
        if t > 400000:
            raise ValueError("4000 links not reached")
        for u in np.flatnonzero(rng.random(N) < eta * x).tolist():
            for _ in range(m):
                k = len(nb[u])
                if c is not None and rng.random() < k / (k + c):
                    v = nb[u][int(rng.random() * k)]
                else:
                    v = int(rng.random() * (N - 1))
                    v += v >= u
                    if c is not None and v in nb[u]:
                        continue
                key = (u, v) if u < v else (v, u)
                if key not in w:
                    nb[u].append(v), nb[v].append(u)
                    w[key] = 0
                w[key] += 1
    return Net(np.array(list(w)), np.array(list(w.values()), float), params=dict(gamma=g, contacts_per_burst=m, memory="none" if c is None else c, eta=eta, steps=t),
               node=dict(activity=eta * x))


HOURS = dict(household=(4.0, .5), daytime=(1.5, .7), community=(.4, .8))      # median hours per day, and spread of the logarithm


@family("J", "synthetic_population", "Households, schools and workplaces", 8, kind="W", size="factor", order="block", domain="social",
        tags=dict(communities="yes", clustered="yes", small_world="yes"))
def synthetic_population(i, rng, S):
    """A small town: everyone in a household knows each other, people meet some of their class or workplace, and a few others at random; weights are hours together."""
    label, sizes, work, share = [("small households, small firms", (.35, .3, .15, .15, .05), 12, .15), ("typical town", (.25, .35, .15, .15, .07, .03), 20, .2),
                                 ("typical town, more mixing", (.25, .35, .15, .15, .07, .03), 20, .5), ("typical town, nearly random", (.25, .35, .15, .15, .07, .03), 20, .85),
                                 ("large households", (.02, .08, .15, .2, .2, .15, .1, .1), 25, .15), ("large employers", (.25, .35, .15, .15, .07, .03), 90, .1),
                                 ("lockdown of schools and offices", (.1, .25, .2, .2, .15, .1), None, 1.0), ("little mixing", (.2, .3, .2, .2, .1), 12, .03)][i]
    hs = []
    while sum(hs) < N:
        hs.append(min(1 + int(rng.choice(len(sizes), p=sizes)), N - sum(hs)))
    house = np.repeat(np.arange(len(hs)), hs)
    first = np.r_[0, np.cumsum(hs)[:-1]]
    pos_in = np.arange(N) - first[house]
    age = np.where(pos_in < 2, rng.integers(20, 90, N), rng.integers(0, 18, N))       # the first two of a household are adults, the rest children
    place = np.full(N, -1)
    kids, adults = np.flatnonzero((age >= 4) & (age < 18)), np.flatnonzero((age >= 18) & (age < 68))
    adults = adults[rng.random(len(adults)) < .8]                   # four adults in five of working age have a job
    kids = kids[np.lexsort((rng.random(len(kids)), age[kids]))]     # classes of about 20, by age
    n = max(1, round(len(kids) / 20))
    place[kids] = np.arange(len(kids)) * n // max(len(kids), 1)
    left, adults = len(adults), rng.permutation(adults)
    while left and work:
        s = min(left, max(3, int(round(rng.lognormal(math.log(work), .5)))))
        place[adults[left - s:left]] = n
        left, n = left - s, n + 1
    H = house[:, None] == house
    D = (place[:, None] == place) & (place[:, None] >= 0) & ~H
    home = np.argwhere(np.triu(H, 1))
    rest = M - len(home)
    n_day = 0 if work is None else round((1 - share) * rest)
    if D.sum() / 2 < n_day:
        raise ValueError("not enough daytime pairs")
    day = exact_edges(D.astype(float), rng, n_day) if n_day else np.zeros((0, 2), int)
    C = ~H & ~D
    com = exact_edges(C.astype(float), rng, rest - n_day)
    w = [rng.lognormal(math.log(h), s, len(e)) for e, (h, s) in zip((home, day, com), HOURS.values())]
    return Net(np.r_[home, day, com], np.concatenate(w), params=dict(town=label, n_households=len(hs), workplace_size=work or 0, community_share=share if work else 1.0,
               links_home=len(home), links_daytime=len(day), links_community=len(com)), node=dict(household=house, daytime_place=place, age=age))
