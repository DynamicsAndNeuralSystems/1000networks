"""Class D: is each lattice the lattice it claims to be, and is the disorder the right kind of disorder?"""
from itertools import product

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components, shortest_path

from n1000 import M, N
from n1000.build import generate
from n1000.families import D_lattice as D
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("D")


def nets(key):
    return [generate(F[f"D.{key}"], i)[0] for i in range(F[f"D.{key}"].n)]


def pairs(e):
    return set(map(tuple, np.sort(e, 1).tolist()))


def ring_distance(e):
    d = np.abs(e[:, 0] - e[:, 1])
    return np.minimum(d, N - d)


def spectrum(net):
    return np.linalg.eigvalsh(net.matrix().toarray())


def test_eight_neighbour_spectra():
    """A lattice with step vectors s has eigenvalues sum_s 2 cos(k.s) over its reciprocal lattice: this fixes the lattice."""
    def bloch(shape, steps):
        k = 2 * np.pi * np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), -1).reshape(-1, len(shape))
        return np.sort((2 * np.cos(k @ np.array(steps).T)).sum(1))
    def bcc(shape):
        k = np.pi * np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), -1).reshape(-1, 3)
        return np.sort(np.outer((8, -8), np.cos(k).prod(1)).ravel())
    knight = [(1, 2), (2, 1), (1, -2), (2, -1)]
    king = [(1, 0), (0, 1), (1, 1), (1, -1)]
    want = [bloch((5, 200), king), bloch((25, 40), king), bloch((25, 40), [(1, 0), (0, 1), (2, 0), (0, 2)]), bloch((25, 40), knight),
            bloch((10, 10, 10), [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1)]), bcc((5, 10, 10)), bloch((5, 5, 5, 8), np.eye(4)),
            bcc((5, 5, 20)), bcc((2, 10, 25)), bloch((8, 125), knight), bcc((2, 5, 50)), bcc((2, 2, 125))]
    for net, w in zip(nets("eight_neighbour"), want, strict=True):
        assert np.allclose(spectrum(net), w, atol=1e-8), net.params
        A = net.matrix().toarray()
        assert np.trace(A @ A @ A) / (N * 8 * 7) == pytest.approx(net.truth["expected_clustering"])


def test_thin_lattices_have_long_distances_and_no_triangles():
    far = [shortest_path(net.matrix(), unweighted=True)[0].max() for net in nets("eight_neighbour")[7:]]
    assert far == [20, 25, 32, 50, 125]                               # the body-centred ones: half the way round the longest side, two steps per cell
    assert all(net.truth["expected_clustering"] == 0 for net in nets("eight_neighbour")[7:])


def test_circulant_gap_and_steps():
    gaps = []
    for net in nets("circulant"):
        assert set(ring_distance(net.edges)) == set(net.params["steps"])
        assert 8 - spectrum(net)[-2] == pytest.approx(net.truth["spectral_gap"], abs=1e-5)
        gaps.append(net.truth["spectral_gap"])
    assert gaps == sorted(gaps) and gaps[0] < .002 and gaps[-1] > 1


def test_watts_strogatz_rewires_a_share_p_and_keeps_one_end():
    ring = pairs(D.torus((N,), [(1,), (2,), (3,), (4,)]))
    for net in nets("watts_strogatz"):
        p, moved = net.params["p"], M - len(ring & pairs(net.edges))
        assert abs(moved - M * p) < 5 * np.sqrt(M * p) + 1
        assert net.degrees().min() >= 4                               # every node keeps the near ends of its own four links
        A = net.matrix().toarray()
        k = net.degrees()
        assert np.trace(A @ A @ A) / (k * (k - 1)).sum() == pytest.approx(net.truth["expected_clustering"], abs=.03)


def test_newman_watts_keeps_the_ring_and_adds_uniform_shortcuts():
    for net in nets("newman_watts"):
        r, d = net.params["reach"], ring_distance(net.edges)
        assert all((d == j).sum() == N for j in range(1, r + 1))
        far = d[d > r]
        assert len(far) == M - r * N and far.mean() == pytest.approx((r + 501) / 2, abs=5 * 145 / np.sqrt(len(far)))


def test_lattice_rewired_share():
    for net in nets("lattice_rewired"):
        base = pairs(D._eight(net.params["lattice"])[0])
        moved, want = M - len(base & pairs(net.edges)), M * net.params["p"]
        assert abs(moved - want) < 5 * np.sqrt(want)


def test_kleinberg_long_links_follow_the_power():
    d = D.torus_distance((25, 40))
    for net in nets("kleinberg"):
        a, L = net.params["alpha"], d[net.edges[:, 0], net.edges[:, 1]]
        assert (L == 1).sum() == 2 * N                                # the grid is intact
        x = np.log(d[0][d[0] > 1])
        w = np.exp(-a * x)
        mean, sd = (w * x).sum() / w.sum(), np.sqrt((w * x * x).sum() / w.sum() - ((w * x).sum() / w.sum()) ** 2)
        assert abs(np.log(L[L > 1]).mean() - mean) < 5 * sd / np.sqrt(2 * N) + (.12 if a > 2.5 else .02)    # steep powers run out of near targets


def test_long_range_percolation_lengths():
    """Link counts at each distance against 1 - exp(-beta d^-s), with beta set by the total."""
    x = np.arange(2, 501.)
    n = np.where(x == 500, 500, 1000)
    for net in nets("long_range_percolation"):
        s, d = net.params["s"], ring_distance(net.edges)
        assert (d == 1).sum() == N
        lo, hi = 1e-9, 1e9
        for _ in range(200):
            b = np.sqrt(lo * hi)
            lo, hi = (b, hi) if (n * -np.expm1(-b * x ** -s)).sum() < M - N else (lo, b)
        want = n * -np.expm1(-b * x ** -s)
        got = np.bincount(d, minlength=501)[2:]
        for part in (x <= 4, (x > 4) & (x <= 30), x > 30):
            assert abs(got[part].sum() - want[part].sum()) < 5 * np.sqrt(want[part].sum()) + 1, s


def test_diluted_lattices():
    for net, (name, gone, shape, steps, checker, _, _) in zip(nets("diluted_lattice"), D.DILUTED):
        z, k = net.params["coordination"], net.degrees()
        x = D.sites(shape)
        x = x[x.sum(1) % 2 == 0] if checker else x
        whole = D.torus(shape, steps, x)
        assert len(whole) == len(x) * z // 2 and (np.bincount(whole.ravel()) == z).all()          # the parent lattice is z-regular
        q = 8 / z
        assert k.var() == pytest.approx(z * q * (1 - q), rel=.25), name       # binomial thinning, whichever is removed
        if gone == "links":
            assert pairs(net.edges) <= pairs(whole)


def test_site_dilution_is_induced():
    """Every surviving pair of neighbouring sites is linked, and nothing else (checked from the coordinates)."""
    net = nets("diluted_lattice")[3]
    x = np.rint(net.pos @ np.linalg.inv(D.SKEW)).astype(int)
    d = x[:, None] - x[None]
    L = np.full((N, N), np.inf)
    for w in product((-1, 0, 1), repeat=2):                           # nearest periodic image in the skewed plane
        L = np.minimum(L, (((d + np.array(w) * (45, 50)) @ D.SKEW) ** 2).sum(-1))
    assert ((L > 0) & (L < 4.01)).sum() == 2 * net.m


def test_bond_switching():
    base, D2, kept, energy = pairs(D.bcc()[0]), D.bcc_displacement(), [], []
    for net in nets("bond_switched"):
        T, e = net.params["temperature"], net.edges
        kept.append(len(base & pairs(e)) / M)
        energy.append(D2[e[:, 0], e[:, 1]].mean())
        if T > .8:                                                    # at equilibrium the mean energy drift of the chain is zero
            rng = rng_for("t", T)
            nb = [np.r_[e[e[:, 0] == u, 1], e[e[:, 1] == u, 0]] for u in range(N)]
            drift = []
            for b, r1, r2, r3 in zip(rng.integers(N, size=60000), *rng.integers(8, size=(3, 60000))):
                c = nb[b][r1]
                a, d = nb[b][r2], nb[c][r3]
                if a == c or d == b or a == d or a in nb[c] or d in nb[b]:
                    continue
                dE = D2[a, c] + D2[b, d] - D2[a, b] - D2[c, d]
                drift.append(dE * min(1, np.exp(-dE / T)))
            assert abs(np.mean(drift)) < .06 * np.mean(np.abs(drift))
    assert kept == sorted(kept, reverse=True) and kept[0] > .8 and kept[-1] < .1
    assert energy == sorted(energy)


def test_polycrystal_grains_are_turned_square_lattices():
    share = []
    for net in nets("polycrystal")[:3]:
        x, g, e = net.pos, net.node["block"], net.edges
        d = x[e[:, 1]] - x[e[:, 0]]
        d -= np.rint(d)
        L = np.linalg.norm(d, axis=1)
        side = (L < 1.2 * np.median(np.sort(L)[: M // 2])) & (g[e[:, 0]] == g[e[:, 1]])      # sides of the squares, not diagonals
        z = np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))
        for c in range(g.max() + 1):
            if (side & (g[e[:, 0]] == c)).sum() > 20:
                assert abs(z[side & (g[e[:, 0]] == c)].mean()) > .9            # below 1 because of thermal noise, and where a grain meets itself around the box
        share.append((g[e[:, 0]] != g[e[:, 1]]).mean())
        assert len(np.unique(g)) == net.params["n_grains"]
        assert 1.45 < net.params["cutoff_in_spacings"] < 2.0          # beyond the diagonal, short of the second neighbour
    assert share == sorted(share)


def test_quasicrystals_tile_the_torus():
    """Angles add up to a full turn at every vertex and the tiles exactly fill the cell."""
    for n, g in D.STARS.items():
        phase = rng_for("t", n).random(n)
        if n % 2:
            phase[-1] = -((-1.0) ** np.arange(n - 1) * phase[:-1]).sum()
        tile, x, B = D.multigrid(g, phase)
        assert len(tile) == len(x)                                    # Euler: V - E + F = 0 with E = 2F
        turn, area = np.zeros(len(x)), 0
        for c in range(4):
            a, b = x[tile[:, (c + 1) % 4]] - x[tile[:, c]], x[tile[:, (c - 1) % 4]] - x[tile[:, c]]
            a, b = [(v.T - B @ np.rint(np.linalg.solve(B, v.T))).T for v in (a, b)]
            assert np.allclose(np.linalg.norm(a, axis=1), 1)
            cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            np.add.at(turn, tile[:, c], np.arctan2(np.abs(cross), (a * b).sum(1)))
            area += np.abs(cross).sum() / 4
        assert np.allclose(turn, 2 * np.pi) and area == pytest.approx(abs(np.linalg.det(B)))
    for net in nets("quasicrystal"):
        assert net.m >= .998 * M and net.truth["n_natural"] - N <= 3
        assert (net.degrees() % 2 == 0).mean() > .95                  # a vertex in v tiles has v sides and v diagonals


def test_one_way_lattices():
    from n1000.qc import facts
    for net in nets("oriented_lattice"):
        e, rule = net.edges, net.params["rule"]
        out = np.bincount(e[:, 0], minlength=N)
        assert pairs(e) == pairs(D.torus((20, 50), D.KING))
        strong = connected_components(net.matrix(), directed=True, connection="strong")[0]
        if rule in ("all the same way", "alternating streets", "closed tours"):
            assert (out == 4).all() and strong == 1                   # balanced and connected, so every street can be driven back
        elif rule == "coin flips":
            assert out.var() == pytest.approx(2, abs=.45)
        elif rule == "downhill":
            h = net.node["height"]
            assert facts(net)["acyclic"] and (h[e[:, 0]] > h[e[:, 1]]).all()
        elif rule == "vortices":
            assert .02 < 1 - connected_components(net.matrix(), directed=True, connection="strong")[0] / N < 1
        if rule == "alternating streets":
            A = net.matrix().toarray()
            i = np.arange(N).reshape(20, 50)
            along = A[i, np.roll(i, -1, 0)]                           # +x steps in each street
            assert (along == along[:1]).all() and (along[:, ::2] != along[:, 1::2]).all()


def test_long_links_shorten_paths():
    L = [shortest_path(n.matrix(), unweighted=True).mean() for n in nets("watts_strogatz")]
    assert L[0] > 5 * L[-1]


def test_percolation_clusters_link_all_pairs_in_reach():
    """Links worked out again from the coordinates: an odd step of an allowed length, taken round the pipe where there is one."""
    lengths = [{1, 3}, {1, 5, 9}, {1, 5, 9}, {1, 5}, {1, 5}]
    for net, L in zip(nets("percolation_cluster"), lengths):
        x = net.pos.astype(int)
        d = x[:, None] - x[None]
        if (w := net.params["circumference"]):
            d[..., 0] = (d[..., 0] + w // 2) % w - w // 2
        ok = np.isin((d ** 2).sum(-1), sorted(L)) & (d.sum(-1) % 2 == 1)
        if net.params["cluster"] == "invasion, cubic lattice":
            ok &= (d == 0).any(-1)
        assert (ok == (net.matrix().toarray() > 0)).all()
        near = (np.abs(d).sum(-1) == 1) & np.tri(N, k=-1, dtype=bool)
        assert near.any(1)[1:].all()                                  # every site touched an earlier one when it joined


def test_invasion_finds_the_threshold_and_eden_does_not():
    """Invasion lets in numbers up to the site percolation threshold and hardly any above it; its clusters are fractal."""
    from n1000.families.D_lattice import grow_cluster
    for dim, pc, fractal in ((2, .5927, 91 / 48), (3, .3116, 2.52)):
        sizes, high, R = np.geomspace(100, 4000, 8).astype(int), [], []
        for j in range(25):
            x, v = grow_cluster(dim, rng_for("t", "invade", dim, j), n=4000)
            high.append((v[500:] > pc + .03).mean())
            R.append([np.sqrt(((x[:s] - x[:s].mean(0)) ** 2).sum(1).mean()) for s in sizes])
        assert np.mean(high) < .03
        assert (v < pc - .03).mean() > .6
        assert 1 / np.polyfit(np.log(sizes), np.log(np.mean(R, 0)), 1)[0] == pytest.approx(fractal, abs=.2)
    x, _ = grow_cluster(3, rng_for("t", "eden"), "Eden", n=20000)     # compact: the ragged surface matters less and less, and a solid ball is left
    spread = lambda n: np.sqrt(((x[:n] - x[:n].mean(0)) ** 2).sum(1).mean()) / (np.sqrt(3 / 5) * (3 * n / (4 * np.pi)) ** (1 / 3))
    assert spread(20000) < 1.1 < spread(1000) < .8 * np.mean(R, 0)[-1] / (np.sqrt(3 / 5) * (3 * 4000 / (4 * np.pi)) ** (1 / 3))


def test_eden_picks_the_edge_uniformly():
    """The second site after the seed is any of 4; the third any of the 6 sites that then touch the pair."""
    from collections import Counter
    from n1000.families.D_lattice import grow_cluster
    rng = rng_for("t", "eden2")
    third = Counter()
    for _ in range(6000):
        x = grow_cluster(2, rng, "Eden", n=3)[0]
        s = x[1]
        third[tuple((x[2] @ s, x[2] @ (-s[1], s[0])))] += 1            # seen with the second site to the right
    assert len(third) == 6 and max(abs(c - 1000) for c in third.values()) < 5 * np.sqrt(1000 * 5 / 6)


def test_correlated_rock_makes_thicker_clusters():
    from n1000.families.D_lattice import cluster_links, grow_cluster, odd_steps
    near = odd_steps(2, {1})
    a, b = (np.mean([len(cluster_links(grow_cluster(2, rng_for("t", s, j), smooth=s)[0], near)) for j in range(8)]) for s in (0, 1.0))
    assert b > 1.15 * a
