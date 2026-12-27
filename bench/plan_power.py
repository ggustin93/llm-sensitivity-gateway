"""Design calculations only. No inputs from the benchmark. Python 3.12+."""
import math
import random
from functools import lru_cache

from harness import mcnemar


def lower_tail(n, p):
    """Yield binomial lower-tail probabilities at 0, 1, ... for the design grid."""
    mass = (1 - p) ** n
    cumulative = mass
    yield mass
    for k in range(1, n + 1):
        mass *= (n - k + 1) * p / (k * (1 - p))
        cumulative += mass
        yield cumulative


def recall_power(n):
    """One eligible index request per independent conversation, separately for L3 and secrets."""
    cutoff = -1
    power = 0.
    for k, (null, alt) in enumerate(zip(lower_tail(n, .05), lower_tail(n, .02))):
        if null > .05:
            break
        cutoff, power = k, alt
    return cutoff, power


@lru_cache(maxsize=None)
def rejects(b, c):
    return mcnemar(b, c) <= .05


def simulate(n, only_a, only_b, *, authors=10, icc=0., trials=10000, seed=5):
    """A pair = a whole conversation. Vary direction within discordant pairs by author."""
    if n % authors or not (0 < only_a and 0 < only_b and only_a + only_b < 1 and 0 <= icc < 1):
        raise ValueError("invalid design")
    rng = random.Random(seed)
    q = only_a / (only_a + only_b)
    significant = 0
    for _ in range(trials):
        first = discordant = 0
        for _ in range(authors if icc else 1):
            pairs = rng.binomialvariate(n // authors if icc else n, only_a + only_b)
            direction = q
            if icc:
                concentration = 1 / icc - 1
                direction = rng.betavariate(q * concentration, (1 - q) * concentration)
            first += rng.binomialvariate(pairs, direction)
            discordant += pairs
        significant += rejects(first, discordant - first)
    return significant / trials


def selfcheck():
    assert recall_power(58) == (-1, 0.)
    assert recall_power(59)[0] == 0 and math.isclose(recall_power(59)[1], .98**59)
    assert rejects(0, 6) and not rejects(0, 5)
    assert simulate(100, .02, .08, trials=40) == simulate(100, .02, .08, trials=40)
    assert simulate(600, .01, .09, trials=200) > .95


if __name__ == "__main__":
    import sys
    selfcheck()
    if sys.argv[1:] != ["selfcheck"]:
        print("Hypothetical paired exposure: N, A-only, B-only, author ICC, rejection frequency")
        for n in (100, 300, 600):
            for a, b in ((.02, .08), (.03, .07), (.05, .05)):
                for rho in (0., .1):
                    print(n, a, b, rho, f"{simulate(n, a, b, icc=rho):.1%}")
        print("Hypothetical recall: independent positives per stratum, max misses, power at 98%")
        for n in (59, 100, 300):
            cutoff, power = recall_power(n)
            print(n, cutoff, f"{power:.1%}")
