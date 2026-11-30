'''
Functions for exact distribution
of day in week (or useful for small
sample Benford tests)
'''

import numpy as np
from math import comb

from scipy.special import gammaln


# composition function generated via Claude
def compositions(n, m):
    """
    Calculate all possible compositions of n items into m bins.
    
    A composition is a way of writing n as a sum of m non-negative integers,
    where order matters and zeros are allowed.
    
    Parameters:
    -----------
    n : int
        Total number of items to distribute
    m : int
        Number of bins
        
    Returns:
    --------
    numpy.ndarray
        2D array where each row represents one composition
        Shape: (num_compositions, m)
    """
    if n == 0:
        return np.zeros((1, m), dtype=int)
    if m == 1:
        return np.array([[n]], dtype=int)
    
    # Total number of compositions is C(n+m-1, m-1)
    total_compositions = comb(n + m - 1, m - 1)
    
    # Pre-allocate result array
    result = np.zeros((total_compositions, m), dtype=int)
    
    # Generate compositions using stars and bars method
    idx = 0
    
    def generate_compositions_recursive(remaining_items, remaining_bins, current_composition):
        nonlocal idx
        
        if remaining_bins == 1:
            # Last bin gets all remaining items
            composition = current_composition + [remaining_items]
            result[idx] = composition
            idx += 1
            return
        
        # Try all possible values for current bin (0 to remaining_items)
        for i in range(remaining_items + 1):
            generate_compositions_recursive(
                remaining_items - i, 
                remaining_bins - 1, 
                current_composition + [i]
            )
    
    generate_compositions_recursive(n, m, [])
    return result

def compositions_vectorized(n, m):
    """
    Vectorized version using itertools-style approach with NumPy.
    More efficient for larger values.
    
    Parameters:
    -----------
    n : int
        Total number of items to distribute
    m : int
        Number of bins
        
    Returns:
    --------
    numpy.ndarray
        2D array where each row represents one composition
    """
    if n == 0:
        return np.zeros((1, m), dtype=int)
    if m == 1:
        return np.array([[n]], dtype=int)
    
    # Use stars and bars method with binary representation
    # We need to place m-1 dividers among n+m-1 positions
    total_compositions = comb(n + m - 1, m - 1)
    
    result = np.zeros((total_compositions, m), dtype=int)
    
    # Generate all combinations of divider positions
    from itertools import combinations
    
    positions = list(range(n + m - 1))
    idx = 0
    
    for dividers in combinations(positions, m - 1):
        # Convert divider positions to composition
        dividers = [-1] + list(dividers) + [n + m - 1]
        composition = [dividers[i+1] - dividers[i] - 1 for i in range(m)]
        result[idx] = composition
        idx += 1
    
    return result

def compositions_pure_numpy(n, m):
    """
    Pure NumPy implementation using meshgrid for small cases.
    Most efficient for small n and m.
    """
    if n == 0:
        return np.zeros((1, m), dtype=int)
    if m == 1:
        return np.array([[n]], dtype=int)
    
    # For larger cases, fall back to recursive method
    if n > 10 or m > 6:
        return compositions(n, m)
    
    # Generate all possible values for each bin
    ranges = [np.arange(n + 1) for _ in range(m)]
    
    # Create meshgrid
    grids = np.meshgrid(*ranges, indexing='ij')
    
    # Stack and reshape to get all combinations
    all_combinations = np.stack(grids, axis=-1).reshape(-1, m)
    
    # Filter to only include valid compositions (sum equals n)
    valid_mask = all_combinations.sum(axis=1) == n
    
    return all_combinations[valid_mask]

# Alias for the most efficient general-purpose function
def composition(n, m):
    """
    Main function to calculate compositions. Automatically chooses
    the most efficient method based on input size.
    """
    if n <= 10 and m <= 6:
        return compositions_pure_numpy(n, m)
    else:
        return compositions(n, m)


def gtest(v, p=None):
    """
    Likelihood ratio G test for goodness of fit.

    Calculates the G statistic for testing whether observed counts
    deviate significantly from expected probabilities. This is useful
    for small sample goodness-of-fit testing, such as day-of-week
    analysis or Benford's Law tests.

    Parameters:
    -----------
    v : array-like
        Vector of observed counts in each bin
    p : array-like, optional
        Vector of baseline probabilities. Defaults to equal
        probability across all bins (1/len(v))

    Returns:
    --------
    float
        The G test statistic (likelihood ratio statistic)

    Examples:
    ---------
    >>> # Test if crimes are uniformly distributed across 7 days
    >>> observed = [10, 12, 8, 15, 9, 20, 18]
    >>> g_stat = gtest(observed)

    >>> # Test against specific expected probabilities
    >>> observed = [10, 12, 8, 15, 9, 20, 18]
    >>> expected_p = [0.1, 0.1, 0.1, 0.2, 0.1, 0.2, 0.2]
    >>> g_stat = gtest(observed, expected_p)

    References:
    -----------
    Translated from ptools R package (Wheeler)
    https://github.com/apwheele/ptools
    """
    v = np.asarray(v, dtype=float)
    if p is None:
        p = np.ones(len(v)) / len(v)
    else:
        p = np.asarray(p, dtype=float)

    e = np.sum(v) * p  # expected values
    # r = log(v/e) where v>0 and e>0, else 0
    mask = (v > 0) & (e > 0)
    r = np.zeros_like(v)
    r[mask] = np.log(v[mask] / e[mask])
    g = 2 * np.sum(v * r)
    return g


def kuiper_test(v, p=None):
    """
    Kuiper's V test statistic for goodness of fit.

    Calculates the Kuiper V statistic for testing whether observed counts
    deviate significantly from expected probabilities. This test is particularly
    useful for circular data (e.g., day-of-week patterns) as it is invariant
    to the starting point of the cycle.

    Parameters:
    -----------
    v : array-like
        Vector of observed counts in each bin
    p : array-like, optional
        Vector of baseline probabilities. Defaults to equal
        probability across all bins (1/len(v))

    Returns:
    --------
    float
        The Kuiper V test statistic

    Examples:
    ---------
    >>> # Test if crimes are uniformly distributed across 7 days
    >>> observed = [3, 1, 1, 0, 0, 1, 1]
    >>> v_stat = kuiper_test(observed)

    >>> # Test against specific expected probabilities
    >>> observed = [3, 1, 1, 0, 0, 1, 1]
    >>> expected_p = [1/7] * 7
    >>> v_stat = kuiper_test(observed, expected_p)

    Notes:
    ------
    The V statistic is calculated as:
        V = (D+ + Dm) * (sqrt(n) + 0.155 + 0.24/sqrt(n))

    where D+ is the maximum positive deviation of the empirical CDF
    from the expected CDF, Dm is the maximum proportion in any bin,
    and n is the total count.

    References:
    -----------
    Wheeler, A. P. (2016). Testing Serial Crime Events for Randomness
    in Day-of-Week Patterns with Small Samples. Journal of Investigative
    Psychology and Offender Profiling, 13(2), 148-165.

    Translated from ptools R package (Wheeler)
    https://github.com/apwheele/ptools
    """
    v = np.asarray(v, dtype=float)
    if p is None:
        p = np.ones(len(v)) / len(v)
    else:
        p = np.asarray(p, dtype=float)

    n = np.sum(v)
    u = np.cumsum(p)       # expected CDF
    s = v / n              # proportions
    e = np.cumsum(s)       # empirical CDF
    Dp = np.max(e - u)     # max positive deviation
    Dm = np.max(s)         # max proportion in any bin
    sq_n = np.sqrt(n)
    V = (Dp + Dm) * (sq_n + 0.155 + 0.24 / sq_n)
    return V


def _as_counts(v):
    v = np.atleast_1d(np.asarray(v, dtype=float))
    if v.ndim != 1:
        raise ValueError("counts must be a one-dimensional vector of bin counts")
    return v


def _as_prob(p, m):
    if p is None:
        return np.full(m, 1.0 / m)
    p = np.asarray(p, dtype=float)
    if p.shape != (m,):
        raise ValueError(f"p must have one probability per bin ({m})")
    return p


def _rows(v):
    """(n_rows, m) array from one vector or a matrix of counts."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        return v.reshape(1, -1), True
    if v.ndim != 2:
        raise ValueError("counts must be a vector or a matrix of compositions")
    return v, False


def chi_stat(v, p=None):
    """
    Pearson chi-square statistic for counts in bins.

    Bins with an expected count of 0 contribute 0, matching ptools `chiStat`.
    That lets an alternative distribution put probability 0 on a bin.

    Parameters
    ----------
    v : array-like
        Observed counts, or a matrix with one composition per row.
    p : array-like, optional
        Bin probabilities. Defaults to equal probability.
    """
    v, single = _rows(v)
    p = _as_prob(p, v.shape[1])
    expected = v.sum(axis=1, keepdims=True) * p
    resid = (v - expected) ** 2
    term = np.where(expected > 0, resid / expected, 0.0)
    # Sort before summing so a permutation of the same counts (equal p, or the
    # same multiset of bin contributions) does not split one statistic value
    # across several floats. ptools aggregates on exact equality.
    stat = np.sort(term, axis=1).sum(axis=1)
    return float(stat[0]) if single else stat


def ks_test(v, p=None):
    """
    Kolmogorov-Smirnov statistic as used in ptools.

    D is the larger of the biggest gap between the empirical and expected
    CDFs and the largest single-bin proportion. The second piece is the
    ptools definition (the largest bin share), which is what the small-sample
    Benford example uses.

    Parameters
    ----------
    v : array-like
        Observed counts, or a matrix with one composition per row.
    p : array-like, optional
        Bin probabilities. Defaults to equal probability.
    """
    v, single = _rows(v)
    p = _as_prob(p, v.shape[1])
    n = v.sum(axis=1, keepdims=True)
    if np.any(n <= 0):
        raise ValueError("counts must sum to more than 0")
    expected_cdf = np.cumsum(p)
    share = v / n
    empirical = np.cumsum(share, axis=1)
    dp = np.max(empirical - expected_cdf, axis=1)
    dm = np.max(share, axis=1)
    stat = np.maximum(dp, dm)
    return float(stat[0]) if single else stat


def _g_rows(v, p):
    expected = v.sum(axis=1, keepdims=True) * p
    mask = (v > 0) & (expected > 0)
    contrib = np.zeros_like(v)
    contrib[mask] = v[mask] * np.log(v[mask] / expected[mask])
    # Same reason as chi_stat: sum in a fixed order so equal patterns share a float.
    return 2 * np.sort(contrib, axis=1).sum(axis=1)


def _kuiper_rows(v, p):
    n = v.sum(axis=1)
    if np.any(n <= 0):
        raise ValueError("counts must sum to more than 0")
    share = v / n[:, None]
    empirical = np.cumsum(share, axis=1)
    dp = np.max(empirical - np.cumsum(p), axis=1)
    dm = np.max(share, axis=1)
    sq_n = np.sqrt(n)
    return (dp + dm) * (sq_n + 0.155 + 0.24 / sq_n)


def _statistic_rows(v, p, test):
    if test == "G":
        return _g_rows(v, p)
    if test == "V":
        return _kuiper_rows(v, p)
    if test == "Chi":
        return chi_stat(v, p)
    if test == "KS":
        return ks_test(v, p)
    raise ValueError("test must be 'G', 'V', 'Chi', or 'KS'")


def multinomial_pmf(v, p=None):
    """
    Multinomial probability of counts `v` under probabilities `p`.

    A count of 0 in a bin contributes 1, including a bin whose probability
    is 0 (the R `0^0 = 1` convention in ptools `exactMult`). A positive count
    in a zero-probability bin has probability 0.

    Parameters
    ----------
    v : array-like
        Counts, or a matrix with one composition per row.
    p : array-like, optional
        Bin probabilities. Defaults to equal probability. Not renormalized.
    """
    v, single = _rows(v)
    p = _as_prob(p, v.shape[1])
    n = v.sum(axis=1)
    log_coef = gammaln(n + 1.0) - gammaln(v + 1.0).sum(axis=1)
    log_p = np.full(p.shape, -np.inf)
    positive = p > 0
    log_p[positive] = np.log(p[positive])
    contrib = np.zeros(v.shape)
    counted = v > 0
    contrib[counted] = v[counted] * np.broadcast_to(log_p, v.shape)[counted]
    log_prob = log_coef + contrib.sum(axis=1)
    out = np.exp(log_prob)
    out[~np.isfinite(log_prob)] = 0.0
    return float(out[0]) if single else out


def benford_probs(digits=1):
    """
    Benford probabilities for leading digits.

    For the first digit, P(d) = log10(1 + 1/d) for d = 1..9.
    Only the first digit is implemented.

    Returns
    -------
    numpy.ndarray
        Probabilities for digits 1 through 9.
    """
    if digits != 1:
        raise ValueError("only the first-digit Benford distribution is implemented")
    d = np.arange(1, 10, dtype=float)
    return np.log10(1.0 + 1.0 / d)


def leading_digits(values, levels=range(1, 10)):
    """
    Count leading digits.

    Parameters
    ----------
    values : array-like
        Positive numbers. Zeros and non-finite values are dropped.
        The sign is ignored.
    levels : sequence of int, optional
        Digits to count, in order. Defaults to 1..9.

    Returns
    -------
    numpy.ndarray
        Integer counts, one per level, in the order given.
    """
    x = np.abs(np.asarray(values, dtype=float).ravel())
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return np.zeros(len(list(levels)), dtype=int)
    exponent = np.floor(np.log10(x))
    lead = np.floor(x / np.power(10.0, exponent) + 1e-12).astype(int)
    # 10**k sits on the boundary of log10 and can come out as 10
    bumped = lead == 10
    lead[bumped] = 1
    levels = list(levels)
    return np.array([(lead == digit).sum() for digit in levels], dtype=int)


class AggregateStatistics:
    """Unique statistic values and their exact null probability."""

    def __init__(self, stat, exact_prob, cumprob):
        self.stat = np.asarray(stat, dtype=float)
        self.exact_prob = np.asarray(exact_prob, dtype=float)
        self.cumprob = np.asarray(cumprob, dtype=float)

    def __repr__(self):
        table = np.column_stack([self.stat, self.exact_prob, self.cumprob])
        return "stat  exact_prob  cumprob\n" + np.array2string(table, precision=6)


class SmallSampleResult:
    """
    Exact small-sample goodness-of-fit test.

    `counts`, `exact_prob`, and `stat` are the reference distribution, one
    row per composition of the observed total into the bins, ordered by the
    test statistic. `p_value` is the probability of a statistic at least as
    large as the one observed.
    """

    def __init__(self, counts, exact_prob, stat, probabilities, data, test,
                 test_stat, p_value, aggregate):
        self.counts = counts
        self.exact_prob = exact_prob
        self.stat = stat
        self.probabilities = probabilities
        self.data = data
        self.test = test
        self.test_stat = test_stat
        self.p_value = p_value
        self.aggregate = aggregate

    def __repr__(self):
        n = int(round(float(np.sum(self.data))))
        return (
            f"SmallSampleResult(test={self.test!r}, stat={self.test_stat:.4f}, "
            f"p={self.p_value:.4g}, n={n}, bins={len(self.data)}, "
            f"permutations={len(self.stat)})"
        )

    def __eq__(self, other):
        if not isinstance(other, SmallSampleResult):
            return NotImplemented
        return (
            self.test == other.test
            and np.array_equal(self.data, other.data)
            and np.allclose(self.probabilities, other.probabilities)
            and np.array_equal(self.counts, other.counts)
            and np.allclose(self.exact_prob, other.exact_prob)
            and np.allclose(self.stat, other.stat)
            and np.isclose(self.test_stat, other.test_stat)
            and np.isclose(self.p_value, other.p_value)
            and np.allclose(self.aggregate.exact_prob, other.aggregate.exact_prob)
            and np.allclose(self.aggregate.cumprob, other.aggregate.cumprob)
        )


class PowerResult:
    """Power of a small-sample test at one alternative."""

    def __init__(self, power, alternative, null, alpha, test):
        self.power = power
        self.alternative = alternative
        self.null = null
        self.alpha = alpha
        self.test = test

    def __repr__(self):
        return (
            f"PowerResult(test={self.test!r}, power={self.power:.4f}, "
            f"alpha={self.alpha})"
        )


def _aggregate(stat, exact_prob):
    uniq, inverse = np.unique(stat, return_inverse=True)
    mass = np.bincount(inverse, weights=exact_prob)
    return AggregateStatistics(uniq, mass, np.cumsum(mass)), inverse


def small_sample_test(d, p=None, test="G", cdf=None, max_rows=200_000):
    """
    Exact small-sample test for counts in bins.

    Enumerates every composition of the observed total into the bins, weights
    each one by its multinomial probability, and reads the p-value off that
    reference distribution. Meant for small totals. Ten crimes across seven
    days is 8,008 compositions. A first-digit Benford test of 10 amounts
    (9 bins) is 43,758.

    Parameters
    ----------
    d : array-like
        Observed counts, one per bin. Day-of-week example: [3, 1, 1, 0, 0, 1, 1].
    p : array-like, optional
        Null probabilities, one per bin. Defaults to equal probability.
        For Benford's law use `benford_probs()`.
    test : {'G', 'V', 'Chi', 'KS'}, default 'G'
        'G' likelihood ratio, 'V' Kuiper (circular data, such as day of week),
        'Chi' Pearson chi-square, 'KS' the ptools Kolmogorov-Smirnov statistic.
    cdf : SmallSampleResult, optional
        A previous result with the same n, bins, null, and test. Reuses its
        reference distribution instead of enumerating again.
    max_rows : int, default 200000
        Refuse to enumerate a larger reference distribution.

    Returns
    -------
    SmallSampleResult

    References
    ----------
    Wheeler, A. P. (2016). Testing serial crime events for randomness in
    day-of-week patterns with small samples. Journal of Investigative
    Psychology and Offender Profiling, 13(2), 148-165.

    Nigrini, M. J. (2012). Benford's Law. Wiley.

    Translated from the ptools R package, `small_samptest`.
    https://github.com/apwheele/ptools
    """
    data = _as_counts(d)
    p = _as_prob(p, len(data))
    if not np.isclose(data.sum(), np.round(data.sum())):
        raise ValueError("counts must be whole numbers")
    if np.any(data < 0) or np.any(np.abs(data - np.round(data)) > 1e-8):
        raise ValueError("counts must be non-negative integers")
    data = np.round(data).astype(int)
    n = int(data.sum())
    m = int(len(data))
    if n <= 0:
        raise ValueError("counts must sum to more than 0")
    if cdf is None:
        n_comp = comb(n + m - 1, m - 1)
        if n_comp > max_rows:
            raise ValueError(
                f"{n_comp} compositions for {n} counts in {m} bins exceeds max_rows={max_rows}. "
                "The exact distribution is for small samples."
            )
        counts = compositions_vectorized(n, m)
        exact_prob = multinomial_pmf(counts, p)
        stat = _statistic_rows(counts.astype(float), p, test)
        order = np.argsort(stat, kind="mergesort")
        counts = counts[order]
        exact_prob = exact_prob[order]
        stat = stat[order]
    else:
        counts = np.array(cdf.counts, copy=True)
        exact_prob = np.array(cdf.exact_prob, copy=True)
        stat = np.array(cdf.stat, copy=True)
    test_stat = float(_statistic_rows(data.astype(float).reshape(1, -1), p, test)[0])
    aggregate, _ = _aggregate(stat, exact_prob)
    tail = aggregate.stat >= test_stat
    p_value = float(aggregate.exact_prob[tail].sum())
    return SmallSampleResult(
        counts, exact_prob, stat, p, data, test, test_stat, p_value, aggregate,
    )


def power_alternative(result, p_alt, alpha=0.05):
    """
    Power of a small-sample test against an alternative set of probabilities.

    A composition is rejected when its exact null p-value is below `alpha`.
    Power is the total alternative probability of those compositions. Pass a
    `SmallSampleResult` from `small_sample_test` (it holds the reference
    distribution).

    Parameters
    ----------
    result : SmallSampleResult
    p_alt : array-like
        Alternative probabilities, one per bin. Not renormalized, so a bin
        can have probability 0.
    alpha : float, default 0.05

    Returns
    -------
    PowerResult
    """
    if not isinstance(result, SmallSampleResult):
        raise TypeError("result must be a SmallSampleResult from small_sample_test")
    p_alt = _as_prob(p_alt, result.counts.shape[1])
    alt = multinomial_pmf(result.counts, p_alt)
    aggregate, inverse = _aggregate(result.stat, result.exact_prob)
    # Probability of this statistic or anything larger.
    over = 1.0 - (aggregate.cumprob[inverse] - aggregate.exact_prob[inverse])
    power = float(alt[over < alpha].sum())
    return PowerResult(power, p_alt, result.probabilities, alpha, result.test)
