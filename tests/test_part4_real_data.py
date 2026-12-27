"""Part 4: the S&P 500 in 2017 and in early 2020. Skipped, with a reason, if `make data` was not run."""
import numpy as np
import pytest

import realdata as rd
import theory

pytestmark = pytest.mark.skipif(not (rd.DATA / "SP500.csv").exists(), reason="run `make data` first")


@pytest.fixture(scope="module")
def sales():
    return {name: rd.study(*span) for name, span in rd.periods().items()}


def test_prices_are_the_real_ones():
    # Published S&P 500 closes: record high of 19 Feb 2020, the 16 Mar crash, and the 23 Mar low.
    dates, px = rd.load()[:2]
    known = {"2020-02-19": 3386.15, "2020-03-16": 2386.13, "2020-03-23": 2237.40}
    assert {d: px[list(dates).index(d)] for d in known} == known


def test_a_period_the_prices_do_not_cover_is_skipped_with_a_warning(monkeypatch):
    dates, px, rate_dates, rates = rd.load()
    monkeypatch.setattr(rd, "load", lambda: (dates[dates > "2017-06"], px[dates > "2017-06"], rate_dates, rates))
    with pytest.warns(UserWarning, match="2017.*skipped"):
        assert list(rd.periods()) == list(rd.PERIODS)[1:]


def test_volatility_and_rate_use_no_future_data():
    dates, px, rate_dates, rates = rd.load()
    i = list(dates).index("2020-02-20")
    before = rd.known_on(i, dates, px, rate_dates, rates)
    scrambled, later = px.copy(), rates.copy()
    scrambled[i + 1:] *= 5
    later[rate_dates >= dates[i]] = 9.99
    assert rd.known_on(i, dates, scrambled, rate_dates, later) == before


def test_pnl_matches_a_ledger_on_real_prices(sales):
    for group in sales.values():
        for s in group:
            y = [theory.bs_delta(s.S[k], 100, rd.T * (1 - k / rd.LIFE), s.rate, s.vol) for k in range(rd.LIFE)]
            wealth = theory.cash_account(s.S, y, 100, rd.T, s.rate, theory.bs(100., 100, rd.T, s.rate, s.vol), 0.0, True, -1)
            assert s.pnl * np.exp(s.rate * rd.T) == pytest.approx(wealth, abs=1e-10)


def test_sign_of_large_results_follows_the_volatility_surprise(sales):
    # A seller is short gamma: loses when realised volatility beats the volatility charged. Only
    # clear surprises (a factor of 1.5 either way) are tested; near a tie, timing decides the sign.
    for s in sum(sales.values(), []):
        if s.realised > 1.5 * s.vol:
            assert s.pnl < 0, s.date
        if s.realised < s.vol / 1.5:
            assert s.pnl > 0, s.date
