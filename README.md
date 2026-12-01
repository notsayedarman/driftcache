# DriftCache

[![DOI](https://img.shields.io/badge/DOI-10.17605%2FOSF.IO%2FU5AJ7-blue.svg)](https://doi.org/10.17605/OSF.IO/U5AJ7)


Value-priced, drift-aware cache eviction.

## What it is

A cache retention policy that prices active-tier slots by observed demand
value instead of recency or frequency, and re-arbitrates its demand model
through Bayesian online changepoint detection.

    slot_value(i) = demand_rate(i) * ( q_hat(i) * (1 - r_ghost) + c_retr )

## Status

| Component | Status |
|-----------|--------|
| Algebraic core (`--audit`) | **Verified** — matches direct form to 1e-17 |
| Synthetic benchmarks (`base`, `churn`) | **Verified** — all pre-registered bars pass |
| Scale test (`scale`) | **Partially verified** — passes at T=30k, N=1000 |
| Real-trace benchmark (`trace`) | **Unverified** — harness exists, no result yet |

The synthetic world is authored by the maintainer. Read **Scope** before citing.

## Usage

    python3 driftcache.py audit              # verify algebraic core
    python3 driftcache.py smoke              # 3 seeds, sanity check
    python3 driftcache.py base               # base world, 12 paired seeds
    python3 driftcache.py churn              # churn world, 12 paired seeds
    python3 driftcache.py scale 12           # T=30k, N=1000, 12 seeds
    python3 driftcache.py trace PATH.csv     # real-trace benchmark

## Pre-registered bars

| Bar | Claim |
|-----|-------|
| C1 | Base: beats all 7 fixed baselines (Holm α=.05) |
| C2 | Base: captures ≥20% of oracle gap |
| C4 | Churn: mean(driftcache − ttl) ≥ −50 |
| C5 | Churn: beats static ensemble (p<.05) |
| C6 | Churn: oracle gap capture > 0 |

## Scope and limitations

- **Synthetic world authored by the maintainer.** Winning on it is a
  plausibility argument, not evidence.
- **Throughput is not measured.** Wall-clock in the output is Python
  interpreter time, not ns/request in deployment.
- **No real-trace result is published.** Until one exists, this is an
  instrument, not a finding.

## Citation

See `CITATION.cff` or the Zenodo DOI above.

## License

Apache 2.0. See `LICENSE`.

## Author

Sayed Arman — Independent Researcher.
ORCID: https://orcid.org/0009-0002-8352-643X
