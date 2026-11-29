# Traces

Not committed with trace data. Traces are large and many have redistribution terms.

## Where to get traces

- **cacheMon** — 8,000+ traces, Python package: `pip install cachemon`
  https://github.com/cacheMon/cacheMon
- **CMU PDL** — classical set, usage agreement required:
  https://ftp.pdl.cmu.edu/pub/datasets/
- **libCacheSim** — small reference traces:
  https://github.com/1a1a11a/libCacheSim

## Format

CSV, one request per line: `timestamp,item_id`

## Run

    python3 driftcache.py trace /path/to/trace.csv --latex

Do not redistribute traces from CMU or cacheMon with this repository.