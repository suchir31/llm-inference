# Workloads
Seeded synthetic, redistributable text is generated in `bench/run.py`. Categories:
unique, shared, multi-turn (text transcript), skewed (85% hot prefix), long-prefill,
long-decode, changing prefixes (`shift`), and overload (increase `--rate`).
No external copyrighted dataset. Identical seeds reproduce prompt hashes across policies.
`--rate 0` is closed loop; positive rate is open loop. Open-loop outstanding work is
bounded at twice concurrency; generator overload is reported rather than silently queued.
