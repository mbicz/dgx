# Memory-guard headroom after a worker kill (2026-12-30)

Incident note, not a benchmark: no throughput was measured.

## Setup

`ArcFlash@v1.6.1` (`36bad31b`) + `PACK12` + `PAGE_SORT` + full Markov, `PROFILE=quality`, `PARALLEL=4`,
`POOL_TOKENS=524288`, `VISION=1` on the worker, `MEMGUARD_GIB=1.5`.

## Observed

- Four concurrent `153K–208K`-token agent sessions, vision worker resident at `2.86 GiB` RSS.
- Worker `MemAvailable` stayed under the floor for `4,047 ms` (sample `1,334 MiB`, low `1,256 MiB`); memguard killed rank 1.
  NVRM logged `NV_ERR_NO_MEMORY` the same second. modeld had the lane ready again in about two minutes.
- `16` other dips that day recovered on their own. The head logged none.

## Staged change (effective at the next launch)

| Knob | Before | After |
|---|---|---|
| `MEMGUARD_HOLD_S` | `4` | `10` |
| `FLOOR_HARD_GIB` | `1.4` | `1.8` |
| `PF_WS_FLOOR_GIB` | `1.4` | `2.0` |
| `GRAPH_FLOOR_GIB` | `3.5` | `4.0` |
| `GRAPHS_MAX` | `48` | `32` |
| `SESSION_RESIDENT_GIB` | `1.0` | `0.25` |
| `VISION_IDLE_UNLOAD_S` | `10` | `5` |

## Limits

`DRY_RUN=1 ./start.sh` accepts the values. They have not been run under the load that caused the kill,
and performance has not been re-measured. Upstream comments-only PR:
[wojo/ArcFlash#5](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/pull/5).
