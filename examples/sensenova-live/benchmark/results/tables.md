# Generated benchmark tables

All latencies are in milliseconds. Scene quantiles are conditional on a correct answer arriving before the scene ends. The completion rates use all planned transitions. The deadline column uses the actual scene boundary, including any time lost before the first frame was sent.

| GPU | Sessions / starts | Scenes | Correct by 500 ms | Correct by 1 s | Correct by deadline | Usable decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | 6 / 2 | 192 | 98.4% | 100.0% | 100.0% | 3.52 |
| RTX PRO 6000 | 6 / 2 | 192 | 21.4% | 71.9% | 100.0% | 2.27 |

| GPU | Timing | N | p50 | p95 | p99 | p99 sample rule | Top-tail sessions / starts |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| B200 | Server step | 1896 | 170.1 | 174.1 | 175.5 | Met | 4 / 2 |
| B200 | Frame to decision | 1896 | 285.2 | 310.7 | 313.7 | Met | 4 / 2 |
| B200 | Scene catch-up | 192 | 387.3 | 484.8 | 520.9 | Limited | 2 / 1 |
| RTX PRO 6000 | Server step | 1374 | 166.9 | 758.3 | 811.0 | Met | 4 / 2 |
| RTX PRO 6000 | Frame to decision | 1374 | 416.6 | 1022.6 | 1103.9 | Met | 3 / 2 |
| RTX PRO 6000 | Scene catch-up | 192 | 596.0 | 1522.4 | 1702.5 | Limited | 2 / 1 |

The p99 sample rule requires at least 1,000 observations, four sessions, and observations at or above the percentile from at least two sessions on two instance starts. A value marked Limited is descriptive, even if finite.

| GPU | Start | Runs | Correct by deadline | Usable/s | Server p50 / p95 / p99 | Server steps >400 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B200 | start-01-b200 | 3 | 100.0% | 3.52 | 168.5 / 171.2 / 173.6 | 0 |
| B200 | start-03-b200 | 3 | 100.0% | 3.53 | 171.4 / 174.6 / 176.2 | 0 |
| RTX PRO 6000 | start-02-rtx | 3 | 100.0% | 2.27 | 171.4 / 715.2 / 806.0 | 158 |
| RTX PRO 6000 | start-04-rtx | 3 | 100.0% | 2.26 | 161.2 / 787.6 / 817.1 | 148 |

| GPU | Metric | Estimate | Within-start session bootstrap 95% interval | Leave-one-start-out range |
| --- | --- | ---: | ---: | ---: |
| B200 | usable per second | 3.5 | 3.5–3.5 | 3.5–3.5 |
| B200 | within 500 ms | 98.4% | 98.4%–98.4% | 96.9%–100.0% |
| B200 | within 1000 ms | 100.0% | 100.0%–100.0% | 100.0%–100.0% |
| B200 | within 2500 ms | 100.0% | 100.0%–100.0% | 100.0%–100.0% |
| B200 | step ms p50 | 170.1 | 169.9–170.4 | 168.5–171.4 |
| B200 | step ms p95 | 174.1 | 173.1–174.5 | 171.2–174.6 |
| B200 | step ms p99 | 175.5 | 174.7–176.7 | 173.6–176.2 |
| B200 | frame ms p50 | 285.2 | 277.7–287.1 | 282.4–286.2 |
| B200 | frame ms p95 | 310.7 | 308.3–311.7 | 310.6–310.7 |
| B200 | frame ms p99 | 313.7 | 311.7–315.1 | 313.2–314.4 |
| B200 | scene ms p50 | 387.3 | 376.0–389.1 | 387.2–388.3 |
| B200 | scene ms p95 | 484.8 | 473.5–487.2 | 478.0–489.1 |
| B200 | scene ms p99 | 520.9 | 500.3–678.8 | 487.2–678.8 |
| RTX PRO 6000 | usable per second | 2.3 | 2.1–2.5 | 2.3–2.3 |
| RTX PRO 6000 | within 500 ms | 21.4% | 14.6%–27.1% | 19.8%–22.9% |
| RTX PRO 6000 | within 1000 ms | 71.9% | 60.4%–83.3% | 70.8%–72.9% |
| RTX PRO 6000 | within 2500 ms | 100.0% | 100.0%–100.0% | 100.0%–100.0% |
| RTX PRO 6000 | step ms p50 | 166.9 | 159.8–170.3 | 161.2–171.4 |
| RTX PRO 6000 | step ms p95 | 758.3 | 704.0–801.0 | 715.2–787.6 |
| RTX PRO 6000 | step ms p99 | 811.0 | 795.7–839.3 | 806.0–817.1 |
| RTX PRO 6000 | frame ms p50 | 416.6 | 404.1–431.1 | 416.3–416.9 |
| RTX PRO 6000 | frame ms p95 | 1022.6 | 960.8–1062.2 | 983.5–1050.1 |
| RTX PRO 6000 | frame ms p99 | 1103.9 | 1051.5–1127.1 | 1067.6–1108.8 |
| RTX PRO 6000 | scene ms p50 | 596.0 | 574.4–756.8 | 579.9–608.9 |
| RTX PRO 6000 | scene ms p95 | 1522.4 | 1389.5–1593.6 | 1481.5–1593.6 |
| RTX PRO 6000 | scene ms p99 | 1702.5 | 1658.1–1896.1 | 1630.1–1896.1 |

| GPU | Matched decisions | Correct on time | Incorrect on time | Late | Incorrect and late | Unmatched all / measured | Duplicates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | 1896 | 1692 | 2 | 202 | 0 | 0 / 0 | 0 |
| RTX PRO 6000 | 1374 | 1089 | 3 | 282 | 0 | 0 / 0 | 0 |

| GPU | Scenes correct on time | Correct only after deadline | Incorrect only | Missing | No frame sent |
| --- | ---: | ---: | ---: | ---: | ---: |
| B200 | 192 | 0 | 0 | 0 | 0 |
| RTX PRO 6000 | 192 | 0 | 0 | 0 | 0 |

A late decision is matched to a scene that ended before it reached the client. Incorrect and late overlaps Late. A missing scene has submitted frames and no matched decision by the end of trace collection. Frame sampling means many submitted frames never receive a decision by design. The reported decision counts exclude known warm-up frames, except that Unmatched all and Duplicates cover the entire session.

## Per-session results

| GPU | Start / seed | Main scenes | Within 500 ms / 1 s / deadline | Matched N | Usable/s | Model p50 / p95 / p99 | Frame p50 / p95 / p99 | Scene p50 / p95 / p99 | Late / incorrect / unmatched | >400 ms steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | start-01-b200 / seed 1201 | 32 | 96.9% / 100.0% / 100.0% | 316 | 3.51 | 168.7 / 172.4 / 174.0 | 287.9 / 312.1 / 318.8 | 376.0 / 498.5 / 500.3 | 35 / 0 / 0 | 0 |
| B200 | start-01-b200 / seed 1202 | 32 | 96.9% / 100.0% / 100.0% | 316 | 3.51 | 168.4 / 170.8 / 172.1 | 287.0 / 310.4 / 313.7 | 358.5 / 489.1 / 678.8 | 34 / 1 / 0 | 0 |
| B200 | start-01-b200 / seed 1203 | 32 | 96.9% / 100.0% / 100.0% | 316 | 3.52 | 168.4 / 170.7 / 172.3 | 275.6 / 305.7 / 306.6 | 387.2 / 473.5 / 520.9 | 33 / 1 / 0 | 0 |
| RTX PRO 6000 | start-02-rtx / seed 1201 | 32 | 25.0% / 56.2% / 100.0% | 208 | 2.02 | 173.3 / 802.4 / 873.8 | 434.0 / 1055.3 / 1160.6 | 865.0 / 1529.9 / 1597.0 | 45 / 1 / 0 | 63 |
| RTX PRO 6000 | start-02-rtx / seed 1202 | 32 | 18.8% / 65.6% / 100.0% | 227 | 2.27 | 169.7 / 710.6 / 796.9 | 413.9 / 968.2 / 1031.3 | 788.7 / 1522.4 / 1630.1 | 45 / 0 / 0 | 55 |
| RTX PRO 6000 | start-02-rtx / seed 1203 | 32 | 25.0% / 90.6% / 100.0% | 251 | 2.52 | 172.4 / 698.4 / 783.3 | 404.7 / 945.0 / 1041.3 | 586.2 / 1310.4 / 1481.5 | 49 / 0 / 0 | 40 |
| B200 | start-03-b200 / seed 1204 | 32 | 100.0% / 100.0% / 100.0% | 316 | 3.52 | 172.2 / 175.2 / 177.3 | 281.8 / 311.8 / 314.7 | 389.1 / 474.9 / 487.2 | 34 / 0 / 0 | 0 |
| B200 | start-03-b200 / seed 1205 | 32 | 100.0% / 100.0% / 100.0% | 316 | 3.54 | 171.3 / 174.5 / 175.5 | 287.1 / 311.2 / 313.6 | 367.7 / 484.8 / 486.9 | 33 / 0 / 0 | 0 |
| B200 | start-03-b200 / seed 1206 | 32 | 100.0% / 100.0% / 100.0% | 316 | 3.54 | 170.9 / 174.2 / 174.8 | 278.4 / 307.7 / 309.5 | 359.9 / 478.0 / 478.7 | 33 / 0 / 0 | 0 |
| RTX PRO 6000 | start-04-rtx / seed 1204 | 32 | 31.2% / 56.2% / 100.0% | 202 | 1.96 | 168.5 / 803.8 / 817.1 | 428.1 / 1075.4 / 1110.0 | 653.2 / 1695.2 / 1702.5 | 45 / 0 / 0 | 61 |
| RTX PRO 6000 | start-04-rtx / seed 1205 | 32 | 6.2% / 71.9% / 100.0% | 228 | 2.20 | 165.4 / 786.1 / 839.3 | 436.8 / 1054.1 / 1132.0 | 603.0 / 1451.6 / 1896.1 | 52 / 0 / 0 | 48 |
| RTX PRO 6000 | start-04-rtx / seed 1206 | 32 | 21.9% / 90.6% / 100.0% | 258 | 2.62 | 151.8 / 689.8 / 789.8 | 396.6 / 940.7 / 1024.1 | 549.6 / 1257.4 / 1658.1 | 46 / 2 / 0 | 39 |

Per-run percentiles are descriptive. The CSV includes all per-run counts.

## Fixed-scene control

| RTX diagnostic session | Matched N | Model p50 / p95 / p99 | Model steps >400 ms |
| --- | ---: | ---: | ---: |
| main, start-04-rtx / seed 1204 | 202 | 168.5 / 803.8 / 817.1 | 61 |
| main, start-04-rtx / seed 1205 | 228 | 165.4 / 786.1 / 839.3 | 48 |
| main, start-04-rtx / seed 1206 | 258 | 151.8 / 689.8 / 789.8 | 39 |
| fixed, start-04-rtx / seed 1206 | 228 | 167.8 / 723.9 / 801.2 | 54 |
