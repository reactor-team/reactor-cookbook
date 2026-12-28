# Live Packing Check benchmark protocol

Freeze this plan before submitting the first measured session. The capture
files record this document's SHA-256.

## Question and workload

How soon does the Live Packing Check return the right mug-and-notebook
checklist after a new scene enters the camera stream? Do model steps above
400 ms recur on the RTX PRO 6000 across fresh instances?

- Use one dedicated Reactor Serve instance at a time. Reuse the exact same
  image and weight digests for all starts. Use the Mac as the client and
  Reactor's native WebRTC path. The available grants are B200
  and RTX PRO 6000. Treat this as a comparison of two deployments.
  Keep the runtime's model-step timer separate from both client timings.
- Use 448 × 336 RGB fixtures from the packing example and its eight
  deterministic mirror, rotation and brightness variants. There are four
  known labels. Only these scenes are in scope. Offer frames at 15 fps on
  one continuous schedule. Skip expired send slots instead of catching up
  with bursts. Save each actual push and each skipped slot.
- For each GPU, do two fresh starts and three new sessions per start.
  Alternate B200, RTX, B200, RTX. Use seeds 1201–1203 for each GPU's first
  start and 1204–1206 for its second. Each session has 32 scored changes.
  Every seed uses the same ordered RGB hashes on both GPUs.
- Warm up for 15 seconds with a fixed scene whose label differs from the
  first scored scene. Exclude all warm-up frames from the main metrics.
  Follow with 32 scheduled 2.5-second scene windows, then listen for three
  seconds for late responses. The first actual send of the new scene starts
  the catch-up clock. The scheduled scene end is the deadline.

## Counting and uncertainty

- Match the first received decision for each frame by its echoed capture
  timestamp. Count duplicate callbacks and unmatched timestamps separately.
  A frame the latest-frame model skips is a frame without a decision, which
  is expected. Count those frames explicitly.
- Count a scene as on time if the matching choice for a frame from that
  scene arrives before its deadline. Report the share of all attempted
  scenes answered correctly within 500 ms, 1 second, and the full window.
  Misses stay in the denominator. Split failures into late correct,
  incorrect-only, and missing. A scene with no sent frame counts as missing
  with a client scheduling flag. Track incorrect decisions separately even
  if the scene later resolves.
- Report usable decisions per second as unique, correct, on-time decisions
  divided by the 80 scored seconds offered per session. Report client
  frame-to-decision and server model-step percentiles over all matched
  measured decisions, with the sample counts. Report scene latency
  percentiles over on-time correct changes and pair those conditional
  numbers with the unconditional deadline rates.
- Report p50, p95 and empirical p99. Call p99 adequately sampled only for
  metrics with at least 1,000 observations across at least four sessions and
  both starts, giving at least ten nominal observations in the top 1%.
  Otherwise label p99 exploratory. Repeated decisions are correlated, so
  resample whole sessions within each start for conditional 95% intervals.
  Show each fresh start and its sensitivity separately. Two starts give
  limited evidence about variability across the broader GPU fleet.

## Diagnostic and budget

If each RTX fresh start has at least two measured model steps above 400 ms
and at least two RTX sessions show a slow step, run one control session on
the second RTX instance. Keep the frame rate, resolution and duration.
Hold the same `both-0` image throughout. Compare its fraction of steps above
400 ms to the changing-scene sessions on that start. This tests whether
changing the scene is necessary for the tail. It does not identify a
specific driver, kernel or machine-level cause.

Allow up to 11 minutes from each instance request to its scale-down
request, and up to 13 minutes for the final RTX start if the diagnostic
runs. The total requested uptime ceiling is 46 GPU-minutes, excluding the
platform's asynchronous drain after scale-down. Do not add starts after
seeing the results. Record partial or failed starts and verify zero
instances before switching or finishing. Restore the original stopped
deployment settings.
