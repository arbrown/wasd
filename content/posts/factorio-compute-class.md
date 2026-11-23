+++
title = "The Factory Must Not Stop: Multi-Zone Spot Failover for Factorio with GKE ComputeClasses"
date = 2026-11-19T14:50:00-07:00
draft = true
images = ["/images/factorio-compute-class/factorio-compute-class.png"]
categories = ["Projects", "Kubernetes"]
tags = ["factorio", "gaming", "gke", "gcp", "kubernetes", "compute-classes", "spot-vms", "agent-substrate", "gvisor", "tutorial"]
description = "Using GKE Custom ComputeClasses and a 30-second Spot Preemption Shield to give stateful Factorio servers automatic multi-zone Spot fallback, CPUID-consistent gVisor snapshots, and zero-loss failover."
+++

<!-- TODO: Hero image — e.g. Factorio train/bot logistics rerouting across zones when a power pole / zone goes down -->
<!-- ![Hero image placeholder](/images/factorio-compute-class/factorio-compute-class.png) -->

## Revisiting the Spot VM Catch

* Recap the [Agent Substrate Factorio setup](/posts/factorio-substrate/) (and the original [Factorio on GKE Spot](/posts/factorio-gke-spot/) post): scale-to-zero Spot workers brought idle hosting down to ~$9.51/mo.
* Call out the remaining single-zone Spot fragility:
  * A manually managed zonal Spot node pool (`us-central1-a`) has no automatic fallback if that zone stocks out of `n2-standard-2` Spot capacity.
  * When GCE sends a 30-second Spot preemption notice, an unprepared worker pod drops the live game server—and in Agent Substrate, an un-suspended Actor on a dead worker transitions to `ACTOR_STATE_CRASHED`.
* Set up the question: how do we keep Spot pricing *and* survive zonal stockouts and 30-second preemptions automatically?

## What GKE ComputeClasses Do (and Why They Help Here)

* Brief intro to **GKE Custom ComputeClasses** (`cloud.google.com/v1`, `kind: ComputeClass`) [TODO: add `cloud.google.com` ComputeClasses doc link with post-specific UTM parameters].
* Key benefits over hand-rolling multiple NodePools and affinities:
  * **Declarative priority cascade:** Define an ordered list of preferred compute shapes (e.g. Spot `n2-standard-2` → Spot `n2-standard-4` → On-Demand `n2-standard-2`) in a single Kubernetes object.
  * **Multi-zone placement (`locationPolicy: ANY`):** Spread worker auto-creation across all zones in a region (`us-central1-a/b/c/f`) so a stockout in one zone automatically provisions in another.
  * **Zero-touch `nodePoolAutoCreation`:** GKE provisions and cleans up temporary NAP node pools on demand—keeping scale-to-zero intact.
  * **Active Migration (`optimizeRulePriority: true`):** If a stockout forces a fallback to Priority 2 or On-Demand Priority 3, GKE automatically migrates workloads back to Priority 1 Spot once capacity returns.
  * **Pod-side simplicity:** Workloads just select `cloud.google.com/compute-class: factorio-substrate-worker` instead of juggling node-pool names and complex affinities.

<!-- TODO: Diagram / visual showing the 3-tier ComputeClass cascade across us-central1-a/b/c/f -->

## What That Looks Like for a Stateful Game Server

* **Why traditional game servers struggle to cross zones:**
  * A standard Kubernetes game server backed by a zonal `ReadWriteOnce` Persistent Disk (`PVC`) is pinned to the zone where its disk lives—even if another zone has plenty of Spot VMs, the pod can't follow it.
* **Why Agent Substrate + GCS unlocks multi-zone failover:**
  * Sleeping Factorio worlds live as compressed `zstd` snapshots in regional Cloud Storage (`gs://<BUCKET>/factorio/...`), making worker nodes 100% stateless.
  * Any zone in `us-central1` can pull the snapshot and resume the world.
* **The gVisor CPUID gotcha (`minCpuPlatform: "Intel Ice Lake"`):**
  * Full-memory gVisor (`runsc`) snapshots (`SNAPSHOT_CONTENT_SCOPE_FULL`) validate host CPUID feature compatibility on restore.
  * Pinning `minCpuPlatform: "Intel Ice Lake"` on every priority tier in `manifests/computeclass.yaml` guarantees that a memory checkpoint taken on a Spot `n2-standard-2` in `us-central1-c` restores cleanly on a Spot `n2-standard-2` (or `n2-standard-4` / On-Demand fallback) in `us-central1-b`.
* Include snippet of `manifests/computeclass.yaml` and the matching `nodeSelector` / `tolerations` in `manifests/workerpool.yaml`.

## Surviving the 30-Second Spot Preemption Window

* ComputeClasses handle *where* the replacement node comes from, but we still have ~30 seconds before GCE terminates the preempted Spot VM.
* How the **Spot Preemption Shield** in `factorio-gateway` (`EvacuatePreemptingWorkers`) bridges the gap:
  * Polls active worker nodes every 1s for `TerminationNotice`, `cloud.google.com/impending-node-termination`, or unschedulable drain/cordon.
  * **Make-before-break surge (`t = 0s`):** Immediately scales `WorkerPool/factorio` `1 → 2` so ComputeClass starts provisioning a replacement node right away.
  * **Fast GCS checkpoint (~1–2s):** Triggers RCON `/server-save` via `/prepare-suspend` and calls `SuspendActor` to flush RAM + `/factorio` saves to GCS—comfortably inside the 30s grace period.
  * **Clean handoff:** Deletes the dying worker pod, restores `WorkerPool` replicas, and transitions the world back to `RESUMING` so it rehydrates on the replacement node automatically.
* Call out the player experience trade-off:
  * **Cold replacement (scale-to-zero, 1 worker):** ~70s VM boot (>15s Factorio client timeout) → player clicks reconnect once, zero items or ticks lost.
  * **Warm standby (2 workers):** ~10s failover (<15s Factorio timeout) → brief hiccup, no disconnect at all.

## Live Demo: Simulating a Zonal Spot Stockout & Cross-Zone Failover

* Walk through `make test-preemption-zone-failover` (`hack/test-spot-cascade-preemption.sh --simulate-zone-stockout`):
  * Wakes `factorio/world-vanilla` via UDP and spawns a proof `steel-chest` with 42 automation science packs at `(0.5, 0.5)` on `nauvis` via RCON Lua.
  * Simulates a zonal Spot stockout + 30s preemption in `us-central1-c` (excludes `us-central1-c` from `ComputeClass`, cordons & taints the node).
  * Shows real numbers from the run:
    * **Initial placement:** `us-central1-c` (`n2-standard-2` Spot).
    * **GCS checkpoint:** `914ms` (`3.0s` detect + evac, inside GCE's 30s window).
    * **Hop 1 (cold cross-zone replacement):** `us-central1-c → us-central1-b` in `71.5s` (`1m 07s` UDP reconnect), `42/42` science packs preserved.
    * **Hop 2 (warm standby failover):** `855ms` checkpoint, `10.5s` total failover (`8.0s` UDP reconnect — under Factorio's 15s timeout, no disconnect), `42/42` science packs preserved.

{{< video src="/downloads/factorio-compute-class/2026-11-19-spot-computeclass-zone-failover.mp4" caption="Simulating a zonal Spot stockout and 2-hop preemption cascade (us-central1-c → us-central1-b) with zero state loss" >}}

<!-- TODO: Upload static/downloads/factorio-compute-class/2026-11-19-spot-computeclass-zone-failover.mp4 to GCS bucket before publishing -->

## Check Out the Code

* Link to **`arbrown/factorio-substrate`** (and note the branch / merge into `main`):
  * `manifests/computeclass.yaml` — Multi-zone Spot-first `ComputeClass` cascade with `Intel Ice Lake` CPUID pinning and Active Migration.
  * `manifests/workerpool.yaml` & `manifests/rbac.yaml` — `WorkerPool` ComputeClass selector/tolerations and node-watcher RBAC.
  * `cmd/factorio-gateway/main.go` — 1s node preemption watcher and `EvacuatePreemptingWorkers` make-before-break checkpoint loop.
  * `hack/test-spot-cascade-preemption.sh` & `make test-preemption-zone-failover` — Reproducible 2-hop preemption + zonal stockout test.
  * `TRADEOFFS.md` — Trade-off #15 covering multi-zone ComputeClass failover and Spot preemption timing.
