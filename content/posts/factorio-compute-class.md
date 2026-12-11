+++
title = "The Factory Must Move: Multi-Zone Spot Failover for Factorio with GKE ComputeClasses"
date = 2026-11-23T14:30:00-07:00
draft = true
images = ["/images/factorio-compute-class/factorio-compute-class.png"]
categories = ["Projects", "Kubernetes"]
tags = ["factorio", "gaming", "gke", "gcp", "kubernetes", "compute-classes", "spot-vms", "agent-substrate", "gvisor", "tutorial"]
description = "Swapping a single-zone Spot node pool for GKE Custom ComputeClasses and a preemption watcher inside factorio-gateway, so Factorio worlds can hop across zones when GCE pulls the VM."
+++

![Yolo moves our steel chest across zones when a Spot VM gets preempted](/images/factorio-compute-class/factorio-compute-class.png)

In my [last post](/posts/factorio-substrate/), I took the wishlist item from my original [Factorio on GKE guide](/posts/factorio-gke-spot/) and moved our server onto [Agent Substrate](https://github.com/agent-substrate/substrate). If you missed that one, the short version is a small Go gateway (`factorio-gateway`) tunneling player UDP traffic over WebSockets into a gVisor-sandboxed Factorio actor. When nobody's playing, Substrate saves the world to Cloud Storage and scales the worker pool to zero, pulling idle hosting down to roughly $9.51/mo.

However, from experience, I knew I didn't want to limit myself just to a spot VM in (`us-central1-a`). Spot VMs are cheap right up until one of two things interrupts game night:

1. **Zonal stockouts:** If us-central1-a runs low on `n2-standard-2` Spot capacity, a static node pool just waits. It can't move over to us-central1-b or try an `n2-standard-4`.
2. **Preemptions:** When Compute Engine reclaims a Spot VM, it sends roughly 30 seconds of warning before pulling the plug. If the node shuts down while an actor is running, Substrate marks it `ACTOR_STATE_CRASHED` and players lose everything since the last autosave.

So how do I stay on Spot pricing without putting Sunday night at the mercy of a single zone? I merged [A feature](https://github.com/arbrown/factorio-substrate/pull/1) into `factorio-substrate` to add two pieces: a [GKE Custom ComputeClass](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-custom-compute-classes?utm_campaign=CDR_0x145aeba1_default_b583956197&utm_medium=external&utm_source=blog) that picks replacement worker nodes across zones, and a preemption watcher in `factorio-gateway` that saves our world before the node shuts down.

---

## Letting GKE Pick the Zone with ComputeClasses

You *could* wire up multi-zone Spot fallback by hand with three separate node pools, manual taints, and affinity weights. But I've got a factrory to build and I don't have time for all that.

A GKE ComputeClass puts the entire fallback cascade inside one Kubernetes object. Setting `locationPolicy: ANY` across zones a, b, c, and f tells GKE to look for a Spot `n2-standard-2` first, then a Spot `n2-standard-4`, and finally an On-Demand `n2-standard-2` if Spot is dry region-wide. Because `nodePoolAutoCreation` is enabled, GKE spins up temporary node pools only when someone connects and deletes them once the worker pool scales back to zero.

![Multi-zone ComputeClass priority cascade paired with regional Cloud Storage snapshots](/images/factorio-compute-class/computeclass-cascade.png)

*(From [`manifests/computeclass.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/computeclass.yaml#L21-L61))*

```yaml
apiVersion: cloud.google.com/v1
kind: ComputeClass
metadata:
  name: factorio-substrate-worker
spec:
  description: "Multi-zone Spot-first cascade with On-Demand fallback for Factorio Agent Substrate workers"
  whenUnsatisfiable: ScaleUpAnyway
  nodePoolAutoCreation:
    enabled: true
  activeMigration:
    optimizeRulePriority: true
  priorityDefaults:
    location:
      zones:
      - us-central1-a
      - us-central1-b
      - us-central1-c
      - us-central1-f
      locationPolicy: ANY
  priorities:
  # Priority 1: Spot n2-standard-2 (Intel Ice Lake) across ANY zone
  - machineType: n2-standard-2
    minCpuPlatform: "Intel Ice Lake"
    spot: true
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
  # Priority 2: Spot n2-standard-4 (Intel Ice Lake) across ANY zone
  - machineType: n2-standard-4
    minCpuPlatform: "Intel Ice Lake"
    spot: true
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
  # Priority 3: On-Demand n2-standard-2 (Intel Ice Lake) fallback if Spot is stocked out region-wide
  - machineType: n2-standard-2
    minCpuPlatform: "Intel Ice Lake"
    spot: false
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
```

Two fields in that YAML are easy to overlook:

* **`activeMigration.optimizeRulePriority: true`:** Once Spot capacity returns after a stockout, GKE moves pods off lower-priority tiers and back up to Priority 1. I left it on while testing fallback, though it carries a funny tradeoff for a live game: without a PodDisruptionBudget, GKE will drain an On-Demand node mid-session to save roughly 7.5 cents an hour! Since our cluster shuts down after 12 idle minutes anyway, an entire 4-hour On-Demand game night only costs about $0.30 extra. Flip this to `false` (or add a PDB) before hosting a real campaign if you'd rather skip automated mid-game disconnects.
* **`whenUnsatisfiable: ScaleUpAnyway`:** If all three Intel Ice Lake tiers somehow exhaust at once, GKE places the pod on default hardware rather than leaving it pending. On an incompatible CPU platform, the live memory snapshot won't restore, so Factorio boots from the saved map on disk instead.

One budget catch: my cluster stays **zonal** (in us-central1-a), not regional. In [`hack/setup-cost-optimized-pools.sh`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/hack/setup-cost-optimized-pools.sh#L192-L241), I expand `--node-locations` across all four zones so auto-created workers can land anywhere, while pinning `control-pool` to us-central1-a. Without that pin, GKE multiplies my always-on `e2-medium` node by four and wrecks the idle bill. Yes, that leaves the control pool single-zone, Spot, holding a zonal 10Gi Postgres disk, and behind an ephemeral public IP (saving ~$18/mo over a LoadBalancer). When it inevitably bounces, I just paste a fresh IP into Discord. 😉

<!-- OPTIONAL SCREENSHOT: GKE Console -> Clusters -> Nodes showing an auto-created `nap-n2-standard-2-sp-*` worker pool sitting next to `control-pool`. -->

---

## Crossing Zones Without Persistent Disks (and the CPUID Catch)

Ever tried failing over a game server backed by a `ReadWriteOnce` PersistentVolumeClaim? As in my [first Factorio post](/posts/factorio-gke-spot/), the disk pins you to one zone. Even when us-central1-b is full of cheap Spot VMs, the pod can't follow them if its Persistent Disk lives over in us-central1-a.

[Agent Substrate](https://docs.cloud.google.com/kubernetes-engine/ai-ml/about-agent-substrate?utm_campaign=CDR_0x145aeba1_default_b583956197&utm_medium=external&utm_source=blog) breaks that bond. Sleeping worlds sit as compressed `zstd` archives in a regional [Cloud Storage](https://cloud.google.com/storage?utm_campaign=CDR_0x145aeba1_default_b583956197&utm_medium=external&utm_source=blog) bucket in us-central1 ([`hack/gcp-resources.sh`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/hack/gcp-resources.sh#L40-L43)). Worker nodes hold zero permanent state on disk, so a fresh pod in us-central1-b can load the snapshot that us-central1-c just wrote.

The only twist involves [gVisor](https://cloud.google.com/kubernetes-engine/docs/concepts/sandbox-pods?utm_campaign=CDR_0x145aeba1_default_b583956197&utm_medium=external&utm_source=blog) memory checkpoints (`SNAPSHOT_FIDELITY_MEMORY` in [`manifests/actor-template.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/actor-template.yaml#L158-L159), the v1.0.0 rename of `SNAPSHOT_CONTENT_SCOPE_FULL`). Before `runsc` restores a live memory image onto a new VM, it validates host CPUID feature flags to verify the chip matches what captured the snapshot. Unconstrained, Compute Engine N2 instances can land on either Intel Cascade Lake or Intel Ice Lake hosts depending on what's free in each zone.

I wonder if we could somehow get it to work without worrying about which architecture it wakes up on... 🤔

{{< video src="/downloads/factorio-substrate/factorio-belt-gag.mp4" width="40%" autoplay="true" loop="true" muted="true" controls="false" caption="Our save file playing hot potato across us-central1-a, b, c, and f. (Don't ask about the fish.)" >}}

---

## Racing the Preemption Clock

ComputeClasses figure out *where* the next worker runs, yet they won't keep GCE from terminating the node our players are standing on. So how do I save the factory before the clock runs out?

Every second a world is awake, the [reaper loop in `factorio-gateway`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/cmd/factorio-gateway/main.go#L1626-L1697) checks the active worker node using plain `net/http` and its mounted service-account token, skipping `client-go` completely. When every world is asleep, the preemption watcher makes zero pod or node calls. Under [`manifests/rbac.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/rbac.yaml#L23-L57), node access uses a read-only ClusterRole, while pod deletion stays scoped to the `factorio` namespace.

Inside [the node preemption watcher](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/cmd/factorio-gateway/main.go#L189-L314), the gateway watches for four hints:
* Node conditions `TerminationNotice` or `Preempted` set to `True`
* Taints `cloud.google.com/impending-node-termination` or `ToBeDeletedByClusterAutoscaler`
* `node.spec.unschedulable == true` (drain or cordon)
* A `deletionTimestamp` stamped on the worker pod

The moment any of those trip, `EvacuatePreemptingWorkers` runs a four-step handoff:

*(Simplified from [`cmd/factorio-gateway/main.go`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/cmd/factorio-gateway/main.go#L1800-L1906)

```go
func (gw *Gateway) EvacuatePreemptingWorkers(ctx context.Context, pods []PreemptingWorkerPod, trigger string) (map[string]any, error) {
  watcher, _ := gw.scaler.(WorkerPreemptionWatcher)
  // ... re-query watcher.ListPreemptingWorkers if len(pods) == 0

  // 1. Surge replicas immediately so a replacement node starts provisioning while we save.
  surgeTarget := int32(gw.cfg.MaxActiveWorlds + 1)
  if gw.scaler != nil {
    // ... under gw.scaleMu, update cached workerPoolStatus
    _, _ = gw.scaler.SetWorkerPoolReplicas(ctx, gw.cfg.WorkerPoolNamespace, gw.cfg.WorkerPoolName, surgeTarget)
  }

  // 2. Evacuate all RUNNING worlds (RCON /server-save barrier + SuspendActor).
  var resumeTargets []*WorldTunnel
  for _, wt := range gw.worlds {
    // ... read wt.state under wt.mu and format reason
    if st == WorldStateRunning {
      if err := wt.suspendNow(ctx, reason); err == nil {
        resumeTargets = append(resumeTargets, wt)
      }
    }
  }

  // 3. Delete the dying worker pod(s) and restore spec.replicas back to MaxActiveWorlds.
  if watcher != nil {
    for _, p := range pods {
      _ = watcher.DeleteWorkerPod(ctx, gw.cfg.WorkerPoolNamespace, p.PodName)
    }
  }
  if gw.scaler != nil {
    // ... under gw.scaleMu, update cached workerPoolStatus
    _, _ = gw.scaler.SetWorkerPoolReplicas(ctx, gw.cfg.WorkerPoolNamespace, gw.cfg.WorkerPoolName, int32(gw.cfg.MaxActiveWorlds))
  }

  // 4. Transition evacuated worlds to RESUMING so atenet-router brings them back up.
  for _, wt := range resumeTargets {
    // ... under wt.mu, mark WorldStateResuming and create cancellable tunnelCtx
    go wt.maintainWebSocketLoop(tunnelCtx)
  }
  return details, nil
}
```

One tiny Factorio trick lives inside `wt.suspendNow`: its `/prepare-suspend` call sends RCON `/server-save` immediately followed by a `/version` command. Because Factorio handles RCON sequentially on the main thread, `/version` acts as a barrier so the gateway waits until the `.zip` save actually finishes renaming on disk before freezing memory.  I'll admit it. That's all Gemini and Antigravity.  I would not have thought of that on my own!

![Timeline comparing simulated Spot preemption evacuation inside the 30-second window and cold versus warm recovery times against Factorio's 15-second client timeout](/images/factorio-compute-class/preemption-shield-timeline.png)


---

## Simulating a Zonal Stockout

Waiting around for Compute Engine to randomly reclaim a Spot VM makes for a pretty slow afternoon. So I had Gemini write [`hack/test-spot-cascade-preemption.sh`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/hack/test-spot-cascade-preemption.sh) to fake a zonal stockout and two back-to-back evacuations on a live cluster. It triggers the watcher via `kubectl cordon` and `kubectl taint` rather than killing the VM, so it exercises cross-zone failover without hitting a `SIGTERM` path.

{{< video src="/downloads/factorio-compute-class/2026-11-19-spot-computeclass-zone-failover.mp4" caption="Simulating a zonal Spot stockout and 2-hop preemption cascade (us-central1-c to us-central1-b) with zero state loss" >}}

<!-- OPTIONAL VIDEO: A split-screen capture of a live Factorio desktop client riding out a warm standby failover (Hop 2) to confirm whether a connected player stays in-game across the WebSocket reset and gVisor restore. -->

The script starts by waking `factorio/world-vanilla` with a UDP handshake probe on a Spot `n2-standard-2` in us-central1-c, then drops a steel chest holding 42 automation science packs at (0.5, 0.5) on Nauvis via RCON Lua. Headless Factorio pauses with zero players connected, so ticks only nudge ahead slightly between checks (`TICK=56 → 63 → 70`). Next, it runs two failovers and restores the full zone list via an `EXIT` trap:

| Hop | `us-central1` Zone | Evac Handler | UDP Probe / Total | Proof Chest |
| :--- | :--- | :--- | :--- | :--- |
| **Hop 1 (Cold)**<br>1 worker | `c` → `b` | 914ms (3.0s total) | 67.8s (**71.5s total**) | 42/42 (`TICK=63`) |
| **Hop 2 (Warm)**<br>2 workers | `b` → `b` | 855ms (2.4s total) | 8.0s (**10.5s total**) | 42/42 (`TICK=70`) |

In Hop 1, the script patches us-central1-c out of the ComputeClass and attaches a temporary `nodeAffinity` on the WorkerPool after checkpointing, forcing GKE to place the replacement VM in us-central1-b instead of reusing the cordoned zone's existing pool.

With no real desktop client attached, `factorio-probe` only checks how fast a fresh UDP handshake gets a reply. On a cold replacement (71.5s), players hit Factorio's 15-second client timeout and click Reconnect once with all items intact. On warm standby (8.0s probe / 10.5s total), recovery beats that timeout, though watching a live client survive the WebSocket drop is still on my to-do list. The 8.0s probe is slower than the ~1.5s same-node world swap from my last post because the new node waits on the dying node's async snapshot handoff first.

One fun detail if you pause on the JSON status output: both evacuations report `"reason": "node-unschedulable-drain"` instead of the termination taint. Not a bug! The script runs `kubectl cordon` one line before `kubectl taint`, and the gateway's 1-second loop caught `unschedulable: true` during the ~0.6-second gap before `kubectl taint` finished.

---

## Check Out the Code

All of this is merged to `main` in **[`arbrown/factorio-substrate`](https://github.com/arbrown/factorio-substrate)** ([PR #1](https://github.com/arbrown/factorio-substrate/pull/1)), which also split the old template manifests into standalone files under `manifests/`:

* [`manifests/computeclass.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/computeclass.yaml): Multi-zone Spot-first ComputeClass cascade with Intel Ice Lake CPUID pinning and Active Migration.
* [`manifests/workerpool.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/workerpool.yaml) & [`manifests/rbac.yaml`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/manifests/rbac.yaml): WorkerPool selector, tolerations, and namespace-scoped RBAC.
* [`cmd/factorio-gateway/main.go`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/cmd/factorio-gateway/main.go#L1626-L1697): The 1-second preemption loop and [`EvacuatePreemptingWorkers`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/cmd/factorio-gateway/main.go#L1800-L1906).
* [`internal/tunnelproto/frame.go`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/internal/tunnelproto/frame.go#L231-L253): Ephemeral-port UDP filter blocking link-local metadata DNS noise.
* [`hack/test-spot-cascade-preemption.sh`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/hack/test-spot-cascade-preemption.sh): Reproducible 2-hop preemption and zonal stockout script (`make test-preemption-zone-failover`).
* [`TRADEOFFS.md`](https://github.com/arbrown/factorio-substrate/blob/9a6f467623acf95b96c4b3f13eb0e1e813335209/TRADEOFFS.md#L150-L165): Trade-off #15 covering multi-zone ComputeClass failover and Spot timing.

Switching `SuspendActor` to synchronous durability is next on my list before our campaign base gets big, and I'm sure Spot preemption will turn up another fun edge case after that. For now, keeping our idle bill near $10/mo without letting a single zone ruin game night is tough to beat. Using GKE ComputeClasses for a stateful workload (or another game server) of your own? I'd love to hear how it goes!
