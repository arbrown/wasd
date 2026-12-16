+++
title = "The Factory Must Adapt: Cross-Architecture x86 to Google Axion Failover on GKE"
date = 2026-12-16T11:45:00-07:00
draft = true
images = ["/images/factorio-axion/factorio-axion.png"]
categories = ["Projects", "Kubernetes"]
tags = ["factorio", "gaming", "gke", "gcp", "kubernetes", "compute-classes", "axion", "arm64", "spot-vms", "agent-substrate", "gvisor"]
description = "Extending GKE Custom ComputeClasses so stateful Factorio Agent Substrate worlds fall back from x86 Intel Ice Lake Spot VMs to Google Axion (ARM64) with zero lost ticks."
+++

{{< video src="/images/factorio-axion/factorio-axion.mp4" poster="/images/factorio-axion/factorio-axion.png" autoplay="true" loop="true" muted="true" controls="false" preload="auto" caption="Hot-swapping from x86 to Google Axion ARM64 without stopping the factory belts." >}}

In my [last post](/posts/factorio-compute-class/), we gave our scale-to-zero Factorio server multi-zone Spot failover across `us-central1` using [GKE Custom ComputeClasses](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-custom-compute-classes?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog). To keep gVisor memory checkpoints happy across zones, I pinned every tier to Intel Ice Lake (`n2`)—and then couldn't help leaving myself a cliffhanger: *what if it didn't matter which CPU architecture the world woke up on?*

Ok, so it was a bit of hamfisted foreshadowing. In [PR #2](https://github.com/arbrown/factorio-substrate/pull/2), I extended `factorio-substrate` so our worker cascade falls back from x86 Spot VMs to [Google Axion](https://cloud.google.com/compute/docs/general-purpose-machines?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog#c4a_machines) ARM64 (`c4a`) Spot VMs—and lets me flip between `amd64` and `arm64` on demand—all on unmodified [Agent Substrate](https://docs.cloud.google.com/kubernetes-engine/ai-ml/about-agent-substrate?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog) v1.0.0.

---

## Expanding the ComputeClass Cascade to Axion

Adding Axion doubles our `ComputeClass` from three tiers to six: Spot `n2-standard-2/4` first, then Spot `c4a-standard-2/4` if x86 Spot dries up, before ever touching On-Demand `n2` or `c4a`.

*(From [`manifests/computeclass.yaml`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/manifests/computeclass.yaml#L33-L91))*

```yaml
apiVersion: cloud.google.com/v1
kind: ComputeClass
metadata:
  name: factorio-substrate-worker
spec:
  description: "Multi-zone Spot-first x86 + Axion (ARM64) cascade with On-Demand fallback for Factorio Agent Substrate workers"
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
  # Priority 1: Spot n2-standard-2 (x86 Intel Ice Lake) across ANY zone
  - machineType: n2-standard-2
    minCpuPlatform: "Intel Ice Lake"
    spot: true
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
  # Priority 2: Spot n2-standard-4 (x86 Intel Ice Lake) across ANY zone
  - machineType: n2-standard-4
    minCpuPlatform: "Intel Ice Lake"
    spot: true
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
  # Priority 3: Spot c4a-standard-2 (Google Axion ARM64, Neoverse V2) fallback
  - machineType: c4a-standard-2
    spot: true
    storage:
      bootDiskType: hyperdisk-balanced
      bootDiskSize: 50
  # Priority 4: Spot c4a-standard-4 (Google Axion ARM64, Neoverse V2) fallback
  - machineType: c4a-standard-4
    spot: true
    storage:
      bootDiskType: hyperdisk-balanced
      bootDiskSize: 50
  # Priority 5: On-Demand n2-standard-2 (x86 Intel Ice Lake) fallback if Spot is stocked out
  - machineType: n2-standard-2
    minCpuPlatform: "Intel Ice Lake"
    spot: false
    storage:
      bootDiskType: pd-balanced
      bootDiskSize: 50
  # Priority 6: On-Demand c4a-standard-2 (Google Axion ARM64) fallback if x86 is unavailable
  - machineType: c4a-standard-2
    spot: false
    storage:
      bootDiskType: hyperdisk-balanced
      bootDiskSize: 50
```

![Diagram of the 6-tier mixed-architecture x86 and Google Axion ComputeClass cascade](/images/factorio-axion/computeclass-axion-cascade.svg)

Wiring up mixed [Arm workloads on GKE](https://cloud.google.com/kubernetes-engine/docs/concepts/arm-workloads?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog) came with three small gotchas:

* **Boot disks:** `c4a` nodes require [`hyperdisk-balanced`](https://cloud.google.com/compute/docs/disks/about-hyperdisk-balanced?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog) instead of `pd-balanced`.
* **ARM64 taints:** GKE taints ARM64 nodes with `kubernetes.io/arch=arm64:NoSchedule`, so both `WorkerPool/factorio` and the `ds/atelet` DaemonSet need matching tolerations before a pod can land on Axion.
* **Multi-arch images:** Everything on the worker (`atelet`, `factorio-sidecar`, and friends) now builds as `linux/amd64,linux/arm64` via `.ko.yaml`, and our `ActorTemplate` picks Factorio 2.1's native `arm64` binary when running on `aarch64`.

---

## How Cross-Arch Snapshots Work Unmodified

Here's the obvious catch: gVisor's full-memory checkpoints (`SNAPSHOT_FIDELITY_MEMORY`) freeze live CPU registers and page tables. You can't just dump those onto an ARM64 chip if they came from x86.

Luckily, unmodified Agent Substrate v1.0.0 knows this, and has a fallback. Because we point Factorio's `write-data` straight at the `/factorio` `durableDir` and run an RCON `/server-save` before every suspend, the container's writable `rootfs/` overlay stays practically empty (~369 bytes compressed). When a world wakes on a different architecture, Substrate spots the mismatch and automatically downgrades *that single restore* to `SNAPSHOT_FIDELITY_ROOTFS` (~4.7–6.3s), launching the native target-arch image and loading the exact `.zip` save from `/factorio/saves/`.

![Factorio-themed diagram showing Agent Substrate resume logic on the same vs. different CPU architecture](/images/factorio-axion/arch-resume-flow.svg)

The neatest part? The very next suspend stamps the snapshot with the new architecture, so subsequent same-arch wakes snap right back to blazing-fast `MEMORY` restores—and Axion `c4a-standard-2` actually wakes in **~173ms**, more than twice as fast as `n2-standard-2` (~414ms)! (Just a little shout-out if you needed an excuse to try Axion 😉)

---

## Live Round-Trip Failover Proof

To test this without waiting around for an actual x86 stockout, I added `make switch-arch ARCH=arm64|amd64|auto` (`hack/switch-arch.sh`) to cleanly save, suspend, and flip the active architecture—and promptly discovered that a live Factorio client's UDP keepalives will happily auto-wake your world right back onto the *outgoing* worker mid-switch. A quick per-actor UDP wake-hold lock in `factorio-gateway` fixed that race.

Here's a live round-trip run (`amd64` → Axion `arm64` → `amd64`) with a real Factorio client connected. Full disclosure: I kept both Spot nodes pre-warmed for the recording so you aren't waiting for provisioning, but it would work just the same (albeit a bit slower) if you didn't already have the nodes. 

{{< video src="/downloads/factorio-axion/2026-12-02-factorio-axion-live-failover.mp4" caption="Live round-trip failover of Factorio 2.1 (x86 Intel Ice Lake → Google Axion ARM64 → x86) on pre-warmed Spot nodes with zero lost items or rolled-back ticks." >}}

<!-- TODO: Upload static/downloads/factorio-axion/2026-12-02-factorio-axion-live-failover.mp4 to GCS bucket before publishing -->

| Phase | Transition | Spot Node | Fidelity | Restore | State |
| :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | x86 baseline | `n2-standard-2` (`amd64`) | `memory` | 414 ms | `X86_IRON=33`, `[proof-amd64]` |
| 2 | Preemption → Axion | `c4a-standard-2` (`arm64`) | `rootfs` | 4,654 ms | All x86 state intact, 0 ticks lost |
| 3 | Same-arch Axion wake | `c4a-standard-2` (`arm64`) | `memory` | **173 ms** | `+ARM_CIRC=99`, `[proof-arm64]` |
| 4 | `switch-arch` → x86 | `n2-standard-2` (`amd64`) | `rootfs` | 6,260 ms | Full x86 + Axion state intact |

---

## Check Out the Code

All the code is already merged in **[`arbrown/factorio-substrate` PR #2](https://github.com/arbrown/factorio-substrate/pull/2)** (built on [Agent Substrate](https://github.com/agent-substrate/substrate)):

* [`manifests/computeclass.yaml`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/manifests/computeclass.yaml) & [`manifests/workerpool.yaml`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/manifests/workerpool.yaml) — 6-tier x86 + Axion cascade and ARM64 tolerations.
* [`hack/switch-arch.sh`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/hack/switch-arch.sh) & [`cmd/factorio-gateway/main.go`](https://github.com/arbrown/factorio-substrate/blob/280372b0ce087599d65602526ecc585be416c884/cmd/factorio-gateway/main.go) — Safe arch switching and the UDP wake-hold lock.
* [`hack/test-arch-migration.sh`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/hack/test-arch-migration.sh) & [`TRADEOFFS.md`](https://github.com/arbrown/factorio-substrate/blob/26ae265d4529a91dd83816360d40235c50009dd8/TRADEOFFS.md) — 5-phase migration proof and Trade-off #16.

Not bad for a hobby server: multi-zone Spot pricing, automatic x86-to-Axion fallback, and sub-200ms wakes once it lands on ARM64. Are you mixing x86 and Axion in your own GKE ComputeClasses yet? Let me know how it's holding up!
