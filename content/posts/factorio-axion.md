+++
title = "The Factory Must Adapt: Cross-Architecture x86 to Google Axion Failover on GKE"
date = 2026-12-15T10:40:00-07:00
draft = true
images = ["/images/factorio-axion/factorio-axion.png"]
categories = ["Projects", "Kubernetes"]
tags = ["factorio", "gaming", "gke", "gcp", "kubernetes", "compute-classes", "axion", "arm64", "spot-vms", "agent-substrate", "gvisor"]
description = "Extending GKE Custom ComputeClasses so stateful Factorio Agent Substrate worlds seamlessly fall back from x86 Intel Ice Lake Spot VMs to Google Axion (ARM64) with zero lost ticks."
+++

<!--
TARGET LENGTH: 500–750 words (max 1,000 words)
Focus on tight, scannable prose and let the visuals carry the architectural heavy lifting.
-->

{{< video src="/images/factorio-axion/factorio-axion.mp4" poster="/images/factorio-axion/factorio-axion.png" autoplay="true" loop="true" muted="true" controls="false" preload="auto" caption="Hot-swapping from x86 to Google Axion ARM64 without stopping the factory belts." >}}

<!-- Intro (~100 words) -->
* Pay off the cliffhanger from [The Factory Must Move](/posts/factorio-compute-class/): we solved multi-zone Spot failover on Intel Ice Lake (`n2`), then asked *"what if it didn't matter which architecture the world woke up on?"*
* Introduce [PR #2](https://github.com/arbrown/factorio-substrate/pull/2): extending `factorio-substrate` so workers automatically fall back to **Google Axion ARM64** (`c4a`, Neoverse V2) — and support manual `amd64` ↔ `arm64` switching — on unmodified Agent Substrate v1.0.0.

---

## Expanding the ComputeClass Cascade to Axion

<!-- Target: ~150 words -->
* Show how `manifests/computeclass.yaml` grows from 3 tiers to a 6-tier mixed-architecture cascade: Spot `n2-standard-2/4` → Spot `c4a-standard-2/4` → On-Demand `n2` → On-Demand `c4a` (plus `PRIMARY_ARCH=arm64` to flip Axion to Priority 1).
* Highlight the three practical GKE/Axion gotchas:
  * **Storage:** `c4a` priorities require `bootDiskType: hyperdisk-balanced` (not `pd-balanced`).
  * **ARM64 taint:** Both `WorkerPool/factorio` and `ds/atelet` must tolerate `kubernetes.io/arch=arm64:NoSchedule`.
  * **Multi-arch builds:** Publishing `linux/amd64,linux/arm64` images via `.ko.yaml` + selecting Factorio 2.1's native ARM64 binary in `manifests/actor-template.yaml`.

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

![Factorio-themed diagram of the 6-tier mixed-architecture x86 and Google Axion ComputeClass cascade](/images/factorio-axion/computeclass-axion-cascade.svg)

---

## How Cross-Arch Snapshots Work Unmodified

<!-- Target: ~175 words -->
* The obvious blocker: gVisor full-memory checkpoints (`SNAPSHOT_FIDELITY_MEMORY`) cannot restore CPU registers/page tables across `amd64` and `arm64`.
* Why unmodified Agent Substrate v1.0.0 handles it cleanly anyway:
  * `/factorio` (`durableDir`) holds the deterministic Factorio `.zip` save from RCON `/server-save`, keeping the container `rootfs/` writable overlay nearly empty (~369 bytes).
  * On a cross-arch hop, Substrate detects the mismatch and automatically downgrades *that single restore* to `SNAPSHOT_FIDELITY_ROOTFS` (~4.7–6.3s), booting the native target-arch image at the exact saved tick.
  * The next suspend stamps the new architecture, returning subsequent same-arch wakes to fast `MEMORY` restore — **173ms on Axion `c4a`** vs. **~414ms on `n2`**.
  * (Bonus: `ActorTemplate` replacements automatically use `SNAPSHOT_FIDELITY_VOLUMES` in ~4.3s, even across Factorio version bumps.)

![Factorio-themed diagram showing Agent Substrate resume logic on the same vs. different CPU architecture](/images/factorio-axion/arch-resume-flow.svg)

---

## Safe Switching & Live Failover Proof

<!-- Target: ~150 words -->
* Introduce `make switch-arch ARCH=arm64|amd64|auto` (`hack/switch-arch.sh`) 
* Summarize the 5-phase `make test-arch-migration` proof in a tiny 4-row table (x86 baseline → preemption fallback to Axion → Axion same-arch `MEMORY` wake at 173ms → switch back to x86, 0 ticks lost, all chests/tags intact).


<!--
VISUAL 4 — DEMO VIDEO / ASCIINEMA (Optional centerpiece for this section)
Path: /downloads/factorio-axion/live-arch-failover.mp4 (or asciinema embed)
What to capture:
  - Run `make demo-arch-failover` (`hack/demo-live-arch-failover.sh`) — optionally split-screen with a live Factorio client — showing a world seamlessly migrating from x86 `n2` to Google Axion `c4a` and waking back up with all items intact.
-->

---

## Check Out the Code

<!-- Target: ~75 words -->
* Link to **[`arbrown/factorio-substrate` PR #2](https://github.com/arbrown/factorio-substrate/pull/2)** with 3–4 highlighted files:
  * `manifests/computeclass.yaml` & `manifests/workerpool.yaml` — 6-tier x86 + Axion cascade and ARM64 tolerations.
  * `hack/switch-arch.sh` & `cmd/factorio-gateway/main.go` — Safe arch switching + UDP wake-hold lock.
  * `hack/test-arch-migration.sh` & `hack/demo-live-arch-failover.sh` — Reproducible 5-phase proof and live demo driver.
  * `TRADEOFFS.md` (Trade-off #16) — Full write-up of cross-arch snapshot semantics.
* Quick closing question for readers (e.g., trying mixed x86 + Axion `ComputeClass` pools for their own stateful workloads).

---

## Documentation Links (to weave into the prose)

<!-- UTM campaign for this post: b/592683671 -->
* [About GKE Custom ComputeClasses](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-custom-compute-classes?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog)
* [Arm Workloads on GKE](https://cloud.google.com/kubernetes-engine/docs/concepts/arm-workloads?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog)
* [C4A Machine Series (Google Axion)](https://cloud.google.com/compute/docs/general-purpose-machines?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog#c4a_machines)
* [About Hyperdisk Balanced](https://cloud.google.com/compute/docs/disks/about-hyperdisk-balanced?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog)
* [About Agent Substrate on GKE](https://docs.cloud.google.com/kubernetes-engine/ai-ml/about-agent-substrate?utm_campaign=CDR_0x145aeba1_default_b592683671&utm_medium=external&utm_source=blog)
* [Agent Substrate on GitHub](https://github.com/agent-substrate/substrate)
