# RunPod: rented GPUs beside the cluster

What is true about running this project's work on RunPod, the cloud GPU service the project rents RTX 4090 pods from when the cluster queue is the bottleneck.

## Access

- **The API key** lives at `~/.runpod/key` on the shared cluster home (`/home-mscluster/mmolefe`), mode 600, written by the owner on 2026-11-30; every node with that home sees it. `verified` (read from mscluster89).
- **Use `https://api.runpod.io/graphql`** with `Authorization: Bearer $(cat ~/.runpod/key)`. From the bigbatch node mscluster89, `rest.runpod.io` does not answer (curl gets no HTTP response at all) while `api.runpod.io` returns HTTP 200; a query of `myself { clientBalance pods { name desiredStatus } }` returned the balance and the stopped pods on 2026-11-30. `verified`.
- The key can spend the account's credit; the owner can revoke it under Settings, API Keys, on console.runpod.io.

## What the November runs established

- **Card:** RTX 4090, Secure cloud, about $0.89 to $0.90 an hour; RTX 3090s and the Community tier had no capacity on 2026-11-25. `stated` (manager status page, 2026-11-25).
- **Speed:** SDXL at 1024 by 1024, 50 steps: 6.69 s a picture on a 4090 against 14.81 s on a cluster RTX 3090, about 2.2 times. `measured` (commit 81c2861d).
- **Setup:** a pod from RunPod's own PyTorch template starts in about 40 s; `scripts/runpod/setup-co3-on-pod.sh` builds the cluster's `co3` environment on it in 34 s. The private image `ghcr.io/mo-rsa24/poe-co3` (16.8 GB) had not finished pulling after 20 minutes, so it is not used. `measured`.
- **Data and code arrive by rsync** when a pod starts; results are copied back to `/datasets` and checked with sha256 before the pod is stopped (`2-classifier-guidance/scripts/method_search/m10_pod/`, `2-classifier-guidance/scripts/leakage/z11_pod.sh`). `verified` (files read).
- **A stopped pod's card can be taken;** RunPod then moves the pod to a new card with an empty disk (m10-red-4090-migration, 2026-11-26), so nothing a run needs may live only on a pod's disk. `stated`.

## Keeping spend bounded

- **A pod must stop itself.** On 2026-11-30 a builder watching three pods stopped on a network error, the pods kept running, and the account went from about $30 to −$0.18 overnight. Every pod's startup command now ends its work with `runpodctl stop pod $RUNPOD_POD_ID` and also starts a timer at launch (`(sleep <hours>h; runpodctl stop pod $RUNPOD_POD_ID) &`), sized to the job with a margin, so a lost watcher cannot run the account dry. `verified` (balance read through the API on 2026-12-01).
