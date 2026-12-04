---
name: vast-run
description: Rent a Vast.ai instance, run a job, and retrieve verified results.
---

# Run on Vast.ai

1. Find an offer with `vastai search offers` and filters for at least 30
   vCPUs, sufficient RAM and disk, host reliability, and a stated maximum
   hourly price. Require a GPU when the run needs CUDA. Allow roughly 2 to
   3 GB of RAM per fit worker plus room for other processes. A pilot and 120
   workers exhausted one box; 45 to 70 workers were fine. A 120 GB disk was
   enough for those runs; size disk for the planned inputs and outputs.

2. Show the chosen offer's GPU, vCPUs, RAM, disk, hourly price, and host
   location. Show the estimated cost as price per hour multiplied by expected
   hours. Respect the user's spending cap, including any storage charges.
   Stop and wait for explicit approval before renting. Never rent without it.

3. Create the approved instance using a VM template with Docker. Add the
   user's SSH public key, wait until the instance is running and reachable,
   and record the instance ID and start time outside the repository.

4. Stage the exact commit with `git archive`, excluding `data/` and
   `verification/6a-*`; transfer and extract the archive on the VM. Build
   the image from that commit's Dockerfile and `requirements-ci.txt` and
   record its image digest outside the repository. Set `OMP_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1`. Run containers as
   a non-root user and mount code read-only.

5. Start long jobs in a container with `--memory` set and a named output
   volume writable by the container user. Log to a file and check progress
   with `docker logs`. Monitor memory and spending; if memory runs low, stop
   the smaller job first. Keep usage within the approved spending cap.

6. Generate a checksum file covering every result, copy the results and
   checksum file back with `rsync`, and verify that every file matches and
   none is missing. Only then run `vastai destroy instance <id>`. If copying
   or verification fails, preserve the instance and resolve the failure.
   Stopping is not enough: a stopped box can be rented by someone else,
   restart can fail, and storage may still be billed.

7. Run `vastai show instances` and confirm it returns nothing. If other
   instances exist, confirm that the instance created for this run is absent
   and report any remaining instances. Report total cost as elapsed hours
   multiplied by the hourly price, plus any applicable storage charges.

Remove only containers, images, and instances created for this run. Never
prune. Never put API keys, SSH keys, or instance IPs in the repository.
Runs must not read real `data/` or `verification/6a-*` unless the run plan
explicitly permits it. Tune on validation years only. Keep results outside
the repository.
