#!/usr/bin/env bash
# Usage:
#   FREE_GPUS=$(bash scripts/pick_free_gpus.sh [COUNT] [MAX_USED_MIB] [MAX_UTIL_PCT])
# Example:
#   FREE_GPUS=$(bash scripts/pick_free_gpus.sh 2 2048 5)
#   export CUDA_VISIBLE_DEVICES="${FREE_GPUS}"

set -euo pipefail

COUNT="${1:-1}"
MAX_USED_MIB="${2:-2048}"
MAX_UTIL_PCT="${3:-5}"

if ! command -v mx-smi >/dev/null 2>&1; then
  echo "[ERROR] mx-smi not found in PATH." >&2
  exit 2
fi

MX_OUT="$(mx-smi 2>&1)"

python3 - "${COUNT}" "${MAX_USED_MIB}" "${MAX_UTIL_PCT}" <<'PY' "${MX_OUT}"
import re
import sys

count = int(sys.argv[1])
max_used_mib = int(sys.argv[2])
max_util_pct = int(sys.argv[3])
raw = sys.argv[4]

lines = raw.splitlines()
pci_re = re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]\b")
mem_re = re.compile(r"(\d+)\s*/\s*(\d+)\s*MiB", re.IGNORECASE)
util_re = re.compile(r"(\d+)\s*%")

# 1. Collect GPU IDs that appear in the Processes section (if present)
busy_from_procs = set()
in_procs = False
for line in lines:
    if "Processes:" in line:
        in_procs = True
        continue
    if in_procs:
        if "No running processes" in line:
            continue
        # Typical process row: |  0   12345  python ... |
        m = re.match(r"^\|\s*(\d+)\s+\d+\s+", line)
        if m:
            busy_from_procs.add(int(m.group(1)))

# 2. Parse two-line GPU blocks
gpus = []
i = 0
while i < len(lines):
    line = lines[i]
    if pci_re.search(line) and "|" in line:
        cells = [c.strip() for c in line.split("|")]
        pci_idx = next((idx for idx, c in enumerate(cells) if pci_re.search(c)), None)
        gpu_id = None
        util = None

        if pci_idx is not None:
            # GPU ID is usually in the cell immediately left of PCI Bus ID
            for cand_idx in (pci_idx - 1, 1):
                if 0 <= cand_idx < len(cells):
                    m_id = re.match(r"^(\d+)\b", cells[cand_idx])
                    if m_id:
                        gpu_id = int(m_id.group(1))
                        break
            # Utilization % is usually in the cell right of PCI Bus ID
            for cand_idx in (pci_idx + 1, pci_idx + 2):
                if 0 <= cand_idx < len(cells):
                    m_u = util_re.search(cells[cand_idx])
                    if m_u:
                        util = int(m_u.group(1))
                        break

        # Look ahead 1-2 lines for memory and availability row
        used_mib = None
        total_mib = None
        unavailable = False
        for offset in (1, 2):
            if i + offset >= len(lines):
                break
            nxt = lines[i + offset]
            m_mem = mem_re.search(nxt)
            if m_mem:
                used_mib = int(m_mem.group(1))
                total_mib = int(m_mem.group(2))
                low = nxt.lower()
                if any(bad in low for bad in ("unavailable", "error", "lost", "offline")):
                    unavailable = True
                i += offset
                break

        if gpu_id is not None and used_mib is not None:
            gpus.append({
                "id": gpu_id,
                "util": 0 if util is None else util,
                "used_mib": used_mib,
                "total_mib": total_mib,
                "unavailable": unavailable,
                "has_proc": gpu_id in busy_from_procs,
            })
    i += 1

if not gpus:
    print("[ERROR] Failed to parse any GPU entries from mx-smi output.", file=sys.stderr)
    sys.exit(3)

free = [
    g for g in gpus
    if (not g["unavailable"])
    and (not g["has_proc"])
    and g["util"] <= max_util_pct
    and g["used_mib"] <= max_used_mib
]

# Prefer lowest used memory, then lowest GPU ID
free.sort(key=lambda g: (g["used_mib"], g["id"]))

if len(free) < count:
    summary = ", ".join(
        f"GPU{g['id']}(util={g['util']}%,mem={g['used_mib']}/{g['total_mib']}MiB,proc={g['has_proc']})"
        for g in gpus
    )
    print(
        f"[ERROR] Requested {count} idle GPU(s), but only found {len(free)}. "
        f"Detected: {summary}",
        file=sys.stderr,
    )
    sys.exit(1)

selected = [str(g["id"]) for g in free[:count]]
print(",".join(selected))
PY