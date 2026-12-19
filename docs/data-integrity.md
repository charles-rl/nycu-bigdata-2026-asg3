# Dataset integrity: locking `./data` read-only

Applies to: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`
Implemented: 2026-12-19 · helper: `scripts/verify_data.py` · manifests: `~/.asg3_manifests/`

## 1. Why

The dataset is the scoring ground truth for the assignment. Two failure modes matter:

1. **Mutation** — a script (or a sub-agent) overwrites, truncates, re-sorts, or
   re-encodes a CSV, so metrics computed later describe a different dataset than the
   one the grader uses.
2. **Hallucination / substitution** — a script "helpfully" generates a missing CSV,
   invents a holdout split, or writes a placeholder `sample_submission`-shaped file
   into `data/`, which then silently gets scored as if it were real.

Design goal: make accidental writes impossible for ordinary processes, make deliberate
writes *detectable and attributable*, and make the preflight refuse to run rather than
repair anything.

Note `data/` is gitignored (`.gitignore:2`), so git is not an integrity record for the
dataset. The external manifest is.

## 2. What is in place

### 2.1 SHA-256 manifest, outside the repo

`~/.asg3_manifests/` (mode `0555`, files `0444` — outside the repo so repo tooling and
`git clean` never touch it, and it cannot be edited in place):

| File | Content |
| --- | --- |
| `data.sha256` | `sha256sum` of every file under `./data`, paths repo-root relative |
| `data.dirinfo` | `dev=64512 inode=58498050 mode=555` — identity of the locked directory |
| `INDEX.sha256` | `sha256sum` of `data.sha256` + `data.dirinfo` (manifest tamper detection) |
| `README.md` | regeneration + verification commands |

Baseline hashes (also the values printed by the preflight):

```
dea87d5921049e0e0e8f1369eaaa28dbfae1022f399aad1f2d010937e9721797  ./data/sample_submission.csv
182a2047ead87dfb46da98084ee621318eba3b1fa1c20e63d778fa66185a1cf8  ./data/test.csv
758dbf17caa8db4ef2e58f51900375d4f39f58377e9f9da06457995af7f7fb57  ./data/train.csv
```

### 2.2 Filesystem lock

```bash
chmod -R a-w ./data   # files → 0444
chmod 555 ./data      # dir  → dr-xr-xr-x
```

`555` keeps `r` and `x`: reads and path traversal still work (traversal needs `x`, and
`555` grants it to everyone — it does **not** block entering the directory). What `555`
removes is `w` on the directory, which is what blocks `creat`/`unlink`/`rename` inside
it. Verified blocked: `touch data/_probe`, `>> data/train.csv`, `mv data/train.csv …`,
and `open("data/train.csv","a")` from Python all fail with `Permission denied`
(`Errno 13`).

### 2.3 Preflight helper: `scripts/verify_data.py`

Strictly read-only — no writes, no creates, no downloads, **no fallback data
generation**. Checks in order:

1. manifest and its sidecars match `INDEX.sha256` (so the manifest cannot be edited to
   "approve" a changed file);
2. every manifest entry exists, is a regular file (not a symlink), and hashes equal;
3. **no file under `./data` is absent from the manifest** — this is the
   hallucination/synthesized-CSV guard;
4. the three expected CSVs exist, are non-empty, and carry the expected header columns
   (schema guard against a substituted dataset);
5. nothing under `./data` has a write bit (detects the lock being stripped);
6. `./data` is still the same directory as at lock time (`dev` + `inode` + `mode`).

Exit codes: `0` pass · `1` integrity mismatch · `2` setup error (manifest or `data/`
missing). Flags: `--manifest`, `--data-dir`, `--allow-writable-data` (only for an
approved re-lock window), `--no-lock-check`.

Runner integration:

```python
import sys; sys.path.insert(0, "scripts")
from verify_data import verify
if not verify().ok:
    raise SystemExit("dataset preflight failed; refusing to run")
```

## 3. Audit findings

| Check | Result |
| --- | --- |
| Runtime | `docker` present (`/usr/bin/docker`); `podman`/`nerdctl` not installed |
| Containers bind-mounting `./data` | **none** — inspected all 4 containers (`vllm-gateway-gateway-1`, `searxng`, `searxng-nginx`, `searxng-valkey`); no mount source contains `asg3` |
| Runner scripts with bind mounts | none in the repo yet (no `Dockerfile`, no `docker-compose.yml`, no `.sh` before this change) — so `:ro` is a rule for future runners, codified below |
| Running as root? | **no** — `uid=1005(charles)`, `CapEff: 0000000000000000`, `sudo: a password is required` (no passwordless sudo) |
| Privilege bypass available | **yes — `docker` group membership** is root-equivalent: `docker run --rm alpine id -u` → `0`. A container can write through a bind mount as root, bypassing the `0444`/`555` bits entirely |
| Open write handles into `./data` at lock time | none (scanned `/proc/*/fd` for links into `./data`) — nothing had the CSVs open for writing before the lock, which would have kept a writable fd |
| Other copies of `train.csv`/`test.csv`/`sample_submission.csv` under `$HOME` | only the three inside `./data` — no substitution candidates |
| User cron jobs / systemd timers | no crontab; only `launchpadlib-cache-clean.timer` — nothing that could touch `./data` |
| ACLs / immutable flag on `./data` | no extra ACL entries; ext4 attrs `--------------e-` → no `+i` (setting it needs sudo) |
| Parent-directory hole | **real** — repo root is `drwxrwxr-x charles`, so a same-uid process can `mv data data.bak` and create a new `data`. Mitigated *detectably* by the `data.dirinfo` dev+inode pin (check 6) |

## 4. Container mount policy (`:ro`)

Every future runner that mounts the dataset must mount it read-only, and write outputs
to a separate path:

```bash
# docker / podman
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/outputs:/out:rw" <image> python /app/run.py
```

```yaml
# docker-compose.yml
services:
  run:
    image: <image>
    volumes:
      - ./data:/data:ro          # :ro is mandatory for ./data
      - ./outputs:/out:rw
    read_only: true              # optional hardening: container FS stays immutable
    tmpfs: [/tmp]
```

Rules:
- `./data` **always** `:ro`; never `-v ./data:/data` without the suffix.
- Containers must not run as root when they can avoid it (`user: "1005:1005"`); root in a
  container defeats the host permission bits on any path it can see.
- No container may write to `~/.asg3_manifests`.
- Preflight on the *host* before the container starts (the container's own copy of
  `verify_data.py` reads the same manifest if `~/.asg3_manifests` is mounted `:ro`).

## 5. Negative tests actually run

| Scenario | Observed |
| --- | --- |
| Append one row to a copy of `train.csv`, check against the real manifest | `FAIL hash mismatch for data/train.csv` (expected vs actual hash printed), exit 1 |
| Delete `test.csv` | `FAIL missing file listed in manifest` + `FAIL expected dataset file absent`, exit 1 |
| Add `fabricated_holdout.csv` to the dataset dir | `FAIL file in …/data not in manifest (possible synthesized data)`, exit 1 |
| Edit the manifest hash to "accept" the changed file | `FAIL SIDECAR TAMPERED: data.sha256 … INDEX.sha256 expects …` plus the hash mismatch, exit 1 |
| Edit `INDEX.sha256` | `FAIL SIDECAR TAMPERED: data.dirinfo …`, exit 1 |
| Byte-identical dataset inside a *replacement* directory | `FAIL … inode is 102247312 but the lock recorded 58498050: the dataset directory was replaced`, exit 1 |
| Strip the lock (`chmod 775 dir`, `chmod 664 files`) | `FAIL … is writable (mode drwxrwxr-x): the read-only lock has been removed` + per-file write-bit failures, exit 1 |
| Manifest path does not exist | `SETUP ERROR manifest not found`, exit 2 |

Each test ran against a throwaway copy under `/tmp`; the real dataset was re-verified
unchanged afterwards and the temp dirs were removed.

## 6. Remaining caveats

1. **Same-UID bypass.** `charles` owns everything. Any process at uid 1005 can
   `chmod 755 data` and rewrite the CSVs, or replace the directory. Permission bits are
   an accident barrier, not a sandbox against a hostile same-uid process. The real guard
   is check 2/3/6 against the externally stored, locked manifest.
2. **Root bypass.** Root ignores DAC. No passwordless sudo and no ambient capabilities,
   but **`docker` group membership is root-equivalent**, so container mounts are the main
   way this lock can be stepped over — hence the mandatory `:ro` policy.
3. **Manifest is single-copy.** It lives only on this host. If the host disk dies, the
   baseline hashes die with it. `outputs/.provenance` style practice: keep a second copy
   of `data.sha256` somewhere off-box (the hashes themselves are safe to publish — they
   are not the data).
4. **Dataset is not in git.** `data/` is gitignored, so `git status` will never show a
   dataset change. Always rely on the preflight.
5. **Hardening still available** (needs sudo, not applied):
   `sudo chattr +i data/*.csv && sudo chattr +i data` (immutable flag survives `chmod`,
   same-uid processes cannot undo it), a real read-only bind mount
   (`sudo mount --bind data data && sudo mount -o remount,ro,bind data`), or running the
   pipeline under a different uid that only has `r--` on the dataset.
