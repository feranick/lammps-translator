# lammps-translator: planning and session context

A new chat starts with: "Read planning.md and start."

## What this is

A deterministic **translator + checker** for LLMs: the LLM writes a structured study (the flexible part), the translator computes everything else (no model, no guessing), an independent checker confirms the result, and errors go back to the LLM as fixable messages.

- **Name / CLI / MCP:** `lammps-translator` / `lmpt` / `lmpt-mcp`; repo github.com/feranick/lammps-translator; a submodule of llm-translators (key `lmpt`).
- **Domain:** atomistic simulation with LAMMPS 4 Jul 2026 (Debian package build: MPI + OpenMP, MANYBODY, KSPACE, MOLECULE, RIGID, MEAM, ML-SNAP, EXTRA-*; no REAXFF, no GPU).
- **Typical requests:** "elastic constants and vacancy energy of Cu with EAM"; "surface energy of Si(100) with Tersoff"; "density, RDF and diffusion of SPC/E water at 300 K"; "thermal expansion of Cu-30Ni, then a feat model with that material".
- **Study:** `system` (lattice | molecules | data) + `potential` (metal units) or `forcefield` (real units) + ordered `stages` (energy, minimize, nve/nvt/npt, elastic, eos, vacancy, surface, thermal_expansion) + `expect`, `procs`, `queue`, `run` {timeout_s, mem, procs, queue, after, after_mode}.
- **Independent checks:** a reference implementation (pair styles, Ewald, EAM with LAMMPS's splines, bonded terms) on every run; virial vs energy (eos), Born, Cauchy, energy drift, masses; benchmarks (lattice sums, Madelung, Cauchy, FBD86 Cu, Tersoff Si, equipartition, NVE, SPC/E, feat chain).

**The other translators** (same design, all in llm-translators):

- **build123d-translator** (`b3dt`): goal → build123d solid, STEP, script.
- **fea-translator** (`feat`): study → Gmsh mesh, CalculiX deck, results.
- **cfd-translator** (`cfdt`): study → OpenFOAM case, results; the reference for SLURM behaviour.
- **openmodelica-translator** (`omct`): system models over time with OpenModelica.
- **llmt-runtime** (`llmt_runtime`): the shared code (SLURM layer, job states, memory, workers, requests, the MCP server's common code). Its `TRANSLATOR_CHATS.md` and `PLANNING.md` say what changed and what is open.

## Interconnections and conventions

- **feat:** results' `feat_material` {E MPa, nu, density kg/m3, alpha 1/K} is a feat `material` as is. Chain benchmark `chain_feat_cantilever` (skipped without `fea_translator`).
- **The router** (llm-translators docs/ROUTER.md) places runs using `validate_studies`' `estimate` {minutes, procs, mem_mb}, `caps.mem_mb`, `request_name`, and `after_since` (2026.11.18.1) for `run.after`.
- MCP servers may sit on different machines: pass specs between tools, not paths; `get_file` returns base64.
- **Versions:** `YYYY.MM.DD.x` (two-digit month and day), set only in `lammps_translator/__init__.py`; `pyproject.toml` reads it (`dynamic = ["version"]`); no per-file `Version:` headers. Every release gets a `CHANGELOG.md` row (what and why, with the run or job that showed it); keep `README.md` current.
- **Shared behaviour is fixed in llmt-runtime,** never patched in lmpt's wrappers. lmpt declares only a floor (`llmt-runtime>=X` in `pyproject.toml`, `requirements-standalone.txt`'s tag, the README install line). Order: push the runtime, then lmpt, then pin in llm-translators.
- **Author:** Nicola Ferralis. He commits, tags and pushes from the Mac; answers give one `git add -A && git commit -m "<version>: <what>" && git tag <version> && git push && git push --tags` line per repo, and the pin (`cd ~/Software/llm-translators && ./llmt pin lmpt && git add -A && git commit -m "Pin lmpt <version>" && git push`).
- Concise answers, paste-ready commands. Python ≥ 3.10; extras `[mcp, test, lammps]`. Long tests on servers run in tmux.

## Architecture

```
lammps_translator/
  format.py     study format, validation (run keys: executor.RUN_KEYS)
  data.py       masses, lattices, built-in molecules
  build.py      atoms, topology, data files (our own numbering)
  potential.py  potential files, force fields, LAMMPS commands
  deck.py       LAMMPS inputs per stage (tagged LMPT print lines)
  lammps.py     finds and runs LAMMPS (own process group, MPI plan), kill_all
  results.py    log, dump, ave/time readers
  analysis.py   Cij, EOS, block averages, RDF, MSD
  refcalc.py    the independent reference implementation
  runner.py     one study end to end, with its checks and execution record
  bench.py      benchmarks
  executor.py   lmpt's sizing (atoms per rank, memory, time estimate) and thin wrappers over llmt-runtime's SLURM layer
  runtime.py    RT = llmt_runtime Runtime with lmpt's hooks
  stale.py      GUARD = llmt_runtime Server (stale installs, tool wrapper, deadline)
  workers.py    llmt_runtime workers with lammps.kill_all as cleanup
  io_util.py    JSON read / atomic write helpers
  api.py, cli.py, mcp_server.py
tests/  test_lmpt, test_slurm (llmt-runtime's fake SLURM), test_server, test_runtime, test_decks, conftest
```

## Environment

- **Mac (Apple Silicon):** development, the Claude app, `~/Software/lammps-translator` and `~/Software/llmt-runtime`.
- **Development sandbox:** aarch64 Ubuntu 22.04, Python 3.10; LAMMPS from the PyPI wheel (`pip install lammps mpich`, `LD_LIBRARY_PATH=~/.local/lib`). llmt-runtime from the checkout on `PYTHONPATH`. It kills background processes after about 3 minutes: long benchmarks run on the servers.
- **Servers:** carbonio (12 CPUs, 6 cores × 2), mochi (40 CPUs, 20 cores × 2, 62.9 GB), the DGX Sparks spark-5da5 and spark-0808 (one SLURM cluster, homes not shared). LAMMPS 4 Jul 2026 at `/usr/bin/lmp`, potentials `/usr/share/lammps/potentials`. Shared install `/opt/llm-translators` (releases, `current`), machine settings in `/etc/llm-translators/env`; deploy: `cd /opt/llm-translators/src && sudo git pull && sudo git submodule update --init && sudo ./llmt deploy --test`.
- **SLURM:** single-node on carbonio and mochi; `CR_CORE_MEMORY` with no default memory on mochi (jobs must ask for memory). Accounting disabled on mochi.

## State (dated log, newest first)

- **2026-11-28, 2026.11.28.5:** `context_new_version.md` renamed `planning.md` and brought up to date, as llm-translators' create_new_translators.md says.
- **2026-11-28, 2026.11.28.4:** the last per-file `Version:` headers removed (tests). 110 tests in the sandbox (with LAMMPS).
- **2026-11-28, 2026.11.28.1–3:** single version source, `io_util.py`, potential-info cache, vectorized readers, `Study.analyse` and format checks split per kind, phase timings, `tests/test_decks.py`, `CHANGELOG.md`.
- **2026-11-18, 2026.11.18.1–3:** `run.after` / `after_mode` (llmt-runtime's `after_problems`; `waiting` state in lmpt's own `study_state` through `waiting_detail`); always a SLURM job, refused without SLURM (runtime 2026.11.18.2); run pool through `workers.make_pool` (`WorkersNotPermitted` reaches the caller; runtime 2026.11.18.5).
- **2026-11-09, 2026.11.09.1–6:** moved onto llmt-runtime in three phases (workers and memory; the SLURM layer with lmpt's sizing as hooks; the MCP server's common code). Tests stop the server pool at session end and default `$USER`.
- **2026-11-07, 2026.11.7.1:** node memory caps `run.mem` (`caps.mem_mb` for the router); pool workers watch their parent; `request_name`.
- **2026-10-25, 2026.10.25.1–2:** clusters of several nodes (`LMPT_SLURM_NODE`), shlex parsing of `LMPT_SLURM_ARGS`, stale servers, failures not cached, tools within `wait_s` (`run_benchmarks` + `bench_status`). Tests independent of the host name (the Sparks).
- **2026-10-22, 2026.10.22.1:** estimates in `validate_studies` for the router.
- **2026-10-20, 2026.10.20.1–2:** per-study `run` settings and `LMPT_MAX_*` caps; ranks capped at atoms / `LMPT_ATOMS_PER_RANK`; tests independent of `config/env`.
- **2026-10-18, 2026.10.18.1–6:** SLURM execution. mochi: the first run failed in mpirun (Open MPI 5 'allocation-overload': fewer cores than ranks); fixed with whole cores per rank. Then mochi: madelung_nacl job 2482, 9-rank NVT job 2483 (9 cores, reliable, 12.8 s); three 9-rank studies at once (jobs 2484–2486) reliable; two side by side (2516/2517) once each job asked for its memory (mochi gave every job 60000M by default); a running job collected after an app restart (2521). carbonio: madelung_nacl job 5515, 2-rank NVT job 5516 (reliable, T 39.8 K).
- **2026-10-16, 2026.10.16.1–2:** first version. Sandbox (LAMMPS 22 Jul 2025): reference check exact (≤ 1e-13) for lj, morse, buck, eam, eam/alloy, eam/fs, bonded terms; Ewald 2e-7 (LAMMPS's erfc). carbonio (LAMMPS 4 Jul 2026): all 10 benchmarks pass (spce_water: ρ 0.9972 g/cm3, U −46.60 kJ/mol, O–O peak 2.725 Å, 535 s; chain_feat_cantilever 0.36 %).

**Still to do:**

- One real lmpt SLURM benchmark on an idle node with the current release (`LMPT_EXECUTOR=slurm LMPT_SLURM_MIN_MINUTES=0 lmpt bench --queue`, then `squeue` empty).
- `extend`: `take_extension` in `lammps._wait`, `hooks.solver_left_s`, an `extend` tool and `api.extend` over `RT.jobs.extend_request` (the runtime side exists). With `LMPT_SLURM_TIME=timeout` raising a running job's limit usually needs an admin (mochi job 3177); `max` avoids it.
- A measured `LMPT_ATOMS_PER_RANK` on mochi (2000 is a rule of thumb).

## Lessons (from b3dt, feat, cfdt and this one)

1. Research the backend first; list unverified assumptions in the README, each with what catches it.
2. Never rely on the backend's numbering: atoms, types, coefficients and strains are ours; LAMMPS only evaluates.
3. Exact checks where possible (reference vs LAMMPS: 1e-14), loose only with a reason (erfc polynomial 2e-7, kspace accuracy).
4. Every run checks itself. Validate before running; every error says the fix.
5. Compute things the way the backend does: EAM files are read line by line (rest of line discarded); tail corrections' pressure is not −dE/dV (box relax stalls).
6. Keep `study_format` compact. Long runs: pending + progress + ETA; tell the user when to come back.
7. Jobs must ask for whole cores (Open MPI 5) and for their memory (SLURM may give each job the whole node otherwise).
8. Tests must not depend on the machine: its `config/env`, its host name, `$USER`.

## Open ideas

Reference implementations of Tersoff and SW; hybrid (molecules on surfaces); tensile MD (stress–strain); phonons (fix phonon); Green–Kubo viscosity and thermal conductivity; melting point by two-phase coexistence; Yeh–Hummer correction for D; chemical potentials for compound defects.
