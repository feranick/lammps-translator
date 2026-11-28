"""test_decks.py — fast, LAMMPS-free tests: generated in.lammps DSL guards across all stage kinds,
io_util primitives, potential file_info caching, vectorized results readers, and executor sizing helpers.
"""
from __future__ import annotations

import os
import re

import numpy as np

from lammps_translator import executor as X
from lammps_translator import io_util, potential, results, runner


def _lj_study(stages: list[dict]) -> dict:
    return {
        "system": {"lattice": "fcc", "a": 5.3, "elements": ["Ar"], "size": [3, 3, 3]},
        "potential": {"style": "lj", "eps": 0.0104, "sigma": 3.405, "cutoff": 8.5, "shift": True},
        "stages": stages,
    }


def _extract_tags(deck_text: str) -> list[str]:
    return re.findall(r'print "LMPT (\S+)', deck_text)


# ------------------------------------------------------------------------------------------- DSL guards
def test_generated_decks_cover_all_stage_kinds_and_tags(tmp_path):
    stages = [
        {"kind": "energy"},
        {"kind": "minimize", "box": "iso"},
        {"kind": "nve", "T": 40, "steps": 200},
        {"kind": "nvt", "T": 40, "steps": 200, "rdf": {"pairs": [["Ar", "Ar"]]}, "msd": {"of": ["Ar"]}},
        {"kind": "npt", "T": 40, "P_bar": 0.0, "steps": 200},
        {"kind": "elastic", "strain": 1e-3, "relax": True},
        {"kind": "eos", "strain": 0.02, "n": 5, "relax": False},
        {"kind": "vacancy", "element": "Ar", "relax": True},
        {"kind": "surface", "miller": [1, 0, 0], "layers": 2, "vacuum": 12.0, "relax": True},
        {"kind": "thermal_expansion", "T": [40, 60], "steps": 1000},
    ]
    out = runner.inputs("all_stages", _lj_study(stages), tmp_path / "all_stages")
    assert "error" not in out
    inputs = out["inputs"]
    assert "00_setup/in.lammps" in inputs
    assert "initial" in _extract_tags(inputs["00_setup/in.lammps"])

    expected_tags = {
        "01_energy/in.lammps": {"E"},
        "02_minimize/in.lammps": {"cycle1", "cycle5", "final"},
        "03_nve/in.lammps": {"final"},
        "04_nvt/in.lammps": {"final"},
        "05_npt/in.lammps": {"final"},
        "06_elastic/in.lammps": {"ref", "s1p", "s1m", "s6p", "s6m"},
        "07_eos/in.lammps": {"v0", "v2", "v4"},
        "08_vacancy/in.lammps": {"perfect", "vacancy"},
        "09_surface/in.lammps": {"bulk", "slab_unrelaxed", "slab"},
        "10_thermal_expansion/in.lammps": {"T0", "T1"},
    }
    for rel, must_have in expected_tags.items():
        text = (tmp_path / "all_stages" / rel).read_text()
        assert text.isascii(), f"non-ASCII character in {rel}"
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        assert any(ln.startswith("units metal") for ln in lines), f"missing units in {rel}"
        assert any(ln.startswith("read_data ") for ln in lines), f"missing read_data in {rel}"
        assert any(ln.startswith("pair_style ") for ln in lines), f"missing pair_style in {rel}"
        i_units = next(i for i, ln in enumerate(lines) if ln.startswith("units "))
        i_read = next(i for i, ln in enumerate(lines) if ln.startswith("read_data "))
        i_pair = next(i for i, ln in enumerate(lines) if ln.startswith("pair_style "))
        assert i_units < i_read < i_pair, f"bad command order in {rel}"
        tags = set(_extract_tags(text))
        assert must_have <= tags, f"{rel}: missing tags {must_have - tags}"


# ------------------------------------------------------------------------------------------- io_util
def test_io_util_roundtrip_and_cleaning(tmp_path):
    p = tmp_path / "data.json"
    io_util.write_json(p, {"a": 1, "b": [2.5, "x"]})
    assert io_util.read_json(p) == {"a": 1, "b": [2.5, "x"]}
    assert io_util.read_json(tmp_path / "missing.json", default={"empty": True}) == {"empty": True}

    cleaned = io_util.clean_json({
        "arr": np.array([1.0, float("nan"), float("inf")]),
        "i": np.int64(7),
        "b": np.bool_(True),
        "f": np.float64(3.25),
    })
    assert cleaned == {"arr": [1.0, None, None], "i": 7, "b": True, "f": 3.25}
    assert io_util.to_float("1.5e-3") == 1.5e-3
    assert io_util.to_float("nan") is None
    assert io_util.to_float("nan", finite=False) is not None
    assert io_util.to_float(True) is None
    assert io_util.is_num(3) and not io_util.is_num(False) and not io_util.is_num(float("nan"))


# ------------------------------------------------------------------------------------------- potential cache
def test_potential_file_info_cache_invalidation(tmp_path):
    f = tmp_path / "fake.eam"
    f.write_text("comment\n29 63.546 3.615 FCC\n10 0.1 10 0.1 5.0\n")
    info1 = potential.file_info("eam", f)
    assert info1["cutoff"] == 5.0 and info1["mass"] == 63.546
    # Mutating returned dict must not corrupt cache
    info1["cutoff"] = 999.0
    assert potential.file_info("eam", f)["cutoff"] == 5.0
    # Updating file on disk (new mtime_ns) invalidates cache
    f.write_text("comment\n29 64.0 3.615 FCC\n10 0.1 10 0.1 6.5\n")
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    info2 = potential.file_info("eam", f)
    assert info2["cutoff"] == 6.5 and info2["mass"] == 64.0


# ------------------------------------------------------------------------------------------- results readers
def test_vectorized_read_dump_and_read_ave_vector(tmp_path):
    dump = tmp_path / "forces0.dump"
    dump.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: ATOMS id type x y z fx fy fz\n"
        "2 1 1.0 2.0 3.0 0.1 -0.2 0.3\n"
        "1 1 0.0 0.0 0.0 -0.1 0.2 -0.3\n"
    )
    d = results.read_dump(dump)
    assert list(d["id"]) == [2.0, 1.0]
    assert np.allclose(d["fx"], [0.1, -0.1])

    empty_dump = tmp_path / "empty.dump"
    empty_dump.write_text("ITEM: ATOMS id fx fy fz\n")
    de = results.read_dump(empty_dump)
    assert len(de["id"]) == 0

    ave = tmp_path / "rdf.txt"
    ave.write_text(
        "# comment\n"
        "100 2\n"
        "1 0.5 1.2 0.1\n"
        "2 1.5 2.4 0.8\n"
        "200 2\n"
        "1 0.5 1.3 0.2\n"
        "2 1.5 2.5 0.9\n"
    )
    blocks = results.read_ave_vector(ave)
    assert len(blocks) == 2 and blocks[0].shape == (2, 4) and np.isclose(blocks[1][1, 2], 2.5)


# ------------------------------------------------------------------------------------------- executor sizing
def test_executor_cap_ranks_mem_args_and_run_keys(monkeypatch):
    monkeypatch.setenv("LMPT_ATOMS_PER_RANK", "100")
    used, warns = X.cap_ranks(8, 250, cores=2)
    assert used == 2 and len(warns) == 2

    monkeypatch.setenv("LMPT_SLURM_ARGS", "--mem 8G --partition=main")
    assert X._args_mem_text() == "--mem=8G"
    assert X.mem_mb_for(4, 1000) == 8192

    monkeypatch.setenv("LMPT_SLURM_ARGS", "--mem-per-cpu 2G")
    assert X._args_mem_text() == "--mem-per-cpu=2G"
    assert X.mem_mb_for(3, 1000) == 6144

    st = X.status()
    for k in X.RUN_KEYS:
        assert k in st["run_keys"]
