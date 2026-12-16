"""Backward-compatible map from legacy labels / control files to the canonical control-space identifiers.

Data-only table plus a lookup; no rollout code and no torch import. The record of every historical configuration, with the
file:line evidence, is docs/naming.md. Original result files are never renamed: this module reads them.

    from naming import classify_control, classify_label
    classify_control("results/experiments/edm2_img512/controls/as_r3_N4_s124.json")
    # -> {'config': 'D_S1_fixed_end', 'space': 'S1_restricted_history',
    #     'constraints': [... 'fixed_endpoint' ...], 'extras': [], ...}

`space` is a canonical identifier (S1_restricted_history / S2_full_history) only when the stored configuration matches the
space; a space whose terminal coordinate was fixed historically carries `fixed_endpoint` in `constraints`. Everything else
has `space = None` and its exact deviation in `constraints` (active named constraints) and `extras` (what else differs).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

S1, S2 = "S1_restricted_history", "S2_full_history"
CONSTRAINTS = ("constant_velocity_exactness", "fixed_endpoint", "grid_coupling", "fixed_initial_scale",
               "restricted_denoiser_history")
EXACT = ("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling")  # S2 restrictions (free terminal coordinate)
S2_SET = EXACT
S1_SET = EXACT + ("restricted_denoiser_history",)
SPACE_CONSTRAINTS = {S1: S1_SET, S2: S2_SET,
                     "S3_unrestricted_weights": ("fixed_initial_scale", "grid_coupling"),
                     "S4_unrestricted_causal": ("grid_coupling",)}

# Legacy words (directive section 4, plus c1/c2/c3). 'restricted'/'band'/'ours3' name a history mask, not a full configuration:
# for historical runs add fixed_endpoint (see classify_control).
LEGACY_LABELS = {
    "ours3": S1, "restricted": S1, "band": S1, "ours3_restricted": S1,
    "A4no2": S2, "FINAL A": S2, "FINAL B": S2, "ours full": S2, "ours_full": S2, "recipe B": S2, "full": S2,
    "tableau": "denoiser_form",
    "c1": "constant_velocity_exactness", "c2": "fixed_endpoint", "c3": "grid_coupling",
}
# Caveats that the one-word map cannot carry.
LEGACY_NOTES = {
    "ours3": "history mask only; historical EDM-family runs are S1 + fixed_endpoint, flow-time runs (sit_xl2/flowdcn controlled) are NOT S1 (velocity band)",
    "A4no2": "tableau arm with c1+c3: S2 exactly (free sigma_N); A4all = S2 + fixed_endpoint; A4no1 / A4no3 are not S1-S4",
    "FINAL A": "cost = mmd (CLS); FINAL B = mmd_patch cost, same space S2; the cost is not a constraint",
    "recipe B": "mmd_patch cost + A4no2 tableau (S2, free endpoint); CLAUDE.md 'Recipe B only'",
    "tableau": "denoiser_form (src/tableau.py: a_k, B, optional evaluation level s); NOT the baseline word 'tableau read-off'",
}


def _c(*names):
    return list(names)


FE = "fixed_endpoint"
# config id -> description. constraints: active named constraints; extras: other deviations from S1/S2.
CONFIGS = {
    # ---- EDM-family (denoiser form, DDIM-step increments u_{k+1} = r u_k + (1-r) Dhat, sigma_N = 0.002) -------------------
    "D_S1_fixed_end": dict(space=S1, constraints=_c(*S1_SET, FE), extras=[],
                           note="family ours3: Dhat mixes D_k, D_{k-1}, D_{k-2}, weights sum 1; sigma_N fixed 0.002"),
    "D_S1_free_end": dict(space=S1, constraints=_c(*S1_SET), extras=[], note="family ours3 with free_end (learned log sigma_N)"),
    "D_S1_xi": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "restricted_denoiser_history", FE),
                    extras=["free_evaluation_offsets_xi"], note="ours3 + xi (network queried at sigma_k exp(xi_k)); grid_coupling dropped"),
    "D_S1_cfg": dict(space=None, constraints=_c(*S1_SET, FE), extras=["learned_per_step_guidance_weight"], note="c5cfg"),
    "D_S1_free_start": dict(space=None, constraints=_c("constant_velocity_exactness", "grid_coupling", "restricted_denoiser_history", FE),
                            extras=["free_initial_level"], note="V2 free start"),
    "D_S1_plus": dict(space=None, constraints=_c(*S1_SET, FE), extras=["history_band_enlarged"], note="family ours3+i-j: band plus listed weights"),
    "D_S2_fixed_end": dict(space=S2, constraints=_c(*S2_SET, FE), extras=[], note="family full / dss (our own code): all C[k,j], j<k; sigma_N fixed 0.002"),
    "D_S2_xi": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", FE), extras=["free_evaluation_offsets_xi"],
                    note="family dss + xi; grid_coupling dropped"),
    # ---- tableau form (a, B, tau): structure.py arms, FINAL, toy2d, flow ports ------------------------------------------------
    "T_S2": dict(space=S2, constraints=_c(*S2_SET), extras=[], note="A4no2 tableau: c1 + c3, a_0 fixed, a_N free"),
    "T_S2_fixed_end": dict(space=S2, constraints=_c(*S2_SET, FE), extras=[], note="A4all / mmdfix / msefix / sigmaN a0p*: c1+c2+c3, a_N fixed"),
    "T_S2_free_start": dict(space=None, constraints=_c(*S2_SET), extras=["free_initial_level"], note="A4no2s (FINAL A'): a_0 learned"),
    "T_no_exactness": dict(space=None, constraints=_c("fixed_initial_scale?", FE, "grid_coupling"), extras=["row_sums_free"],
                           note="A4no1 (c2+c3, no c1); fixed_initial_scale unresolved (see docs/naming.md ambiguity A3)"),
    "T_no_grid_coupling": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", FE),
                               extras=["free_evaluation_times_tau"], note="A4no3 (c1+c2): S2 + xi-like free tau, fixed endpoint"),
    "T_unconstrained": dict(space=None, constraints=[], extras=["free_evaluation_times_tau", "row_sums_free"], note="A3 / A2 / A2o (GS coordinates)"),
    "T_tied_weights": dict(space=None, constraints=_c(*S2_SET), extras=["weights_tied_or_grid_frozen"], note="E6 arms a (B=DDIM(a)), b (B=AB3(a)), c (grid frozen)"),
    # ---- flow-time velocity-increment form (sit_xl2/controlled, flowdcn/controlled, optimal_v1) ------------------------------
    "V_band3_fixed_end": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling", FE),
                              extras=["restricted_velocity_history_3"], note="x_{i+1} = x_i + dt_i sum w_j v_j over the 3 latest velocities, t_N = 1"),
    "V_band3_free_end": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling"),
                             extras=["restricted_velocity_history_3"], note="free_end: learned t_end"),
    "V_band3_xi": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", FE),
                       extras=["restricted_velocity_history_3", "free_evaluation_offsets_xi"], note="fdcn --xi"),
    "V_band2_fixed_end": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling", FE),
                              extras=["restricted_velocity_history_2"], note="ours2 (sit) / optimal_v1 (v_prev extrapolation)"),
    "V_timesteps_only": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling", FE),
                             extras=["weights_frozen_euler"], note="tonly"),
    "V_weights_only": dict(space=None, constraints=_c("constant_velocity_exactness", "fixed_initial_scale", "grid_coupling", FE),
                           extras=["restricted_velocity_history_3", "grid_frozen_uniform"], note="wonly"),
    "V_full_fixed_end": dict(space=S2, constraints=_c(*S2_SET, FE), extras=["velocity_increment_coordinates"],
                             note="family dss in our code: full history, equivalent class to S2 + fixed_endpoint (argued, not run: ambiguity A2)"),
    "V_free_euler": dict(space=None, constraints=[], extras=["no_history", "free_step_lengths", "free_evaluation_times_tau"], note="free_euler"),
    "P_S2_velocity": dict(space=S2, constraints=_c(*S2_SET), extras=["velocity_form_coordinates"],
                          note="parameterization/ hc / w / data: full lower-triangular W, t_{k+1} = t_k + row sum, t_N <= 1-1e-6 free"),
    # ---- baselines and other families -------------------------------------------------------------------------------------
    "B_official_learned": dict(space=None, constraints=[], extras=["official_baseline_code"], note="DSS / BezierFlow / GS / GAS / LD3 / AMED / GITS: not a control space of ours"),
    "B_toy_tableau_readoff": dict(space=None, constraints=[], extras=["official_baseline_code", "evaluation_level_s_may_differ_from_a"], note="toy2d_src/*.ctl.json"),
    "O_not_a_sampler": dict(space=None, constraints=[], extras=["analysis_output_or_grid_study"], note="schedule_v1/v2, analytic, consolidated, rescored"),
}

# (regex over the path relative to results/experiments, predicate on the parsed JSON or None, config id). First match wins.
_ANY = lambda d: True  # noqa: E731
RULES = [
    # analysis outputs that are not controls
    (r"^edm2_img512/pmp/(?!.*\.md)", lambda d: "n" not in d and "a" not in d and "dt" not in d, "O_not_a_sampler"),
    (r"^(schedule_v1|schedule_v2)/", None, "O_not_a_sampler"),
    (r"^optimal_v1/", None, "V_band2_fixed_end"),
    (r"^free_euler/", None, "V_free_euler"),
    # baselines
    (r"^toy2d(_src|_generic)/.*\.ctl\.json$", None, "B_toy_tableau_readoff"),
    (r"^edm2_img512/(learned|gas|gas_endpt|gits|dss_fix)/", None, "B_official_learned"),
    (r"^(flowdcn|sit_xl2)/(controlled/controls/(dssgrid|bezgrid|bez_|dss_fdcn|dss_full|dss_fix)|grid)", None, "B_official_learned"),
    (r"^sit_xl2/controlled/controls/dss_fix", None, "B_official_learned"),
    # tableau form: structure arms
    (r"^edm2_img512/structure/controls/st_A4all", None, "T_S2_fixed_end"),
    (r"^edm2_img512/structure/controls/st_A4no2", None, "T_S2"),
    (r"^edm2_img512/structure/controls/st_A4no1", None, "T_no_exactness"),
    (r"^edm2_img512/structure/controls/st_A4no3", None, "T_no_grid_coupling"),
    (r"^edm2_img512/structure/controls/st_A(2|2o|3)_", None, "T_unconstrained"),
    # FINAL / analysis controls (tableau)
    (r"^final_ours/edm2/controls/finAs", None, "T_S2_free_start"),
    (r"^final_ours/analysis/E6/(edm2|sit)/controls/(E6|BE6)", None, "T_tied_weights"),
    (r"^final_ours/(edm2/(termcost|sigmaN)|analysis/E4b)/.*", lambda d: d.get("constraints") == [1, 2, 3], "T_S2_fixed_end"),
    (r"^final_ours/(sit|flowdcn)/termcost/.*", lambda d: d.get("fixed_endpoint") is True, "T_S2_fixed_end"),
    (r"^(final_ours|sit_xl2/final_ours)/.*controls/", lambda d: d.get("constraints") in (None, [1, 3]) and d.get("fixed_endpoint") is not True, "T_S2"),
    (r"^parameterization/controls/", None, "P_S2_velocity"),
    (r"^core_checks/train_sit", None, "T_S2"),
    (r"^toy2d(_src|_generic)/toy_[a-z_]+/N\d+_s\d+\.json$", None, "T_S2"),
    (r"^core_checks/smoke_train", None, "T_S2"),
]


def _history_rule(rel: str, d: dict) -> str | None:
    """Rules driven by the control's own fields (family / xi / free_end / cfg_w); path decides EDM-family vs flow-time."""
    fam = d.get("family")
    if fam is None or "dt" not in d:
        return None
    if re.search(r"/(dssgrid|dss_fix|dss_fdcn|dss_full|bez)", rel) or "optimizer" in d or str(d.get("stage", "")).startswith(("official", "dss_fix")) or fam in ("bezierflow",):
        return "B_official_learned"  # official DSS / BezierFlow search output, not our design code
    flow = rel.startswith(("sit_xl2/", "flowdcn/", "dit_xl2/"))
    xi_on = bool(d.get("xi_enabled") or d.get("xi_on") or (d.get("xi") and any(abs(x) > 0 for x in d["xi"])))
    if flow:
        if fam == "ours3":
            return "V_band3_xi" if xi_on else "V_band3_free_end" if d.get("free_end") else "V_band3_fixed_end"
        return {"ours2": "V_band2_fixed_end", "tonly": "V_timesteps_only", "wonly": "V_weights_only",
                "dss": "V_full_fixed_end"}.get(fam)
    if "cfg_w" in d:
        return "D_S1_cfg"
    if d.get("free_start"):
        return "D_S1_free_start"
    if fam == "ours3":
        return "D_S1_xi" if xi_on else "D_S1_free_end" if d.get("free_end") else "D_S1_fixed_end"
    if fam in ("full", "dss"):
        return "D_S2_xi" if xi_on else "D_S2_fixed_end"
    if fam.startswith("ours3+"):
        return "D_S1_plus"
    return None


def classify_control(path, root: str | Path | None = None) -> dict:
    """Canonical record of a legacy control JSON (path under results/experiments, or an already-parsed dict plus `path`)."""
    p = Path(path)
    parts = p.parts
    rel = "/".join(parts[parts.index("experiments") + 1:]) if "experiments" in parts else str(p)
    full = p if p.is_absolute() or root is None else Path(root) / p
    try:
        d = json.loads(full.read_text())
    except (OSError, ValueError):
        d = {}
    cid = _history_rule(rel, d) if isinstance(d, dict) else None
    if cid is None:
        for pat, pred, c in RULES:
            if re.search(pat, rel) and (pred is None or (isinstance(d, dict) and pred(d))):
                cid = c
                break
    if cid is None:
        return dict(config=None, space=None, constraints=None, extras=["unclassified"], path=rel)
    rec = dict(CONFIGS[cid], config=cid, path=rel)
    if isinstance(d, dict) and FE in rec["constraints"]:
        end = d["sigmas"][-1] if "sigmas" in d else d.get("a", [None])[-1] if "a" in d else d.get("t_end")
        if end is not None:
            rec["fixed_endpoint_value"] = end  # sigma_N for denoiser form (0.002 for the historical grid), a_N for tableaux
    rec["cost"] = d.get("objective") or d.get("loss") or d.get("cost") if isinstance(d, dict) else None
    return rec


_STEM = re.compile(r"^(ours_|ctl_)?(?P<stem>.*?)(_N\d+)?(_s\d+)?(_(ema|final|it\d+|best_val|val10k|50k))*$")


def classify_label(label: str, experiment: str | None = None) -> dict:
    """Canonical record of a legacy label: either a legacy word (see LEGACY_LABELS) or a results.jsonl method name /
    control stem (e.g. 'ours_finB_N4_s123_ema', 'ours_st_A4no2_N6_s124', 'ours_as_r3_N4_s125'). Stems that depend on the
    experiment folder (mmdlast in edm2 vs sit) need `experiment`."""
    if label in LEGACY_LABELS:
        return dict(label=label, canonical=LEGACY_LABELS[label], note=LEGACY_NOTES.get(label, ""))
    stem = _STEM.match(label).group("stem")
    table = [(r"^fin(A|B)$|^(A|B)$|^B(mmdfree|msefree)$", "T_S2"), (r"^finAs$", "T_S2_free_start"),
             (r"^(st_A4no2)$", "T_S2"), (r"^st_A4all$|^(tc_(mmd|mse)fix)$|^Bm(mmd|mse)fix$", "T_S2_fixed_end"),
             (r"^tc_msefree$", "T_S2"), (r"^st_A4no1$", "T_no_exactness"), (r"^st_A4no3$", "T_no_grid_coupling"),
             (r"^st_A(2|2o|3)$", "T_unconstrained"), (r"^as_full(_init)?$", "D_S2_fixed_end"), (r"^as_r3$", "D_S1_fixed_end"),
             (r"^(freeend)$", "D_S1_free_end"), (r"^(v3xi|mmdxi)$", "D_S1_xi"), (r"^c5cfg$", "D_S1_cfg"),
             (r"^(mmd|mmdlast|msek|mse|v4a|v5fd|v6rbf|v7cls|kf3|c3rbfbank|mb64cos|pu_.*|cs_.*|tv_T\d|rc_.*|mmd_sd\d)$", "D_S1_fixed_end")]
    for pat, cid in table:
        if re.match(pat, stem):
            if experiment and experiment.startswith(("sit_xl2", "flowdcn")) and cid == "D_S1_fixed_end":
                cid = "V_band3_fixed_end"
            return dict(CONFIGS[cid], label=label, config=cid)
    return dict(label=label, config=None, space=None, constraints=None, extras=["unclassified"])


def _selftest(root: str | Path = "results/experiments", sample: int = 4000) -> dict:
    """Classify a sample of real control files (those with a/B or dt/C) and report counts per config."""
    import collections
    import os
    counts, unclassified = collections.Counter(), []
    for dp, _, fn in os.walk(root):
        if any(s in dp for s in ("/ckpt", "/feats", "vendor", "/repo", "/refs", "/stats")):
            continue
        for f in fn:
            if not f.endswith(".json"):
                continue
            q = os.path.join(dp, f)
            try:
                if os.path.getsize(q) > 5e6:
                    continue
                d = json.load(open(q))
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict) or not ({"a", "B"} <= set(d) or {"dt", "C"} <= set(d)):
                continue
            r = classify_control(q)
            counts[r["config"]] += 1
            if r["config"] is None:
                unclassified.append(q)
    return dict(counts=dict(counts), unclassified=unclassified)


if __name__ == "__main__":
    import sys
    res = _selftest(sys.argv[1] if len(sys.argv) > 1 else "results/experiments")
    for k, v in sorted(res["counts"].items(), key=lambda x: str(x[0])):
        print(f"{v:6d}  {k}  {CONFIGS.get(k, {}).get('space')}")
    print("unclassified:", len(res["unclassified"]), res["unclassified"][:10])
