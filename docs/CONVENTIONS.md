# Conventions (from the 2026-12 clean-up onward)

Plain names first; internal codes only where they help trace a file. Terms are defined in docs/GLOSSARY.md.

## Version control
- Git versions code only: src/, scripts/, the *.py / *.sh / *.sbatch scripts inside results/experiments/ (collect, analysis,
  submission), and code documentation (CLAUDE.md, docs/CONVENTIONS.md, docs/GLOSSARY.md, docs/naming.md,
  docs/control_spaces_math.md). See .gitignore.
- Never versioned (local only): everything else under results/ (controls, scores, logs, samples, CSVs, tables, plots), data/,
  third_party/, feature banks, checkpoints, tracker CSVs, docs/REGISTRY.csv, docs/REGISTRY.md, docs/NAME_MAP.csv,
  results/ARCHIVE_README.md, and any file that holds numbers from runs.
- Commit code before launching runs that should be traceable, so the recorded commit is not marked dirty.

## Provenance inside every results file
- Every results file written by code in src/ or scripts/ stores the commit of the code that produced it:
  `code_commit` (git HEAD) and `code_dirty` (true if tracked code differed from that commit). Writers call
  `provenance.stamp(dict)` (src/provenance.py) on what they save; new writers must do the same.
- Experiment-local scripts (results/experiments/<name>/*.py) that write results also call `provenance.stamp`.
- Every results file also includes `plain_name` and `registry_row` (the docs/REGISTRY.csv row id it feeds, or "none" for
  diagnostics), once the run's registry row exists.

## Run names
- `<model>_<nfe>steps_<cost>_<space>_<endpoint>_seed<k>`, all lowercase, words not letters.
  Example: `sit_4steps_mmd_s2_freeendpoint_seed123`.
- model: sit, sitcfg2p0 (guidance written out when not the default), edm2, flowdcn, cifar10, ffhq, afhqv2, toymoonsflow ...
- cost: mmd, energy, paireddino, latentmse, lpips, ... (each in docs/GLOSSARY.md); feature network and target are added
  after the cost when not the default (DINOv2, teacher samples): e.g. `mmd-inception-realimages`.
- space: s1, s2, s3, s4 (defined in the glossary); endpoint: freeendpoint or fixedendpoint.
- Extra variations go at the end as words: `_tenxsteps`, `_batch256`, `_analyticfirststep`.
- Existing files keep their old names; docs/NAME_MAP.csv maps them to plain descriptions.

## New terms
- No new one- or two-letter codes (no A5, B5, D7, T5 ...). Name things in words.
- Any new term gets a line in docs/GLOSSARY.md before it is used in a file name, a tracker label or a report.

## Registry
- docs/REGISTRY.csv has one row per number the paper or tracker reports, with its control and results files, code commit and
  status (canonical / superseded / diagnostic-only / invalid). When an experiment finishes it appends its rows there (and
  marks rows it replaces as superseded, pointing to the new row) before its numbers go on the tracker.
- Tracker labels use the registry's plain names; internal codes appear only as a muted parenthetical or tooltip.

## Archive
- Nothing is deleted or moved for archiving. Archived groups are marked "archive" in docs/NAME_MAP.csv and listed with the
  reason in results/ARCHIVE_README.md.
