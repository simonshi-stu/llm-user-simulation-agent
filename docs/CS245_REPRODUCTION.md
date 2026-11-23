# CS245 reproduction branch

This branch adds a small, auditable harness for the two course tracks. It does
not treat synthetic fixtures or historical report values as model-quality
evidence.

## Locked protocol

- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Revision: `cdbee75f17c01a7cc42f958dc650907174af0554`
- Lock file: `cs245-reproduction-lock.json`
- User prompts: `cs245.user.direct.v1`, `cs245.user.reflect.v1`
- Recommendation prompts: direct, batch scoring in groups of five, and friend
  preference, all versioned in the lock file
- Runtime for the harness: Python standard library only
- Team reference: immutable revision
  `4f295742bb6fc83672bba7e5c45838959ac90326`; the four inspected source hashes
  are recorded in the lock file

No local 4B checkpoint path is currently authorized or available. The smoke
command therefore uses a deterministic fixture backend and records
`checkpoint_loaded=false` and `quality_evidence=false`.

## Contracts

User-simulation inputs contain only strictly prior history and target-item
context. Labels are supplied to the evaluator through a separate mapping.
Nested target-rating, target-review, answer, and ground-truth keys are rejected.
A successful prediction requires an integer star value from 1 through 5 and a
non-empty generated review.

Recommendation methods receive the same candidate objects. Rankings must be an
exact permutation of candidate IDs. Missing, extra, duplicate, malformed, or
truncated rankings fail. Failed tasks count as misses in HR@1/3/5, while
coverage and failure reasons are reported separately. Targets are matched by
item ID and never inferred from list position.

## Read-only reference audit

The inspected team `eval.py` delegates metric calculation to
`simulator.evaluate()` and does not define HR@1/3/5 denominators. The direct
planning agent can return the input candidate order after a parse failure. The
batch scorer uses groups of five but silently assigns `0.0` when an item score
cannot be parsed. The friend agent reads Yelp friend histories and returns
`None` after ranking parse failures. None of the three files enforces an exact
candidate-ID permutation.

These findings explain the stricter parser, coverage, and per-task diagnostics
in this harness. The inspected files do not verify the historical percentages
listed in the course brief. The course reference main commit observed during
this run is recorded in the lock file only as a read-only source snapshot, not
as proof of the original task cohort or output.

## Smoke

```powershell
$env:TEMP='E:\Projects\llm-user-simulation-agent\.tmp'
$env:TMP=$env:TEMP
$env:TMPDIR=$env:TEMP
$env:PYTHONPYCACHEPREFIX='E:\Projects\llm-user-simulation-agent\.cache\pycache'
python cs245_reproduction.py smoke --output-dir E:\Projects\llm-user-simulation-agent-cs245-runs\<run-id>\smoke
```

The fixture smoke runs:

- two synthetic Yelp-style user-simulation examples through direct and reflect;
- one synthetic Yelp recommendation task with ten candidates through direct,
  five-at-a-time scoring, and friend-preference ranking.

The output receipt records sample count, successes, failures, coverage, MAE,
within-one-star rate, HR@1/3/5, denominators, prompt hashes, model lock, and
runtime version.

## Evidence still required

Exact reproduction remains blocked on the frozen course cohorts, processed
Yelp/Amazon/Goodreads data, friend edges, original task IDs and labels, original
agent outputs or run reports, and a complete local checkpoint at the locked
revision. Once those assets are explicitly supplied, keep labels separate,
hash the cohort and assets, run all methods on identical candidates, and record
per-task outputs before comparing historical values.
