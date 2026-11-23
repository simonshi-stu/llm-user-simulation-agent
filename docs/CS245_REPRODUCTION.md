# CS245 independent reconstruction

This branch keeps three evidence tracks separate. Historical values are never
used as current results, thresholds, or baselines.

## Evidence tracks

### 1. Historical team recommendation work

- Team repository: `https://github.com/zoeshao0425/AgentSocietyChallenge`
- Read-only revision: `4f295742bb6fc83672bba7e5c45838959ac90326`
- Inspected paths under `example/`: `eval.py`,
  `myagent2_cot_planning.py`, `myagent2_batch_scorer.py`, and
  `myagent2_friend.py`
- File hashes are locked in `cs245-reproduction-lock.json`.
- The code represents other team members' 2025 recommendation work. It is not
  attributed to the user's historical direct/reflect contribution.
- Historical recommendation percentages are not independently reproducible
  from the available outputs and are not current measurements.

### 2. User's historical DeepSeek direct/reflect work

- Notebook SHA256:
  `c07615e42cb9c9e8851c1653ef603d7b10a8f0874d3702c52ec1ad13bbe81603`
- The notebook binds `deepseek-chat`, not Qwen.
- The public Track 1 snapshot contains 400 paired task/label files.
- Task SHA256:
  `983157e67610eaa3585d324e6508a70b48800470a4aeef68f60f7a54dc9acb38`
- Label SHA256:
  `3a63cced47b80437303916461c8f7ec679f144de2187dff5da9fda65d9d8fb60`
- The task records have no target timestamp or frozen-history cutoff. The
  embedded notebook outputs are historical evidence only; they were not
  rescored and do not establish a leakage-safe temporal reproduction.

### 3. New independent reconstruction comparison

The current real-data run uses Amazon 2014 Musical Instruments 5-core. It is an
Amazon reconstruction comparison, not a Yelp reproduction and not a Qwen
prediction.

- Baseline: `deterministic-token-affinity-v1`
- Scoring specification: `cs245.amazon.rec.token-affinity.v1`
- Prompt: not applicable
- Model/checkpoint: none
- Source SHA256:
  `03f9cc27ae13a454cb4ea6cb620fb10546cc1194ef921441d1c5f34addff2748`
- Parsed rows: 10,261
- Frozen history: 6,157 rows strictly before `2013-08-28`
- Source tasks: 400
- Aligned recommendation tasks: 374
- Excluded tasks: 26 whose target item was not observed before the cutoff
- Candidates: 20 per task from the 871-item prior-history pool
- Direct and batch-five schemes use identical candidate sets and scoring rules.
- Exact candidate permutations are required; labels are matched by item ID.
- Friend evaluation is not applicable because no legal local friend metadata
  is present.

The verified local result has 374/374 successful tasks, coverage 1.0, no parse
failures, and denominator 374 for both schemes. Both deterministic procedures
produce HR@1 `0.10962566844919786`, HR@3 `0.20855614973262032`, and HR@5
`0.31016042780748665`.

Receipt:

`E:\Projects\llm-user-simulation-agent-cs245-runs\run-20261123T085131Z-amazon-baseline\recommendation-v3\amazon-recommendation-receipt.json`

## Public course lineage

The official framework entry is
`https://github.com/tsinghua-fib-lab/AgentSocietyChallenge`. The observed
read-only `main` commit is
`4bf8c0ea63d5f6e70146419941defba7fe613c45`.

Files pinned from that commit:

| Path | SHA256 |
| --- | --- |
| `README.md` | `c11af1599acf655be2c953a584f04a696d9500653f8cacec4d8a1eaecff9a599` |
| `data_process.py` | `d222d7de14aac712019dca1ecb88d05598aa05543185ad8d9d1c97cd417aa82d` |
| `LICENSE` | `97e1f09a33277b144ba986f8b08841531e0a1fb8da23de61293f1afddf085765` |

The official README describes the two tracks and links Yelp as a separate data
source. Its MIT license covers repository software; it does not grant a license
to Yelp reviews or course task data.

The public course snapshot used for task/label lineage is
`https://github.com/simonshi-stu/review-agent`, observed at
`1a01ac844a0ab2c38673cb79bac4a0dbbb6422f8`.

- Track 1: 400 task/label pairs, IDs 0 through 399.
- Track 2: 384 task/label pairs, 20 candidate item IDs per task, with every
  ground-truth item present in its candidate set.
- Track 2 task SHA256:
  `5bb774a25397dcf051ec0475b59832a4738eb86f9da2338242c7a076d9a9562b`
- Track 2 label SHA256:
  `5246d8dfd3ca4364ed7b7d9ac97d6dfbfd113b476e6dafad1609d216484474ab`

These public task files do not carry target timestamps. They preserve task,
candidate, and label lineage but cannot prove strict prior-history filtering or
reconstruct the original per-task runtime context. Yelp assets are treated as
research-only and are not redistributed. No external terms are accepted and no
restricted mirror is used.

## Locked Qwen target

- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Revision: `cdbee75f17c01a7cc42f958dc650907174af0554`
- Status: `checkpoint unavailable`
- Local checkpoint, config, tokenizer, and compatible adapter: not found
- Actual model load or inference: not performed

The deterministic Amazon result does not substitute for the locked Qwen target.
No other usable local language-model checkpoint was verified.

## Real Amazon command

```powershell
$env:TEMP='E:\Projects\llm-user-simulation-agent\.tmp'
$env:TMP=$env:TEMP
$env:TMPDIR=$env:TEMP
$env:PYTHONPYCACHEPREFIX='E:\Projects\llm-user-simulation-agent\.cache\pycache'
py -3.10 -B .\cs245_reproduction.py amazon-baseline `
  --source E:\Projects\_archive-extras\llm-user-simulation-agent\Dataset\amazon_musical_instruments_p0\raw\reviews_Musical_Instruments_5.json.gz `
  --prepared-dir E:\Projects\_archive-extras\llm-user-simulation-agent\Dataset\amazon_musical_instruments_p0\prepared_v2 `
  --output-dir E:\Projects\llm-user-simulation-agent-cs245-runs\run-20261123T085131Z-amazon-baseline\recommendation-v3 `
  --seed 42
```

The command exited `0`. It re-parses the raw gzip, verifies that the normalized
records match it exactly, reconstructs the recorded temporal selection, freezes
candidate sets by SHA256, computes both rankings before loading labels, and
writes redacted aggregate/scoring outputs.

## Data and license boundary

The Amazon source is the UCSD Amazon Product Data 2014 Musical Instruments
5-core review file maintained by Julian McAuley's group. An explicit open data
license was not verified. It is used only for the authorized local research
run. Raw reviews, normalized records, tasks, labels, candidate IDs, and
per-task rankings are not publication candidates.

The public framework software is MIT-licensed. Dataset terms remain separate.

## Proposed release plan — not executed

- Destination: `https://github.com/simonshi-stu/llm-user-simulation-agent`
- Proposed branch: `release/cs245-independent-reproduction`
- Current status: destination documented only; no release branch was created or
  checked out, no remote was created, and nothing was pushed.

Proposed filtered publication list:

- `cs245_reproduction.py`
- `cs245-reproduction-lock.json`
- `amazon_p0.py`
- `memory_audit.py`
- `temporal_context.py`
- `rating_baselines.py`
- relevant tests under `tests/`
- `docs/CS245_REPRODUCTION.md`
- `docs/DATASETS.md`
- `docs/P0_IMPLEMENTATION_GUIDE.md`
- repository license and dependency metadata after a final license review

Excluded:

- raw or normalized reviews and review text
- user/item identifiers, task labels, candidate lists, and per-task rankings
- local run directories, caches, receipts containing local paths, and temporary
  files
- credentials, API keys, private notebook outputs, model weights, and adapters
- Yelp, Amazon, or other files without verified redistribution permission
- historical team files unless their license and attribution are reviewed

## Remaining Yelp gaps

The old processed Yelp directory and original prediction outputs do not exist
and are not required as inputs to this reconstruction. The remaining gap is a
new, authorized, timestamped Yelp cohort with a documented freeze policy.
Without it, the public 400/384 task snapshots remain lineage evidence only and
no per-task Yelp temporal reproduction is claimed.
