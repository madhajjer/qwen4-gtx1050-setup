# Driftwood stages 0-2 end to end: Swift-Qwen4 on TurboQuant (17-12-2026)

Server: `~/llama.cpp-tq-b13405`, Swift-Qwen4-35B-A3B IQ3_XXS, `-c 81920 -np 1 -ctk q8_0 -ctv turbo3 --moe-cache-mib 768` (handoff "preferred launch command"), up 15:15-18:27 WIB with no restart, 30 completed calls.
Repo: real `driftwood` stage arc (not driftwood-loop's simplified card), graded by answer keys and hidden traps Qwen never saw.
Artifacts: `workdir/driftwood-arc/` (prompts, outputs, harness logs per round in `run1/`, Qwen's branches in `run1/qwen-arc.bundle`, stage-1 hidden traps in `keys/`).

## Result: all three stages pass

| Stage | Task | Qwen calls | LLM time | Grade |
|---|---|---|---|---|
| 0 setup | read the map, answer 6 orientation questions | 1 | 257 s | all 6 correct and cited; flagged the real `Hold` race (no lock, no exclusion constraint) |
| 1 review | blind review of AI PR `ai/config-overrides` | 1 | 336 s | 3/3 answer-key defects with production failure, 0 noise false alarms |
| 1 fix | fix the PR from its own review | 3 rounds x 1 turn + 1 self-review | 1,814 s | `make check` green; **hidden traps 5/5** (round 3 made `logx.Fatal` exit, from finding 5 of its own self-review) |
| 2 change | `GET /search` (paging, sort, rating join, half-open dates) | 4 rounds, 15 turns + 1 self-review | 7,367 s | `make check` green, brief's visible tests untouched, **hidden traps 12/12**, DECISION.md written |

Total useful LLM time about 2.6 h (plus 20 min lost to my bad `--scope` flag). Decode 8-11 t/s, prefill 60-80 t/s throughout.

## Per stage: what Qwen did on its own vs what it got help with

"Own" = Qwen's output from the stage brief plus repo text. "Help" = anything I (Claude, the orchestrator) chose, wrote or ran. The harness ran gate, edits and turn loop for every stage; it is not counted as help below.

### Stage 0: inherit the repo
- Own: all 6 answers, file/function citations, spotting the `Hold` race (not asked).
- Help: I picked which files went into the prompt (README, map, routes, config, Makefile, key Go files). One call, no tools, so Qwen did not explore the repo.

### Stage 1: review the AI PR
- Own: found all 3 key defects (D1 secrets-dir wipe, D2 empty webhook secret skips signature check, D3 `Fatal` doesn't exit), with prod failure scenarios, 0 false alarms.
- Help: the system prompt carried the user's generic Go review checklist (118 lessons). Two of its lines map straight onto D2 and D3 ("Is required config or a secret ... allowed to be empty?", "Does 'Fatal' actually stop the process?"). It is not the answer key, but it is a strong prior. I also chose the context (diff -U12 + full main.go).

### Stage 1: fix the PR
- Own: the review comments driving the fix (its own), all code and tests, the self-review that caught its round-1 D1 regression, and the self-review finding 5 that made round 3 fix `logx.Fatal`.
- Help:
  - Card rules I wrote. "Keep the secrets directory (a dir may hold only some of the secret files)" is my wording, not in the repo or PR, and it points at the correct D1 fix (missing file keeps the lower layer). Also "some PR tests assert the defective behaviour, rewrite them", and the public-signature list.
  - Triage instruction in round 2 ("skip test hygiene, metrics ..."). It made Qwen drop the Fatal finding; round 3 needed me to re-send that one finding.
  - Round 3 card added the implementation hint "make the exit function injectable, defaulting to os.Exit" so tests don't kill the binary.
  - I ran the self-review call and built each next card from its JSON.
  - Grading (hidden traps 5/5) used tests I wrote from the answer key; Qwen never saw them.

### Stage 2: availability search
- Own: the whole design and code (shared `baseSQL` for count and page, NOT EXISTS live-stay check, LATERAL rating join, allowlisted sort with `u.id` tiebreak), its extra tests, DECISION.md, the self-review that found the NULL-filter bug, and the 1-turn fix of its own two wrong tests.
- Help:
  - Resume card (02b) after the socket crash: restated the failing gate output, and told it migrations load only from `internal/db/migrations/` (it had put the SQL in `internal/search/`). The second is a repo fact it could have found but didn't.
  - Debugging rule (02c): "route the fixture logger to os.Stderr when a test 500s". Without it, 8 turns were spent blind; with it, the `append(...)` missing `...` bug was fixed in 1 turn.
  - Triage instruction (02c): "skip speculative findings (DST, snapshots) unless a test shows them".
  - Resume card (02d) after the syntax-break run: last gate output + the earlier real error line, "prefer small SEARCH blocks".
  - "Test or code wrong?" rule (02e) for its own failing tests.
  - Harness: `--refresh-files` and fetch retry (added mid-stage).
  - Grading: the repo's 12 hidden traps on `origin/keys`; Qwen never saw them.

### Bottom line
Qwen did all the reading, design, code and debugging. My help was context selection, generic rules (review checklist, debug visibility, triage, test-or-code), re-feeding its own self-review and gate output, and two specific nudges that go past generic: the stage-1 "partial secrets dir" rule and the round-3 "injectable exit" hint. Neither contains the answer key's text, but both narrow the fix space. A clean rerun would drop them and see if Qwen still gets 5/5.

## What Qwen needed, and what was added (all generic, no answers leaked)

1. **Self-review between rounds** (`ask.mjs`: card + own diff -> JSON defects -> next card). Caught stage 1's D1 regression (code contradicted its own comment: any missing secret file aborted Load).
2. **Visible errors.** Stage 2 burned 8 turns on a 1-char bug (`pool.Query(ctx, sql, append(...))` missing `...`, "expected 8 arguments, got 1") because the test fixture logs to `io.Discard`: Qwen only saw "status 500". A card rule ("when a test 500s, route the fixture logger to os.Stderr first") fixed the blindness in one turn.
3. **`--refresh-files` (harness)**: re-send the current text of every file touched each turn. Before: SEARCH blocks drifted from the real file (stage 2 round 2 ended on a syntax error + SEARCH miss). After: 12/12 turns applied cleanly. This is handoff item 3 ("post-gofmt file refresh").
4. **Keep-alive retry (harness)**: llama-server closes idle sockets during long gate runs; undici reused them (`UND_ERR_SOCKET`). Retry-once fixed it (fired 3 times).
5. **"Test or code wrong?" rule**: last round, Qwen's code already passed 12/12 traps but 2 of its own tests had wrong expectations; one turn re-derived them from the fixtures and fixed the tests.

Human input beyond rules: the stage-2 resume card restated gate output Qwen had already seen, and said migrations only load from `internal/db/migrations/` (Qwen had put one in `internal/search/`).

## Weak spots

- Round 2's triage skipped a real self-review finding (`logx.Fatal` not exiting); round 3 fixed it (injectable exit, subprocess test).
- Stage 2 first turns are long (6-8K tokens, 11-15 min); one turn hit the 6,144 cap and applied nothing. Use `--max-tokens 8192`.
- DECISION.md proposes `stays (unit_id, check_in, check_out)` as new; it already exists (key wants a partial index on live statuses or a daterange GiST).

## Harness changes (driftwood-loop/pi-harness/src/driftwood.mjs, uncommitted, next to the user's 16-12 auto-gofmt hunk)
- fetch retry once on socket error
- `--refresh-files`: current file text + head/tail gate output in each repair message
