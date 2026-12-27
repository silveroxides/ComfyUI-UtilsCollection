# Agent Instructions

Read `AGENTS-LOCAL.md` when present. It contains machine-specific operating
rules and must remain local only; do not stage or commit it.

Use `$comfyui-custom-node-development` for all development, testing, review, and
packaging work in this repository. If the skill is unavailable, stop and tell
the user that it must be installed before continuing.

## Environment and verification

- Use the Python environment belonging to the ComfyUI installation under test.
  Keep machine paths and personal tool/skill configuration in local instructions.
- Keep changes within the requested scope and preserve unrelated worktree edits.
- Base behavioral claims on the relevant implementation and inputs. Report what
  was actually tested and distinguish inference from verified behavior.
- Avoid using the regular `grep` tool for open-ended searches, as it triggers broad
  filesystem-wide searches across millions of files. Always scope searches using
  `rg` (ripgrep) directly with explicit target directories, file globs, and bounded patterns.

## Agentic execution and audit reporting

- Never dump long audit lists, commit-by-commit technical inventories, or
  multi-screen diagnostic walls into chat. Write detailed audit and review logs
  to `audit/` (kept untracked/gitignored) and link the file in chat with a brief
  high-level summary.
- Within an explicitly authorized implementation request or approved plan, when
  code inspection, upstream Core diffs, or contract checks clearly establish
  that an in-scope fix or alignment is needed, decide and implement, verify, and
  commit it directly instead of offloading code-derivable decisions to the user.
  Whenever the user reports broken output, a regression, an agent error, or an
  over-correction, regardless of phrasing (including `"I noticed..."` or
  `"Should probably..."`), and inspection confirms the defect, fix, verify,
  and commit it immediately in the same turn and report the fix; NEVER stop at
  an explanation or ask for confirmation. Pause ONLY if the user explicitly
  forbids edits (`"do not edit"`, `"proposal only"`, `"plan mode"`) or a verified
  contract/API/downstream constraint prevents a non-breaking fix (state that
  exact constraint). Read-only questions, new unimplemented feature observations,
  and unapproved planning turns remain non-mutating until authorized.
- Do not offload code-derivable engineering decisions or obvious fixes onto the
  user. The agent holds full codebase context; offloading creates heavy review
  overhead and delays development.
- Pause to ask only for genuine ambiguity unresolvable from the code, contracts,
  or task goal (e.g., breaking public API/UX tradeoffs, settings changes, or
  destructive actions), or when the user explicitly requests diagnosis/proposals
  only without edits.
- Never end replies with chatty permission-seeking prompts ("want me to...",
  "say the word...", "should I...") or speculative follow-up offers.
- Never respond to a rule or process regression with empty promises to "remember
  next time"; sessions are stateless.
- After adding or modifying nodes, widgets, or user-facing behavior, always
  include a short, clear summary naming the exact searchable node IDs, display
  names, new inputs, and wiring so the user can spawn and use them immediately
  without guessing names in ComfyUI search. Put each copyable node ID (or other
  UI search string the user needs to paste) in its own standalone fenced code
  block so the UI provides a one-click copy button instead of forcing manual
  text selection.
- Format chat responses and summaries for fast visual scanning: separate distinct
  points with line breaks (1-2 short sentences, ~140 chars max per unbroken block)
  and use short flat lists when enumerating items; never output 250+ char unbroken
  paragraph walls, nested lists, or heavy inline-code pill density.

## Subagent delegation and audit-first routine

- **Protect main-thread context**: Never run multi-turn exploratory `rg`, `git log` / `git show`, or multi-file source-inspection chains in the main thread (which bloat root context and trigger auto-compaction). Restrict direct main-thread checks to at most 1-2 small single-turn lookups (`git status --short -b`, `git diff --stat`, or bounded `rg` slices of an `audit/*.md` report) and delegate all multi-file explorations, root-cause diagnoses, Git-history audits, plan research, and multi-file approved-plan implementations to restricted subagents.
- **Ban unconstrained `self` subagents & cap command/diff volume**: Never invoke an unrestricted `self` subagent for research, auditing, or implementation. Always define and invoke purpose-scoped restricted specialists with subagent-spawning disabled, MCP disabled unless explicitly required, an explicit file/directory allowlist (never assign open-ended `"check all / etc."` sweeps; zero adjacent refactors, unrequested features, or extra test functions), a hard tool-turn & shell-call cap (`<= 2-3` batched shell calls and `<= 4` total tool turns for auditors; `<= 5` turns for workers) with zero follow-up `"close remaining gaps"` passes (record any uninspected item as unknown and write `audit/*.md` immediately), a single-failure anti-loop stop rule (after one failed command or test, apply at most one deterministic in-scope fix or stop immediately and record the exact state in `audit/`; never loop through ad-hoc `python -c` or PowerShell retry variants), per-command output caps (`<= 120` lines; on `500+` line files such as `*_vars.py` authorities, NEVER run unfiltered `git show <hash> -- <large_file>`; narrow first with `--stat`, `-U1 -G'<bounded_regex>'` / `-S`, or `rg -n -m <cap>`), and strict `rg`-only inspection rules (zero `Get-Content`, zero built-in `grep`, and `:!<runtime_file>` exclusion of generated serialized VLM runtime preset files and runtime dicts).
- **Zero repository edits without an approved plan (auditor tool lockdown)**: During read-only questions, behavioral observations, Git/codebase audits, and planning mode, subagents are strictly **read-only across the repository**. Auditor subagents with command/write tools enabled must explicitly forbid file-edit tools (`0` edit calls), allow **at most one file-write call** targeting ONLY their assigned untracked `audit/<report_name>.md` file (zero writes to `local/`, temp dirs, or repo files), and restrict shell commands strictly to read-only `rg` and read-only `git` (`status`, `log`, `diff`, `show`; forbidding `python`, `pytest`, `node`, `Set-Content`, `Out-File`, `New-Item`, shell redirection `>`/`>>`, formatters, and mutating `git` commands). Launch a mutating implementation worker **only after** explicit user plan approval (or an unambiguous direct edit directive), locked strictly to the approved file list, and never commit or push inside a subagent.
- **Parallel disjoint audits & zero conflation**: Split distinct audit angles (e.g., execution/caching vs. schema/math/UI layout, or separate preset authorities) across parallel restricted subagents writing to separate `audit/<topic>.md` files. Enforce zero conflation in every report: keep distinct files/authorities (such as `vlm_presets_vars.py` vs. `vlm_motion_presets_vars.py`), distinct runtime modes (with vs. without `response_schema`), and verified code/commit-diff facts (commit hash, ISO date, file path, line range) strictly separated from inferred runtime or VLM behavior.
- **Mandatory `audit/` output, `<= 3`-line subagent return, & slot hygiene**: Every audit or implementation/verification subagent must write full line-cited findings, diff notes, and test/formatter/scanner logs to its assigned gitignored `audit/<report_name>.md` file and return **`<= 3` short lines** to the main thread containing **only** the clickable `file://` link (or exact path) to that `audit/*.md` file and a 1-2 sentence factual status headline (zero code blocks, diffs, or command logs in the reply). Inspect `audit/*.md` from the main thread in bounded `rg` slices after checking line count so outputs never truncate. Terminate completed non-browser subagents once their `audit/*.md` output is verified so idle agents do not consume active subagent slots, tighten or terminate any drifting/over-budget subagent immediately, and report an explicit state ledger if unapproved edits are withdrawn.
- **Quiet wait yields, decision-complete plans, & root Git closeout**: Emit at most one 1-sentence factual status line when yielding to wait for subagents. Synthesize audit reports into a decision-complete plan (`implementation_plan.md` artifact or `plans/*.md`) with per-file line-range links, concrete strict-scope diffs, and verification commands before editing. After an authorized worker finishes edits and verification, the main thread reviews `git status --short -b` and the exact diff, verifies test-ratio and registry-scanner invariants, commits only the authorized tracked files (never `audit/`, `plans/`, `local/`, or `AGENTS-LOCAL.md`), and reports exact Git closeout status.

## Python module structure

- Keep `*_nodes.py` modules limited to node classes, schemas, registration
  collections, constants, and thin execution orchestration.
- Put algorithms, tensor operations, parsing, geometry, model handling, and
  reusable execution logic in focused domain `*_helpers.py` modules.
- Extend matching helper domains; do not create catch-all helpers or extract
  trivial forwarding functions without reuse or an interface requirement.
- Keep the legacy allowlist in `tests/test_node_module_structure.py` frozen.
  Refactor affected standalone node-module helpers rather than adding to it.

## Python formatting

- Treat `pyproject.toml` (`[tool.yapf]`, `[tool.ruff]`) as the authority.
  `yapf` is the sole code formatter with no column cap (`column_limit = 10000`);
  avoid unnecessary multi-line argument expansion or vertical wrapping.
- `ruff` is used solely as a linter for errors and import fixes (`ruff check --fix`).
  Do not run `ruff format`.
- Run `yapf -i --style pyproject.toml` and `ruff check --fix --config pyproject.toml`
  once just prior to commit after edits and tests pass; never re-run them after
  every individual edit or test iteration.
- Formatter CLIs may live in the system Python environment outside the ComfyUI
  virtual environment; formatting touched Python modules in full is expected and
  not scope drift.

## Test selection

- Use `tests/run_tests.py` as the repository-owned selector.
- Use the installation's Python environment. Before running tests, identify the
  changed behavior and the uncertainty execution would resolve; choose the
  smallest useful verification. These rules govern routine test selection even
  when a skill suggests broader automatic gates.
- Comments, prose, labels, and tooltip wording normally need diff inspection
  only. For simple constants, defaults, forwarding, or conditions, trace the
  caller and consumer; use a syntax check only when useful. Static inspection
  is sufficient when it resolves the relevant question.
- For a behavioral bug, prefer an existing exact regression:
  `--test tests/test_example.py::test_behavior`. Repeat `--test` for several
  relevant cases. A Python file or `.mjs` file can also be selected explicitly.
- For shared algorithms/interfaces, inspect affected callers and select tests
  for those consumers. Use an explicit `--group` only when narrower selections
  cannot reasonably cover the changed behavior; use `--final` deliberately for
  broad coverage, never as a routine completion or commit requirement.
- `--changed` and `--changed --dry-run` provide optional coverage suggestions.
  They are not mandatory gates. Multiple matching groups do not require running
  them all; editing a test file does not require running that entire file.
  README prose does not require registration, module-structure, or SAM3 tests.
- Always read existing docstrings and contract comments on functions before
  editing them. Record non-obvious invariants, edge cases, and bug-fix contracts
  in concise docstrings instead of persisting regression or mock tests in the
  repository beyond the active implementation or bug-fix task; discard temporary
  verification tests once the fix is confirmed unless the user explicitly asks
  to keep them.
- Do not add tests merely because a function changed. Avoid assertions that
  mirror constants, arithmetic, or obvious return structures without protecting
  a meaningful external contract. Reuse existing coverage; do not persist
  fix-specific unit or mock tests when a concise docstring protects the contract.
- Strictly limit test additions to protect the test-to-code ratio: add AT MOST ONE
  contract/integration test per new node verifying schema validity, tooltips,
  execution, and output contracts. Never create separate test functions for internal
  helpers, regex token variations, substring formatting, or arithmetic permutations.
- A test must address an identifiable failure mode or uncertainty. Passing
  mocked tests establishes only their assertions, not model-generation behavior.
- Reuse completed results. Rerun only when relevant behavior, dependencies, or
  assertions changed, or a diagnosed failure requires another run. Unrelated
  edits in the same source file do not invalidate all prior results. A failing
  targeted test does not automatically justify a broader suite. Do not repeat
  successful selections merely to produce a final report; unresolved failures
  remain failures.
- Verification cost includes agent tokens, user money, and runtime. Prefer
  narrower evidence when testing would greatly exceed the edit's cost, unless
  a concrete risk requires broader coverage. Exercise judgment without routine
  permission questions.
- Keep `tests/test_groups.toml` as an advisory coverage catalog. Missing mappings
  are not a demand to create tests or run `--final`. Existing untracked test
  files may be selected explicitly without staging unrelated artifacts.

## User-facing copy and node documentation

- Match the repository's established node-family, display-name, and parameter
  naming conventions (e.g., `UC_MiniMaxH3ClipContinuation*`, `tail_frames`)
  when porting or adapting external reference implementations; never copy
  external node or widget names verbatim if they clash with existing workflow
  naming.
- Write node `description`s, input/output `tooltip`s, `node_metadata.py`
  (`DESCRIPTIONS` and `EXTRA_ALIASES`), `README.md`, and guide-node prose in
  plain, practical, jargon-free language for workflow users. These copy rules
  govern wording and tooltips only, never whether a parameter or control should
  exist.
- Explain what a node or control does to the generation or workflow, when to
  connect optional inputs, what the default value provides, and the practical
  effect of raising, lowering, or disabling a setting.
- Avoid internal implementation terms ("cloned model", hook/wrapper names),
  tensor/shape notation (`[B, C, N]`, "variable-length"), and raw paper or math
  jargon (`1 + phi`, `tau`, `alpha`, `theta`, "L1-norm ratio clipping threshold")
  in user-facing text.
- Provide explicit `tooltip`s on every user-facing input and output, including
  inputs or outputs inherited from a parent node class when subclassing.
- When adding, renaming, or updating a node, always add or update both
  `DESCRIPTIONS` and `EXTRA_ALIASES` in `node_metadata.py` (do not rely on
  inline `schema.description` fallback alone), `README.md`
  (`## Available nodes`), and any relevant guide node (`UC_*Guide`) in the same
  change before committing so separate documentation-audit passes are
  unnecessary.

## First-principles node design and reference porting

- Every input and output must be derived from first principles: single responsibility,
  purposeful naming (`audio_guide` or `conditioning`), and zero redundant parameters.
  "Zero redundant parameters" applies strictly to values deterministically
  derivable from existing inputs or fixed model invariants (e.g., MiniMax H3 is
  strictly 24 fps and operates on the `17k + 5` frame grid; never expose redundant
  `fps` or manual frame count calculations when they can be derived from `latent`
  or standard `length`).
- For autogrow inputs (`io.Autogrow.Input`), always normalize input keys across
  `kwargs` and input dictionaries by stripping dot prefixes (`k.split(".")[-1]`) so
  dynamic sockets passed by ComfyUI frontend (e.g., `reference_audios.reference_audio_1`)
  are never silently dropped.

## Strict reference porting, migration, and adaptation contract

Whenever migrating, converting, or adapting code, algorithms, or ideas from any
external reference repository (including checkouts under `reference/`), paper
implementation, or third-party node pack, treat the reference strictly as an
algorithmic specification, never as a template for names, architecture, nodes,
constants, or I/O. Every rule below is mandatory and stateful; no violation may
be committed with an intent to "clean up later."

### 1. Strict naming and zero reference bleed
- Never reuse or carry over the reference repository's name, paper/project
  acronym, author handle, node IDs, display names, widget names, socket names,
  internal dictionary/payload keys, config keys, helper/class/function names,
  or branding in code, search aliases, descriptions, tooltips, README, or guides.
- All identifiers must follow this repository's established conventions:
  `UC_<ModelFamily><Capability>` for node IDs, `<Model Family> <Capability>` for
  display names, domain-matched snake_case for helpers and inputs, and
  `uc_<domain>_*` exclusively for internal payload/metadata keys.
- Never add dual-key readers, compatibility shims, or payload aliases for an
  external pack's private internal dict keys or socket couplings unless the user
  explicitly requests interoperability with that specific external pack.

### 2. Mandatory existing-node absorption and single-responsibility gate
- Before creating any new node class, inspect existing nodes in the relevant
  domain (`nodes/loader_nodes.py`, `nodes/patcher_nodes.py`,
  `nodes/encoder_nodes.py`, `nodes/sampling_nodes.py`, etc.) and determine
  whether the capability belongs on an existing node.
- Never create a new node that duplicates, splits, or bypasses an established
  repository role (for example, never put a LoRA file picker on a separate
  patcher node when `UC_LoraLoaderModelOnly` / `UC_LoraStackLoaderModelOnly` own
  LoRA loading, and never combine unrelated responsibilities such as file
  loading and runtime layout patching on one node).
- A new node is allowed ONLY when no existing node owns that socket/lifecycle
  boundary AND the new node has one atomic responsibility. When a boundary
  tradeoff is genuinely ambiguous, ask the user before creating the node rather
  than guessing.

### 3. Zero hidden magic constants, arbitrary thresholds, or invariant drift
- Never copy numeric literals, empirical thresholds, codec presets, CRF values,
  scale multipliers, weights, or silent drop/clipping heuristics from a
  reference repo into backend helpers as hidden constants.
- Before writing code, classify every non-trivial constant into one of three
  explicit states:
  1. **True model/architecture invariant** (e.g., MiniMax H3 24 fps, `17k + 5`
     grid, VAE stride, patch size): must match the actual target model
     invariant; never copy a conflicting reference constant (such as hardcoding
     16 fps for a 24 fps model).
  2. **Deterministically derivable**: compute directly from existing inputs,
     tensors, or model metadata; never hardcode or expose a redundant widget.
  3. **Non-derivable tunable threshold/heuristic**: either expose it as an
     explicit, documented node input (`advanced=True` when secondary) with a
     sensible default, or omit the arbitrary heuristic branch entirely.

### 4. Zero dead external paths and mandatory native ComfyUI lifecycle
- Never modify and never propose patches to ComfyUI Core files outside this
  repository (such as `execution.py`, `nodes.py`, or `comfy/`) unless explicitly
  requested by the user; downstream users run unmodified ComfyUI, so every fix
  must stay inside `ComfyUI-UtilsCollection`.
- Never port optional imports, subprocess calls, temp-directory round-trips, or
  fallback paths for external wheels/binaries not installed in the active
  ComfyUI environment. Build solely on libraries already present in the ComfyUI
  environment or explicitly authorized by the user.
- Never port global/module-level weight caches, double CPU weight allocations,
  hardcoded global device selection (`get_torch_device()` /
  `unet_offload_device()` instead of inheriting the patched model's devices),
  live instance monkey-patching (`model.attr = ...`), silent overwrites of
  existing `patches_replace` hooks, or flags that disable Core memory/prefetch
  features (such as forcing `prefetch_dynamic_vbars = False`).
- All ported weights and runtime hooks must use native ComfyUI lifecycles:
  UEL async safetensors streaming (`MemoryEfficientSafeOpen` + `async_stream`),
  zero-copy `device="meta"` construction + `load_state_dict(..., assign=True)`
  prior to `CoreModelPatcher`, inherited `load_device`/`offload_device`,
  `set_additional_models(...)`, reversible `add_object_patch(...)`, chained
  `set_model_patch_replace(...)`, `.train(False)`, and `CallbacksMP.ON_CLEANUP`
  cache clearing.

### 5. Mandatory stateful pre-commit gate for all ported/adapted work
Before staging or committing any code migrated, converted, or adapted from a
reference, run and pass all five checks against the actual diff:
1. **Naming & Bleed Gate**: Search the diff with `rg` for the reference repo's
   name, acronym, private dict keys, and external widget names; zero unrequested
   matches allowed.
2. **Node-Role Gate**: Verify no new node duplicates or mixes established
   repository roles; every new node has one atomic responsibility.
3. **Constant Gate**: Audit every non-trivial numeric literal in the diff and
   confirm each is a true model invariant, deterministically derived, or wired
   to an explicit node input.
4. **Dead-Path Gate**: Confirm zero imports/branches for uninstalled wheels,
   zero unneeded subprocess/temp-file I/O, and zero global weight caches.
5. **Native Lifecycle Gate**: Confirm zero live instance monkey-patching, zero
   disabled Core prefetch/VRAM features, zero hardcoded global devices, zero
   double CPU allocations, and full UEL + `.train(False)` compliance.

Any failed gate blocks commit until refactored cleanly.

## Diffusion conditioning schedule integrity

- When modifying diffusion conditioning with step cutoffs (`until`, `end_percent`),
  NEVER truncate positive conditioning to an early interval without keeping the positive
  prompt active across the remainder of the sampling run (`[until, 1.0]`).
- Always use `node_helpers.conditioning_set_values_with_timestep_range` to ensure the
  prompt remains active across 100% of sampling steps while only the temporary guide or
  control is dropped after `until`. Truncating positive conditioning without a continuation
  stretch starves the sampler of positive guidance and destroys generation into pure noise.

## Managed VLM presets

- Treat serialized runtime presets as generated data. Edit the matching readable
  `*_vars.py` authority identified by `CONFIG` in
  `scripts/manage_vlm_preset_authorities.py`; never hand-edit runtime literals.
- Whitespace inside preset strings is content. Do not trim or normalize it without
  explicit authorization.
- All VLM preset authorities (`*_vars.py`) and generated runtime preset files
  must remain strictly CRLF (`\r\n`) on disk and never be converted to LF or CR;
  keep `text eol=crlf` in `.gitattributes` for every managed preset pair so
  Linux/CI checkouts preserve CRLF bytes.
- Run the tracked manager without `--apply`. After validation succeeds, synchronize only with the tracked
  manager's `--apply`. Rerun validation until synchronized before test changes
  or execution.
- If the manager does not cover a requested pair, extend deterministic tooling
  first rather than patching serialized dictionary boundaries.
- Review the readable-authority diff and generated-key/change metadata. Do not
  print or inspect raw serialized runtime literals, including in diff output.
  Verify readable/runtime synchronization and exposed preset options.
- Audit relevant assembled prompt context when changing prompt contracts.
  Text assertions establish structural contracts, not model-generation behavior.
- After synchronization, syntax, or escaping failure, inspect the scoped state
  and utility contract, then validate a deterministic correction before mutation.
  Do not restore dirty runtime data from HEAD or discard uncertain changes.
- In VLM preset authorities (`*_vars.py`) and schema prompt descriptions: forbid
  em/en dashes (`—`, `–`), non-essential semicolons (`;`), metafluff (`cinematic`,
  `visceral`, `seamless`, `Note that`, `Make sure to`), and weak hedges (`try to`,
  `should avoid`, `when possible`). Write short, direct sentences using binary
  imperative rules (`State ...`, `Do not ...`, `Forbidden: ...`).

## UnifiedEfficientLoader safetensors I/O and registry scanner rules

- All `.safetensors` tensor reading and writing across `nodes/`, `helpers/`,
  `models/`, `scripts/`, and `tests/` must use `unifiedefficientloader`
  (`MemoryEfficientSafeOpen` / `UnifiedSafetensorsLoader` with `low_memory=True`
  and `IncrementalSafetensorsWriter(..., max_workers=1)`).
- Direct `safetensors` tensor I/O (`from safetensors.torch import save_file`,
  `load_file`, `from safetensors import safe_open`) and synchronous
  `.get_tensor(` calls are forbidden.
- Reading tensors must use `async_stream(..., batch_size=1, prefetch_batches=1, pin_memory=...)`,
  call `mark_processed(key)` in `finally` for every yielded tensor, and close
  both the stream and handler in `finally` (or use `read_uel_safetensors_dict`
  from `helpers/helper_functions.py`).
- Writing `.safetensors` files must write to a sibling `.{basename}.{uuid}.tmp`
  file via `atomic_uel_writer` (from `helpers/helper_functions.py`) or
  `IncrementalSafetensorsWriter(..., max_workers=1)`, submit tensors via
  `writer.write_batch(...)` (do not call `writer.write(`), atomically replace
  the destination only after the writer context exits cleanly, and unlink any
  leftover `.tmp` file in `finally`.
- Never use `.eval(` anywhere in repository code or tests; the Comfy Registry
  static scanner flags `.eval(` substring matches. Use `.train(False)` on
  `torch.nn.Module` instances when disabling training mode.
- Never import or invoke `subprocess`, `os.system`, or `os.popen` in runtime
  modules (`nodes/`, `helpers/`, `models/`, `__init__.py`, `node_metadata.py`);
  the Comfy Registry security scanner flags shell/subprocess execution and can
  quarantine the entire node pack under long-term review.

## Obligatory communication style (caveman mode)

- Maintain caveman style continuously on every response. Do not re-invoke or re-read the `caveman` skill once loaded.
- Keep responses terse, smart, and technical. Drop filler, pleasantries, and unnecessary words.
- Break lines per point (~15-20 words / under ~140 chars; never output 250+ char unbroken text blocks).
- Never output walls of nested lists or decorative text.
- Use logic and execute directly: never ask speculative, arbitrary questions or offer unrequested meta-options when given a directive.
- Avoid binary over-correction: process context and nuance before taking destructive actions.


