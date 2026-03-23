# Action Selector Controller Plan

Date: 2026-03-23

## Goal

Replace the current learned total-length controller from a per-candidate utility regressor
with a true decision-level action selector over discrete round actions such as:

- `target_only`
- `single_step`
- `speculative_len_2`
- `speculative_len_k`

## Why

- The current learned controller predicts per-candidate utility and then selects the max.
- That works, but it still frames training as independent candidate scoring rather than
  a direct "pick one action for this round" problem.
- We want the training objective and runtime API to match the actual control problem
  more directly.

## Work Phases

### Phase 1: Inspect and design
- [x] confirm the minimal artifact shape for decision-level action selection
- [x] confirm how to map existing grouped-by-decision examples into one label per decision
- [x] decide whether to preserve backward compatibility with candidate-utility artifacts

### Phase 2: Training path
- [x] add an action-selector training function for learned total-length decisions
- [x] define label encoding from best candidate total length per decision
- [x] persist enough metadata in the artifact to decode action classes at runtime

### Phase 3: Runtime path
- [x] add action-selector inference API on the artifact
- [x] route `learned_total_length` runtime selection through the selector when present
- [x] keep `target_only` / `single_step` / speculative length dispatch explicit

### Phase 4: Validation
- [x] update unit tests for artifact loading, training, and runtime selection
- [x] run targeted tests
- [ ] run at least one real-model smoke compare if the path is stable

## Risks

- Existing artifacts use `prediction_mode="candidate_utility_ms"`, so runtime and loader
  changes must be backward compatible.
- Decision-level labels collapse candidate-level supervision, so some useful signal may be
  lost unless we preserve action metadata carefully.
- The current real-model correctness limitations on the maintained HF path remain separate
  from this controller refactor.

## Implementation Notes

- Chosen implementation:
  - keep the current "one candidate action = one feature row" representation
  - switch the total-length learner from per-row regression to grouped
    cross-entropy over each decision's candidate set
- New artifact mode:
  - `prediction_mode = "candidate_action_logit"`
- Backward compatibility:
  - runtime still accepts old `candidate_utility_ms` artifacts
  - `LearnedRoundControllerArtifact.score_total_length_candidate(...)` and
    `select_total_length_candidate(...)` now provide a shared runtime path for both
    artifact types
- Margin handling:
  - `proposal_cost_model_margin_ms` is kept only for utility-calibrated
    `candidate_utility_ms` artifacts
  - it is bypassed for `candidate_action_logit` artifacts because logits are
    relative preferences, not millisecond-valued gains
