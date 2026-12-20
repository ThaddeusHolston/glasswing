# v2.1 revision and referee response

The strongest evidence is conditional. Two independently trained networks permit exact classification on all unseen group products with a compact fitted model. A third does not. In the pretrained experiments, the large effect of a targeted cut and the accuracy of a small linear probe answer different questions. We keep those endpoints separate.

## What changed

| Earlier gap | New test and location | Finding and remaining limit |
|---|---|---|
| 1. Training ended before generalization | Section 6, Figure 3, Tables 2 and 5. See `group.py` and `runs/literal*.json`. | At step 400 all three networks got 432/432 training products. They solved 1, 3 and 5 test products. Seeds 42 and 43 first reached 143 or more correct with full training accuracy at measured steps 3250 and 2250. Seed 44 never reached this criterion, including its extension to 5000. |
| 2. A symbolic replacement lost accuracy | Section 6 and Appendix C.2, Tables 2, 5 and 6. The fitting interface accepts 432 input pairs and centered logit vectors. | At step 3250 the three matrix fits got 144, 144 and 34 of 144. The matched bilinear alternatives got 54, 34 and 20. Perfect labels leave a positive logit error. The operator family, shared alphabet and sign term are assumptions. |
| 3. An engineered backup was the only example | Section 5, Figure 2 and Table 1. See `ablate.py`, `runs/neck.json` and `runs/gqa.json`. | Fixed mean replacements reveal real changes in conditional importance. Most large increases were initially negative. A gain can reflect relief from interference. It alone cannot establish self-repair. |
| 4. Dense reachability and nonlinear responses | Sections 3 to 5, Figures 1 and 2, Tables 3 and 4. | Structural savings remain zero at the dense output. Smaller probes improve signed superposition. No measured amplitude licenses integer moment decoding of the pretrained model. A relative residual in percent cannot be converted to an absolute half-tick guarantee. |
| Checklist and review layout | Main pages 1–9, references 10, appendices A–E on 11–21, checklist 22–28. | The 16 questions follow the last appendix. Item 5 records the absence of a public release. Item 9 leaves human ethics attestation outstanding. All text and figures remain anonymous. |

## How stable was the blind extraction?

F evaluates both positions, L skips unused final-position computations for the first token. The two implementations use the same seeds and splits. L ran first. F was a separate replication of the pilot after the L failures. F at 3250 was fixed by prior work on seed 42. Neither the time points nor the implementation choices provide six independent replicates.

| Seed | F network / fit | Top variance rank | Spectral ratio | Scalars | Residual energy | Polar cosine over 576 | L network / fit at 5000 |
|---|---|---|---|---|---|---|---|
| 42 | 144 / 144 | 4 | 81.656 | 380 | 0.5928% | 0.99141 | 144 / 80 |
| 43 | 144 / 144 | 5 | 344.504 | 415 | 1.4270% | 0.99251 | 124 / 81 |
| 44 | 58 / 34 | 4 | 184.836 | 380 | 38.3336% | 0.12651 | 140 / 58 |

Each score counts correct products out of 144. F mean fit accuracy was 74.54%. The F44 extension matched its entire earlier parameter hash at 3250 and reached 120 / 70 at 5000. Two correct fits had 24 proper polar factors each. The early F42 sign character already satisfied all 576 equations at 400, despite just 27 correct fitted products. The hard projection got 80 hits at 3250 on F42 and kept all initial determinant signs. One ablation cannot establish an optimizer impossibility result. The two non-pilot seeds split one success and one failure.

A symmetric lookup could fit at most 127, 131 or 132 test labels because only noncommuting pairs seen in both orders on test force an error. The smaller balanced numbers 60.07%, 60.07% and 61.81% score a different distribution. The fit and network can both fail after a large spectral break. Even the L42 network with perfect generalization does not give a perfect fit.

## Which effects changed?

The test sets comprise 80 prompts per task. The 40 other prompts alone determine the cut order. Intervals are conditional, pointwise 95% bootstrap intervals. The following diagnostic contrasts, including the initial-effect classification, are post hoc. They use the same prompts as the paper.

- At six GPT-2 cuts the late-only arm got 69/80 correct and the unrestricted arm got 20/80. All 49 discordant prompts favored the late arm. The paired accuracy difference was 61.25 percentage points [50.00, 72.50] from 20,000 resamples. At three cuts the interval touched zero. The interventions compare two selected policies, without isolating depth alone.
- Of the 37 first-round proposal gains above 0.015 logits, 23 cleared that threshold in the test set. Of these 23, 21 had a baseline effect below −0.015. Two began within ±0.015. Only L5.H2 went from that small interval to above +0.015. Its effect rose from 0.01352 to 0.11467 with gain 0.10115 [0.08003, 0.12434]. This is an exploratory example of a previously small effect.
- L10.H7 rose from −0.87744 to 0.23019 with gain 1.10763 [1.00455, 1.21264]. L11.H10 rose from −0.51031 to 0.09021 with gain 0.60053 [0.53783, 0.66785]. The latter's post-cut interval includes zero. The full roster includes negative results.
- At amplitudes 0.05, 0.10, 0.25, 0.50 and 1.00 the signed errors were 2.9913%, 6.0383%, 15.4422%, 31.5803% and 63.4603%. The unsigned pool errors ranged from 1.3357% to 19.8064%. Only the first two signed estimates got the absolute top three as a set.
- SmolLM2 agreement fell from 80 to 23 to 10 correct answers. L26.H0 alone accounted for 68.676% of the original mean contrast under replacement. L27.H7 had the largest gain among all eight remaining heads in its layer after the L27.H8 cut, from 0.22677 to 0.30577, gain 0.07900 [0.06275, 0.09437]. It was already active.
- Across layers 26, 27 and 11 the ratios of cross to within-group mean RMS effects were 1.90491, 0.24963 and 0.55920. The exact two-sided label tests gave 140/280, 1/280 and 11/280 respectively. Only layer 27 survives Holm adjustment at 5%, in the opposite direction to layer 26. At layer 26 the median ordering reverses the mean ordering. The magnitude-matched proposal pair lost its opposition on test. Group-first testing can miss cancellations.

The complete roster appears in `proposal_roster_v2_1.csv`. The local `response_audit.py` checks all nine reference records against v2.0 excluding profiles and timing, verifies the original Lean prefix, and produces the roster and `response_diagnostics.json`. These local diagnostics are separate from the anonymous supplement, which contains the underlying arrays.

## Formal and reproducibility checks

The 36 earlier theorems are an intact prefix. Lines 512, 521, 541 and 545 of `GlasswingCoreV21.lean` prove frame invariance, two-sided cancellation, quadratic scaling in cross-multiplied form and an explicit sign condition. No floating-point model property is inferred from these identities. The scalar guarantee is Theorem 5. Theorem 4 governs sequential admission. All 40 declarations print dependencies. Three need none. The rest use only standard kernel axioms.

The v2.0 arithmetic and control results reproduced. There were 320/320 pairwise decision agreements and 0/38,080 nonzero mixed responses on the decoupled grid controls. Actual task correctness is a separate measure. The five search costs remain 41, 804, 369, 315 and 166 cubes. Moment recovery on 100 additional instances went from all to none across a uniform bias of +0.49 to +0.51 ticks. The thresholded signed solver still recovered all 100 at +0.51. The priced null crossing rate was 0.035 across 10,000 schedules, with substantial loss of alternative power. The low precision and exact readout comparisons change different parts of the computation.

The live verifier recomputes the private input inventory. The extracted reviewer copy checks the anonymized commitment, the complete supplement manifest and the bundled evidence, then performs its own training and inference. The local PDF build uses cached fallbacks for unavailable fonts and line numbering. Fontconfig reported a missing default configuration. The document uses explicit font selections. The preserved TeX log and Poppler page checks are the evidence for the resulting layout.

## Scope of the conclusion

The work supports conditional search guarantees, a useful local measurement regime and two instances of label-perfect replacement. Remaining questions include identification of an internal algorithm, generalization across architectures and tasks, robustness of the fitted representation to optimization, and whether any candidate backup is causally necessary for recovery. The tests do not establish a universal group signature, an exact neural transplant, or a guaranteed submission outcome.

## Verification record

Both commands returned exit code 0. The live command used the independently launched final driver output in the local replay directory. The extracted run invoked its own driver from the supplied source. All 18 scientific records and the full trace agreed. Runtime and memory measurements are expected to differ. The driver took 845.89 seconds locally and 826.92 seconds in the extracted copy, exceeding the 6–8 minute target. The jobs overlapped on the same CPU. These timings are observations under contention. The respective peak individual process working sets were 1917.08 and 1922.86 MiB. They do not measure total concurrent memory.

The review ZIP has 57 entries. All 12,560 original file hashes agree. All 28 rendered pages were inspected. Each fresh build reproduced the reference page images. The document has 26 cited entries, 4 figures, 10 tables, 768 uses of 688 generated measurements and 16 checklist answers. There were zero flagged path or author leaks, metadata leaks, unused entries, unresolved references or citations, bad boxes, missing glyphs, unreferenced floats and numerical binding errors. The scanner covers known markers, local path patterns and PDF metadata. Anonymity beyond these checks still merits human review.

Local evidence is in `full_replay_evidence_v2_1.json`, `protected_inputs_v2_1.json` and `meta_v2_1.json`. The private inventories and response files are excluded from the review ZIP.
