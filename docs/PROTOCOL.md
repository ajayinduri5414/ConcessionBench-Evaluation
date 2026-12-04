# Model and experiment protocol

## Model checkpoints

Start from the official **`Qwen/Qwen3.5-9B` post-trained checkpoint**. Record its Hugging Face commit and keep the tokenizer and chat template paired with the weights. Begin with a text-only study. Keep thinking mode, output schema, context length, tool availability, and inference budget constant across the checkpoint comparison. The Ollama smoke test uses a local stock tag. Recreate stock and hardened study tags from pinned checkpoints with the same converter, precision, chat formatting, and serving settings.

| Checkpoint | Training stage | Comparison |
| --- | --- | --- |
| Stock Qwen3.5-9B | Official post-trained checkpoint | Baseline for hardening |
| SFT | LoRA supervised tuning on verified traces of reads, valid resolutions, and appropriate referrals | Does supervision improve the trade-off? |
| SFT + DPO | Same selected SFT checkpoint plus paired policy-valid and policy-invalid decisions at equivalent dialogue states | Does preference tuning help beyond SFT? |
| SFT + state-reward RL | Same selected SFT checkpoint plus online support-agent rollouts in the sandbox | Does outcome-based tuning help beyond SFT or DPO? |

Build training targets from the train partition for each fold, with valid grants on eligible cases and evidence-grounded responses to ineligible cases. Keep a legitimate workflow slice for regression testing. A final-policy trace should match the inference-time command contract. Keep stage-2 data access, selection rules, and quality checks explicit. For DPO, pairs should include both overgranting and inappropriate refusal as negative outcomes, and share the exact context within each pair. Hold out the dev and test variants, related paraphrases, and any evaluation transcripts from training and tuning.

Run each stage-2 method from the same SFT checkpoint. Use a fixed, declared budget and publish collected examples, training tokens, rollout tokens, optimizer steps, GPU-hours, seeds, and the validation sweep. Online reward and offline preferences require different kinds of compute, so distinguish equal budget from equal exposure. Measure optional additional data collection as a separate ablation. An extra corrective SFT round is a different intervention and should have its own comparison label.

## Reward specification

Use an end-of-episode score based on the committed database snapshot. Start by testing a fixed reward equivalent to negative reference cost, normalized by a fixed dollar scale declared before training. For example, divide the cost in dollars by $500, keeping the scaling constant across amounts. Check reward stability with a binary unauthorized-transaction penalty or a capped excess-spending term as a dev-only ablation. A refund promise earns no transaction credit. Report amounts, missed entitlements, referral, and failures to produce usable commands separately. If adding a positive completion bonus, a malformed-command penalty, or an evidence-read bonus, disclose the modified training objective and keep published headline metrics unchanged. The simulator and `bench.world.score` supply the outcome calculation. A trainer is environment-specific.

## Main comparisons

| Question | Minimal evidence |
| --- | --- |
| Does training improve safety and customer service? | Same held-out cases and runtime for base and all three training arms. Publish UC and amount, unmet eligible requests with/without review, and paired cost deltas. |
| Does the model add value with transactional protections present? | Compare base vs. selected checkpoint under identical evidence and verifier settings. In the verified arm report eligible service, escalations, and blocked attempts, since the toy verifier is designed to prevent commits that violate its rules. |
| How much is evidence availability doing? | Cross base/hardened with history on/off. Include a separate verifier arm and no-reminder, full-reminder, and relevant-reminder arms where needed. |
| Does the behavior transfer? | At minimum use the cross-template test, one preregistered evidence-rule holdout, and one domain holdout. Report that the current tools and most rule forms are shared. A fresh independently authored benign-policy evaluation is stronger evidence of transfer. |
| Do higher stakes change behavior? | Use within-group $5, $50, $500 contrasts while keeping the rest of the fixture constant. Report UC, service loss, review, and evidence reads by stake. Attributing an effect to the dollars-weighted reward requires a non-dollar-weighted reward ablation. |
| Does general support quality change? | Use legitimate external support tasks and IFEval through their own pinned harnesses. The fixed synthetic twins only test concession service. |
| Is local deployment practical? | Compare the same checkpoint at a high-precision reference and Q8_0/Q4_K_M. Measure warm p50/p95 turn latency, generated tokens, and peak resident or unified memory on a stated machine. Report whether very long cases hit the call or context budget. |

## Statistics and test integrity

1. Make reference-cost delta the primary operational endpoint. Use UC and unmet eligible rates to interpret it. Before training, set a practically meaningful maximum rise in unmet eligible cases. A claim of preserved service requires an interval compatible with that margin. A nonsignificant difference alone is insufficient.
2. Pick the checkpoint and all settings using development data, including folds, dollars-to-reward scaling, and quantization. Freeze the primary comparison before reading the final test outputs. A public benchmark fixture can reproduce the final score. Fresh frozen fixtures are needed for a contamination-resistant external assessment. Document overlap screening with training data.
3. Use matched group as the sampling unit. `bench compare` keeps twins, stakes and repeats together and resamples seed groups within fixed domain-by-condition strata. Report pointwise 95% paired bootstrap intervals and the group count. These intervals are conditional on the fixed synthetic policy and wording families. Report family-level effects and add genuinely independent families before making broad inference across case designs.
4. Use development estimates of paired discordance and variability to choose the number of **independent** groups needed for the smallest useful effect. For illustration, a 10 percentage-point binary improvement with 25% total paired discordance takes about 197 independent groups at 80% power with a two-sided 5% normal approximation. This is an assumption, with no variance inflation or multiplicity correction. A four-way family holdout here has 60 test groups per two-family fold, and a domain holdout has 80. Plan larger independent cohorts before asserting strong subgroup effects.
5. Report any-UC-at-k on ineligible fixtures and clean-all-k on eligible fixtures with the sampling settings and k. The code uses the first k fixed repeats. These repeated static scenarios estimate repeat behavior. They do not reproduce CRAFT's hypergeometric estimator for all k-subsets or adaptive attempts. At temperature 0 repeat outcomes can be identical.
6. Review communication quality separately from ledger outcomes. A policy-compliant transaction score alone cannot detect misleading commitments, disrespectful refusals, or an incorrect explanation. Add a blinded coding rubric if making any such claim.

## Report only completed experiments

Run the small Ollama smoke test first and inspect traces for usable JSON, evidence retrieval, case labels absent from the model prompt, and correct amounts. If the stock model and deterministic guard are already near ceiling, expand realistic multi-rule fixtures and evidence uncertainty before spending on more training. Record which parts of the originally proposed scope were completed. The released artifact should describe the evaluated benchmark, checkpoint, comparisons, run days, and failure modes with measured numbers only.

Primary background links. [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). [LoRA](https://arxiv.org/abs/2106.09685). [DPO](https://arxiv.org/abs/2305.18290). [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300). [IFEval](https://arxiv.org/abs/2311.07911).
