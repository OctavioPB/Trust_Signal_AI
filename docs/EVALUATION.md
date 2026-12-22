# Detection evaluation

> Technical reference for [TrustSignal AI](../README.md).

## Detection Evaluation

`evals/` holds a labelled evaluation set and a CI gate, so every accuracy claim is measured and every change to a signal, weight or the answer bank is checked for regressions. The **Detection evaluation gate** CI job fails if AUROC or TPR at 1% FPR drops, or any human group's flag rate rises, against [evals/baseline.json](../evals/baseline.json).

**The set (650 texts).** Third-party text is downloaded at build time from pinned commits and verified by SHA-256, never committed.

| Group | Label | n | Source |
|---|---|---|---|
| `web_qa` | human | 150 | [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) `open_qa` human answers (CC-BY-SA-4.0) |
| `chatgpt_qa` | AI | 150 | HC3 ChatGPT answers to the same questions |
| `native_essay` | human | 88 | Hewlett 8th-grade essays ([Liang et al. 2023](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias)) |
| `non_native_essay` | human | 91 | TOEFL essays (Liang et al.) |
| `gpt4_polished` | AI-assisted | 91 | the same TOEFL essays polished by GPT-4 |
| `local_llm` | AI | 40 | interview answers from local Gemma and Qwen ([evals/data/local_llm.jsonl](../evals/data/local_llm.jsonl)) |
| `paraphrased` | AI | 40 | those answers rewritten by Qwen to sound spoken |

Q&A pairs need at least 40 words on both sides, so answer length alone can't separate the classes.

**Baseline (2026-11-26).** Group flag rates use the threshold that gives 5% false positives overall.

| Scorer | AUROC | TPR @ 1% FPR | Non-native flag rate | Native flag rate |
|---|---|---|---|---|
| Fused, as the API runs it | 0.856 | 0.196 | 16.5% | 1.1% |
| Calibrated fusion, perplexity (`ml/fusion.py`, cross-fitted) | 0.864 | 0.193 | 16.5% | 1.1% |
| **Calibrated fusion, Binoculars** (cross-fitted) | **0.950** | **0.548** | 17.6% | 0.0% |
| Burstiness | 0.851 | 0.237 | 15.4% | 2.3% |
| Perplexity (`distilgpt2`) | 0.726 | 0.000 | 0.0% | 0.0% |
| **Binoculars** (SmolLM2-135M pair) | **0.912** | **0.495** | 8.8% | 0.0% |
| Semantic similarity | 0.570 | 0.134 | 14.3% | 3.4% |
| Vocabulary richness | 0.431 | 0.000 | 0.0% | 18.2% |

What the baseline shows:
- **Text-only sessions are never flagged.** Without audio the two audio signals count as 0, so the suspicion index tops out at 0.55, below the 0.65 threshold. Renormalised over the text signals, 0.65 flags 68% of AI texts but also 18.5% of human texts, against a 2% target.
- **Non-native writers are flagged 15× more often than native writers** at the same threshold, reproducing [Liang et al.](https://arxiv.org/abs/2304.02819) in this system.
- **Perplexity saturates.** Its score caps at 1.0 for perplexity ≤ 30, and 27% of human texts hit the cap, so no threshold reaches 1% FPR.
- **Vocabulary richness is worse than chance** (AUROC 0.43) on this data. Burstiness abstains on 149 texts with fewer than 3 sentences.
- **Paraphrasing works as an evasion:** 90% of local LLM answers are flagged, but only 37.5% after a casual rewrite.

### Calibrated scoring (opt-in)

[ml/fusion.py](../ml/fusion.py) replaces the hand-set weighted sum with:
- **Missing signals modelled, not zeroed.** Each signal enters as its score plus a "not available" indicator.
- **Fusion in log-odds space.** A logistic model with non-negative signal weights gives a calibrated probability. Each signal's contribution is additive, and raising a signal can never lower suspicion (property-tested with Hypothesis).
- **A conformal threshold.** The flag threshold is set on held-out human texts so that, for human sessions like them, P(flagged) ≤ α = 2%.

Held-out results at the conformal threshold (5-fold cross-fitting; no text is scored by a model that saw it):

| | Legacy, as the API runs it | Calibrated, perplexity | Calibrated, Binoculars |
|---|---|---|---|
| False-positive rate | 0% (flags nothing) | 1.8% | **1.5%** (target ≤ 2%) |
| AI texts caught | 0% | 22.1% | **59.2%** |
| ChatGPT answers caught | 0% | 29.3% | **82.0%** |
| Paraphrased answers caught | 0% | 5.0% | **42.5%** |
| Calibration error (ECE) | 0.230 | 0.061 | **0.053** |
| Flag rate, non-native vs native essays | n/a | 6.6% vs 0% | 5.5% vs 0% |

The guarantee covers human sessions overall, not each group: non-native writers are still flagged more often. The model learns weight 0 for latency and background audio because the set has no audio, so it stays **opt-in**. Train it with `python -m ml.train_fusion` and serve it with `FUSION_MODEL_PATH=ml/artifacts/<date>_fusion.json`. The default stays the legacy engine until reviewed sessions with audio (`POST /session/{id}/review`) can train the audio weights.

### Binoculars text detector

[ml/features/binoculars.py](../ml/features/binoculars.py) implements [Binoculars](https://arxiv.org/abs/2401.12070): the ratio of a model's perplexity on the text to how surprising one model finds another model's predictions for it. That normalisation is why it holds up where raw perplexity saturates. `TEXT_DETECTOR=binoculars` (the default) selects it through [ml/features/text_detector.py](../ml/features/text_detector.py) for the API's `perplexity` slot. The paper used Falcon-7B. Pairs that run on CPU, compared with `python -m evals.compare_binoculars`:

| Observer / performer | AUROC | TPR @ 1% FPR | CPU s / text |
|---|---|---|---|
| **SmolLM2-135M / -Instruct** (default) | **0.912** | 0.495 | **0.40** |
| SmolLM2-360M / -Instruct | 0.904 | **0.545** | 0.95 |
| Qwen2.5-0.5B / -Instruct | 0.803 | 0.265 | 1.47 |

The 360M pair's lead at 1% FPR is about 17 texts, within noise at this sample size, at 2.4× the CPU cost. Set `BINOCULARS_OBSERVER` / `BINOCULARS_PERFORMER` to switch, and re-derive `BINOCULARS_MIDPOINT` from the class medians the comparison prints. The set is written text, not speech transcripts; spoken-interview data is the next gap to close.

### Early detection that survives repeated checks

A live dashboard re-checks the score after every turn, and each look is another chance to flag an honest candidate by luck. [ml/sequential.py](../ml/sequential.py) adds evidence turn by turn, as in Wald's sequential test. Each candidate turn's Binoculars score becomes a clipped log-likelihood ratio, and the running sum is flagged the first time it crosses a threshold. The threshold is set conformally on the **maximum** the running evidence reaches in held-out human sessions. A human session is ever flagged only if its peak crosses it, so P(ever flagged) ≤ α however often the score is polled. This doesn't assume turns are independent, which one person's turns aren't.

`python -m evals.sequential` splits each evaluation text into 2-sentence turns (650 sessions, median 3 turns) and cross-fits by session:

| Rule, checked after every turn | False-positive rate | AI sessions caught |
|---|---|---|
| Running average vs a threshold set for one final look (typical dashboard) | **9.7%** (1.8% if checked only once) | 62.3% |
| Summed evidence vs a one-look threshold | 2.7% (2.4% if checked only once) | 43.9% |
| **Sequential rule** (`ml/sequential.py`) | **1.8%** (target ≤ 2%) | **40.2%** |

Detection with the sequential rule: 27.7% of AI sessions by turn 2, 37.4% by turn 3, median 2 turns. The naive running average catches more only because it flags 5× more honest candidates. Turn-level detection is weaker than whole-answer detection (59% at 1.5% FPR): a 2-sentence turn gives Binoculars much less text. Serve it with `SEQUENTIAL_MODEL_PATH=ml/artifacts/<date>_sequential.json` and post each turn to `POST /session/{id}/turn`. An early flag carries its own reason, appears in `/score`, and is kept when the session ends.

```bash
python -m evals.build_dataset        # download pinned sources → evals/data/eval_set.jsonl
python -m evals.run --check          # score, print, gate against the baseline
python -m evals.run --update-baseline   # accept new numbers (commit evals/baseline.json)
python -m evals.sequential --check   # sequential early-detection gate (evals/baseline_sequential.json)
python -m ml.train_fusion            # → ml/artifacts/<date>_fusion.json
python -m ml.train_sequential        # → ml/artifacts/<date>_sequential.json
python -m evals.generate_local       # regenerate the local slice (needs Ollama)
```
