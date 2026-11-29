# Thesis references — evaluated and extended (Harvard, Cite Them Right)

> **Doc status:** current — thesis reference list

Status as of 3 Oct 2026. The proposal had **23 references** (10 of them in the Table 1
"core papers"). This list keeps all 23, flags what to check, and adds **10 new references** that
the implementation now depends on and that an examiner would expect to see cited. Each new
entry was checked against its official proceedings or journal page on 3 Oct 2026.

## A. Evaluation of the existing 23

| Check | Finding | Action |
|---|---|---|
| Coverage of methods actually used | **Gaps:** the LightGBM reference model, PyTorch Geometric, PR-AUC under imbalance, bootstrap CIs, Cohen's kappa, McNemar, the cost-sensitive decision criterion, tabular-to-text serialisation, the "agents as graphs" framing, and a multi-agent survey had no citation | Add B1–B10 |
| Preprints that may now be published | AutoGen (Wu et al.), FinCon (Yu et al.), MAST (Cemri et al.), G-Safeguard has an ACL version (already cited correctly) | Before submission, check each arXiv item for a peer-reviewed version and cite that venue if one exists |
| Implementation vs proposal | The proposal cites AWQ (Lin, J. et al., 2024) as the quantisation; the runs use 4-bit **GGUF Q4_K_M** via Ollama | Keep AWQ for the "4-bit weight quantisation" background, and state the GGUF deviation in Methodology (decision log) |
| Gemma 3 report | Listed as "Kamath, A. et al."; the report is authored by the "Gemma Team" | Cite as `Gemma Team (Kamath, A. et al.) (2025)` or follow your library's record |
| Adversarial-only refs | Lee & Tiwari (2024) is about prompt injection, which is out of scope | Keep it, but use it only to justify the scope delimitation |
| Format | Consistent Harvard with "Available at … (Accessed: …)" | Update the accessed dates to your final check date |

## B. Ten new references (all verified)

| # | Reference (Harvard) | Where it is used in the thesis |
|---|---|---|
| B1 | Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017) 'LightGBM: a highly efficient gradient boosting decision tree', *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, pp. 3146–3154. | Non-LLM reference model on full IEEE-CIS; feature ranking for serialisation |
| B2 | Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', *Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track*. Available at: https://arxiv.org/abs/2207.08815 | Why a gradient-boosted tree is the right operational anchor |
| B3 | Hegselmann, S., Buendia, A., Lang, H., Agrawal, M., Jiang, X. and Sontag, D. (2023) 'TabLLM: few-shot classification of tabular data with large language models', *Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS 2023)*, PMLR 206, pp. 5549–5581. | Serialising tabular rows into natural-language prompts (alongside Tan, Ma and Zhang, 2025) |
| B4 | Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S. and Bontempi, G. (2014) 'Learned lessons in credit card fraud detection from a practitioner perspective', *Expert Systems with Applications*, 41(10), pp. 4915–4928. | Fraud-domain constraints: imbalance, non-stationarity, cost asymmetry |
| B5 | Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLOS ONE*, 10(3), e0118432. | Choice of PR-AUC as headline metric |
| B6 | Elkan, C. (2001) 'The foundations of cost-sensitive learning', *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI 2001)*, pp. 973–978. | Expected-error-cost decision criterion (ρ = cost ratio) and prevalence re-weighting |
| B7 | Efron, B. and Tibshirani, R.J. (1993) *An Introduction to the Bootstrap*. New York: Chapman & Hall. | Paired (cluster) bootstrap confidence intervals |
| B8 | Cohen, J. (1960) 'A coefficient of agreement for nominal scales', *Educational and Psychological Measurement*, 20(1), pp. 37–46. | Judge-vs-human agreement (kappa) for faithfulness |
| B9 | Guo, T., Chen, X., Wang, Y., Chang, R., Pei, S., Chawla, N.V., Wiest, O. and Zhang, X. (2024) 'Large language model based multi-agents: a survey of progress and challenges', *Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI 2024)*, pp. 8048–8057. doi:10.24963/ijcai.2024/890. | Related work: LLM multi-agent systems landscape |
| B10 | Zhuge, M., Wang, W., Kirsch, L., Faccio, F., Khizbullin, D. and Schmidhuber, J. (2024) 'GPTSwarm: language agents as optimizable graphs', *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235. | Treating a multi-agent pipeline as a graph (nodes = agent operations, edges = message flow): motivates the utterance graph |

**Optional extras**, if your supervisor wants more statistical or tooling citations:
- McNemar, Q. (1947) 'Note on the sampling error of the difference between correlated proportions or percentages', *Psychometrika*, 12(2), pp. 153–157. (Paired significance test in `bootstrap.py`.)
- Fey, M. and Lenssen, J.E. (2019) 'Fast graph representation learning with PyTorch Geometric', *ICLR Workshop on Representation Learning on Graphs and Manifolds*. Available at: https://arxiv.org/abs/1903.02428 (GNN implementation library.)

## C. Full revised list (33 entries, alphabetical)

Abdin, M., Aneja, J., Awadalla, H. et al. (2024) 'Phi-3 technical report: a highly capable language model locally on your phone', arXiv preprint arXiv:2404.14219.
Belcak, P., Heinrich, G., Diao, S., Fu, Y., Dong, X., Muralidharan, S., Lin, Y.C. and Molchanov, P. (2025) 'Small language models are the future of agentic AI', arXiv preprint arXiv:2506.02153.
Cemri, M., Pan, M.Z., Yang, S. et al. (2025) 'Why do multi-agent LLM systems fail?', arXiv preprint arXiv:2503.13657.
Cohen, J. (1960) 'A coefficient of agreement for nominal scales', *Educational and Psychological Measurement*, 20(1), pp. 37–46. **[new]**
Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S. and Bontempi, G. (2014) 'Learned lessons in credit card fraud detection from a practitioner perspective', *Expert Systems with Applications*, 41(10), pp. 4915–4928. **[new]**
Efron, B. and Tibshirani, R.J. (1993) *An Introduction to the Bootstrap*. New York: Chapman & Hall. **[new]**
Elkan, C. (2001) 'The foundations of cost-sensitive learning', *Proceedings of IJCAI 2001*, pp. 973–978. **[new]**
Es, S., James, J., Espinosa-Anke, L. and Schockaert, S. (2023) 'RAGAS: automated evaluation of retrieval augmented generation', arXiv preprint arXiv:2309.15217.
Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', *NeurIPS 2022 Datasets and Benchmarks Track*. **[new]**
Guo, T., Chen, X., Wang, Y. et al. (2024) 'Large language model based multi-agents: a survey of progress and challenges', *Proceedings of IJCAI 2024*, pp. 8048–8057. **[new]**
Hamilton, W.L., Ying, R. and Leskovec, J. (2017) 'Inductive representation learning on large graphs', *NeurIPS 2017*.
Hammond, L., Chan, A., Clifton, J. et al. (2025) 'Multi-agent risks from advanced AI', arXiv preprint arXiv:2502.14143.
Hegselmann, S., Buendia, A., Lang, H., Agrawal, M., Jiang, X. and Sontag, D. (2023) 'TabLLM: few-shot classification of tabular data with large language models', *AISTATS 2023*, PMLR 206, pp. 5549–5581. **[new]**
Hong, S., Zhuge, M., Chen, J. et al. (2024) 'MetaGPT: meta programming for a multi-agent collaborative framework', *ICLR 2024*.
Kamath, A., Ferret, J., Pathak, S. et al. [Gemma Team] (2025) 'Gemma 3 technical report', arXiv preprint arXiv:2503.19786.
Ke, G., Meng, Q., Finley, T. et al. (2017) 'LightGBM: a highly efficient gradient boosting decision tree', *NeurIPS 2017*, pp. 3146–3154. **[new]**
Kipf, T.N. and Welling, M. (2017) 'Semi-supervised classification with graph convolutional networks', *ICLR 2017*.
Lee, D. and Tiwari, M. (2024) 'Prompt infection: LLM-to-LLM prompt injection within multi-agent systems', arXiv preprint arXiv:2410.07283.
Lin, C., Zhang, Y., Ran, M. et al. (2026) 'Reinforcement learning of large language models for interpretable credit card fraud detection', arXiv preprint arXiv:2601.05578.
Lin, J., Tang, J., Tang, H. et al. (2024) 'AWQ: activation-aware weight quantization for LLM compression and acceleration', *MLSys 2024*.
Pan, J., Liu, Y., Miao, R. et al. (2025) 'Explainable and fine-grained safeguarding of LLM multi-agent systems via bi-level graph anomaly detection', arXiv preprint arXiv:2512.18733.
Pirmorad, E. (2025) 'Exploring the in-context learning capabilities of LLMs for money laundering detection in financial graphs', arXiv preprint arXiv:2507.14785.
Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: sentence embeddings using Siamese BERT-networks', *EMNLP-IJCNLP 2019*.
Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLOS ONE*, 10(3), e0118432. **[new]**
Tan, X., Ma, Y. and Zhang, X. (2025) 'Understanding structured financial data with LLMs: a case study on fraud detection', arXiv preprint arXiv:2512.13040.
Wang, S., Zhang, G., Yu, M. et al. (2025) 'G-Safeguard: a topology-guided security lens and treatment on LLM-based multi-agent systems', *Proceedings of ACL 2025 (Volume 1: Long Papers)*, pp. 7261–7276.
Weber, M., Domeniconi, G., Chen, J. et al. (2019) 'Anti-money laundering in bitcoin: experimenting with graph convolutional networks for financial forensics', *KDD Workshop on Anomaly Detection in Finance*.
Wu, Q., Bansal, G., Zhang, J. et al. (2023) 'AutoGen: enabling next-gen LLM applications via multi-agent conversation', arXiv preprint arXiv:2308.08155.
Yang, A., Li, A., Yang, B. et al. (2025) 'Qwen3 technical report', arXiv preprint arXiv:2505.09388.
Yao, S., Zhao, J., Yu, D. et al. (2023) 'ReAct: synergizing reasoning and acting in language models', *ICLR 2023*.
Yu, Y., Yao, Z., Li, H. et al. (2024) 'FinCon: a synthesized LLM multi-agent system with conceptual verbal reinforcement for enhanced financial decision making', arXiv preprint arXiv:2407.06567.
Zheng, L., Chiang, W.-L., Sheng, Y. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *NeurIPS 2023 Datasets and Benchmarks Track*.
Zhuge, M., Wang, W., Kirsch, L., Faccio, F., Khizbullin, D. and Schmidhuber, J. (2024) 'GPTSwarm: language agents as optimizable graphs', *ICML 2024*, PMLR 235. **[new]**

(Add the "Available at: … (Accessed: …)" line to each entry in the final thesis, as in the proposal.)

## D. Recommended final set: 25 references

Keep these 25. The selection rule: every entry is either one of the 10 core papers in the
proposal's Table 1, or something the thesis actually uses (a model, dataset, method, metric or
statistic). Nothing is cited for decoration.

| Group | References |
|---|---|
| **Core papers from the proposal (10)** | Lin, C. et al. (2026); Tan, Ma and Zhang (2025); Pirmorad (2025); Cemri et al. (2025); Wang et al. (2025) G-Safeguard; Pan et al. (2025) XG-Guard; Belcak et al. (2025); Es et al. (2023) RAGAS; Yu et al. (2024) FinCon; Hammond et al. (2025) |
| **Models, data, architectures (8)** | Yang et al. (2025) Qwen3; Weber et al. (2019) Elliptic; Hamilton, Ying and Leskovec (2017) GraphSAGE; Kipf and Welling (2017) GCN; Reimers and Gurevych (2019) Sentence-BERT; Zheng et al. (2023) LLM-as-judge; Lin, J. et al. (2024) AWQ (4-bit quantisation background); Wu et al. (2023) AutoGen (role decomposition) |
| **New, methods and evaluation (7)** | Ke et al. (2017) LightGBM; Hegselmann et al. (2023) TabLLM; Dal Pozzolo et al. (2014); Saito and Rehmsmeier (2015); Efron and Tibshirani (1993); Cohen (1960); Zhuge et al. (2024) GPTSwarm |

**Dropped (8), with reasons:**
- Abdin et al. (2024), Phi-3: the "SLMs run on-device" point is covered by Belcak et al.
- Hong et al. (2024), MetaGPT: role decomposition is covered by Wu et al.
- Lee and Tiwari (2024): adversarial, which is out of scope.
- Yao et al. (2023), ReAct: the agents use a reasoning field before the answer but **no tools or actions**, so "ReAct-style" overstates it. Drop the citation and describe the prompt honestly as "reasoning-then-answer JSON contract".
- Elkan (2001): the cost-sensitive decision criterion only appears in the optional Plan B analysis. **Re-add it if Plan B runs.**
- Kamath et al. (2025), Gemma 3: **re-add it if the Gemma robustness run is done**, which makes 26.
- Grinsztajn et al. (2022): nice-to-have. LightGBM's role is justified by the proposal itself.
- Guo et al. (2024): a survey; GPTSwarm is the more specific citation for the graph view.
