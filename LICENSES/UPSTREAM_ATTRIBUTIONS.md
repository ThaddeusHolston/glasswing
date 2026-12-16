# Upstream Model, Codebase & Biological Database Attributions

This repository distributes **zero third-party model weights, checkpoints, or tokenizers**. All third-party checkpoints and databases referenced by our reproduction scripts remain governed by their upstream licenses:

| Asset | Paradigm | Upstream Source | License / Terms |
|---|---|---|---|
| **GPT-2 Small (`124M`)** | Paradigm 1 (Causal Transformer) | OpenAI (`openai-community/gpt2`) | MIT |
| **SmolLM2 (`135M`)** | Paradigm 1 (Causal GQA Transformer) | HuggingFaceTB (`HuggingFaceTB/SmolLM2-135M`) | Apache-2.0 |
| **Qwen2.5 (`7B` & `32B` Instruct)** | Paradigm 1 (Causal GQA Transformer) | Qwen Team (`Qwen/Qwen2.5-7B-Instruct`, `Qwen2.5-32B-Instruct`) | Apache-2.0 |
| **DeepSeek-R1-Distill-Qwen-32B** | Paradigm 1 (RL-Distilled Reasoning) | DeepSeek AI (`deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`) | MIT |
| **DeepSeek-V4.1-Flash-1214 (`763B` MoE)** | Paradigm 1 (Frontier Sparse MoE) | DeepSeek AI (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) | Upstream HF Model License |
| **ESM-2 (`650M` & `3B`)** | Paradigm 2 (Bidirectional Protein AI) | Meta FAIR (`facebook/esm2_t33_650M_UR50D`, `esm2_t36_3B_UR50D`) | MIT |
| **Boltz-2 (`v2.2.1`)** | Paradigm 2 (All-Atom 3D Co-Folding) | MIT Jameel Clinic / Recursion (`github.com/jwohlwend/boltz`) | MIT |
| **Falcon-Mamba (`7B` Instruct)** | Paradigm 3 (`0%`-Attention Pure SSM) | TII (`tiiuae/falcon-mamba-7b-instruct`) | TII Falcon-Mamba License 2.0 |
| **Granite-4.0-H-Micro (`3.2B` Hybrid)** | Paradigm 4 (`10%` Attn + `90%` Mamba-2) | IBM (`ibm-granite/granite-4.0-h-micro`) | Apache-2.0 |
| **Next-Concept Modeling (NCM)** | Paradigm 5 (Parallel Coarse-to-Fine) | Stanford HazyResearch / Together AI (`HazyResearch/ncm`, `arXiv:2610.14162`) | MIT |
| **AlphaFold Protein Structure DB** | Reference `AF-Q99959-F1` (`PKP2`) | DeepMind / EMBL-EBI (`alphafold.ebi.ac.uk`) | CC-BY-4.0 |
| **UniProtKB (`Q99959`)** | Human Cardiac `PKP2` Sequence & Domains | UniProt Consortium (`uniprot.org`) | CC-BY-4.0 |
| **NCBI ClinVar** | `35` Human Cardiac `PKP2` ARVC Variants | National Library of Medicine (`ncbi.nlm.nih.gov/clinvar`) | Public Domain / NCBI Terms |

Detailed timestamped access records from our experimental sessions are preserved in the `.txt` files alongside this document in `LICENSES/`.
