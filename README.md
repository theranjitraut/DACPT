# Domain Adaptation of Small Language Models for Nepali Legal Text

**Continual Pre-Training (CPT) and Supervised Fine-Tuning (SFT) on a Nepali Legal Corpus**
A comparative study of five open-weight multilingual LLMs (3B–6B parameters), adapted to Nepali legal text with 4-bit QLoRA on a single 12 GB GPU.

## Table of Contents
- [Overview](#overview)
- [Pipeline](#pipeline)
- [Models](#models)
- [Datasets](#datasets)
- [Training Configuration](#training-configuration)
- [Evaluation](#evaluation)
- [Results](#results)
- [Tokenizer Efficiency](#tokenizer-efficiency)
- [Environment](#environment)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Ethical Considerations](#ethical-considerations)
- [Data and Code Availability](#data-and-code-availability)
- [References](#references)

## Overview

Nepali legal language is severely underrepresented in the pre-training data of current LLMs. It is also a demanding test of low-resource adaptation:

- Legal texts are highly structured and terminologically dense.
- Legal question answering and retrieval can improve access to justice.
- Devanagari script and subject-object-verb word order stress tokenizer efficiency and cross-lingual transfer.

### Contributions

1. A Nepali legal text corpus (about 6.1M words) and a curated question-answering (QA) dataset of 23,574 pairs.
2. A CPT and SFT pipeline with QLoRA, applied to five open-weight models.
3. Measured results under matched QLoRA settings (with one documented exception for Gemma), with an analysis of trainable capacity and tokenizer efficiency.

## Pipeline
![Two-stage training pipeline: continual pre-training followed by supervised fine-tuning](assets/pipeline.png)

| Stage | Input | Output | Evaluation |
|---|---|---|---|
| 1. Continual pre-training | 5 base models and the unlabeled legal corpus | 5 CPT checkpoints | Loss, perplexity, BPC, token fertility, next-token accuracy |
| 2. Supervised fine-tuning | Merged CPT checkpoints and the legal QA set | 5 fine-tuned models | ROUGE, BLEU, METEOR, EM, F1, perplexity, self-consistency |

## Models

| Model | Family | Parameters | Trainable parameters (QLoRA) | Trainable share |
|---|---|---:|---:|---:|
| [Tiny-Aya-Base](https://huggingface.co/CohereLabs/tiny-aya-base) | Aya | 3.38B | 30,228,480 | 0.8945% |
| [Gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B) | Gemma | 5.11B | 2,678,784 | 0.0525% |
| [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) | Llama | 3.24B | 24,313,856 | 0.7511% |
| [Ministral-3-3B-Base-2512](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) | Ministral | 3.88B | 33,751,040 | 0.8692% |
| [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | Qwen | 4.23B | 21,233,664 | 0.5023% |

Parameter counts are those reported by PEFT when the adapter is attached. Each base model is subject to its own license and access terms.

## Datasets

### CPT corpus

The corpus comprises constitutional text, criminal and civil procedure codes, and judicial rulings.

**Preprocessing**

1. Extract text from PDFs with Mistral OCR.
2. Apply Unicode NFC normalization to compose Devanagari conjuncts correctly.
3. Strip control characters and bare page-number artifacts.
4. Normalize whitespace.
5. Segment documents on blank-line boundaries.
6. Join segments with each tokenizer's end-of-sequence marker, then tokenize.

**Statistics**

| Statistic | Count |
|---|---:|
| Documents | 718 |
| Total lines | 557,106 |
| Non-empty lines | 366,921 |
| Empty lines | 190,185 |
| Total characters | 39,011,814 |
| Characters excluding spaces and newlines | 32,727,055 |
| Devanagari characters | 30,106,166 (77.2%) |
| Latin characters | 722,988 |
| Approximate akshara count | 19,315,082 |
| Words (whitespace-delimited) | 6,094,575 |
| Unique words | 371,688 |
| Type-token ratio | 0.0610 |
| Approximate sentences | 593,572 |
| Average words per sentence | 10.3 |
| Devanagari numerals | 646,963 |
| Latin/Arabic numerals | 32,091 |
| Punctuation marks | 1,710,537 |

Depending on the tokenizer, the corpus yields 13.25M to 29.23M tokens.

### Legal QA dataset (SFT)

| Property | Value |
|---|---|
| Total QA pairs | 23,574 |
| Training / validation | 21,217 / 2,357 (90% / 10%) |
| Format | Alpaca |
| Source | A held-out portion of the CPT corpus |
| Generation | Gemini and Mistral Large, conditioned on legal documents |
| Review | Manual curation by the research team |

The same split is used for all five models. Curation removed hallucinated answers, factually incorrect statements, and questions that were out of context or poorly grounded in the source text. The reviewers have working knowledge of Nepali legal texts but are **not licensed legal practitioners**.

## Training Configuration

Both stages load the base model in **4-bit NF4** with double quantization and `bfloat16` compute dtype.

| Hyperparameter | CPT | SFT |
|---|---:|---:|
| Learning rate | 1e-4 | 2e-4 |
| Epochs | 3 | 2 |
| Per-device batch size | 2 | 2 |
| Gradient accumulation | 16 | 8 |
| Effective batch size | 32 | 16 |
| LoRA rank / alpha | 16 / 32 | 16 / 32 |
| Max sequence length | 512 | 512 |

Shared settings:

- LoRA dropout: 0.05
- Optimizer: `paged_adamw_8bit`
- Scheduler: cosine (CPT uses 3% warmup)
- Gradient checkpointing and `bfloat16` mixed precision
- No per-model hyperparameter search

**Target modules** (Qwen3.5, Ministral-3, Llama-3.2, Tiny-Aya):

```python
target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
```

> [!IMPORTANT]
> **Gemma-4-E2B uses a different configuration.** It is multimodal, so PEFT's default Gemma 4 target modules are used. These restrict LoRA to the language-model layers and leave the vision and audio towers untouched. It also uses a per-device batch size of 1 with gradient accumulation of 32 in both stages (effective batch size 32). Its adapter is much smaller than the others, so its results are **not a clean comparison of model families**.

SFT starts from each model's merged CPT checkpoint (`outputs/<model>/merged`).

## Evaluation

| Stage | Category | Metrics |
|---|---|---|
| CPT | Intrinsic language modeling | Validation cross-entropy loss, perplexity (`exp(loss)`), bits-per-character (BPC), token fertility |
| CPT | Next-token prediction | Top-1 and top-5 accuracy over 300 randomly sampled 512-token validation windows |
| CPT | Zero-shot generation | BLEU, METEOR, keyword hit, F1 |
| SFT | Overlap and correctness | ROUGE-1/2/L, BLEU, METEOR, Exact Match (EM), F1 |
| SFT | Semantic similarity | BERTScore |
| SFT | Diversity and complexity | Perplexity, length distribution, self-consistency |

> [!NOTE]
> Perplexity and top-k accuracy are **not comparable across tokenizers**. For cross-model comparison use BPC and text-level metrics.

## Results

Arrows show the better direction. Bold marks the best value in a column.

### Continual pre-training

| Model | Val loss ↓ | PPL ↓ | Top-1 % ↑ | Top-5 % ↑ | BPC ↓ | BLEU ↑ | METEOR ↑ | Keyword hit ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny-Aya-Base | **0.8204** | **2.27** | **78.15** | **92.35** | 0.8309 | 2.31 | 0.2579 | **100.0%** | **12.72** |
| Gemma-4-E2B | 1.9282 | 6.88 | 59.94 | 78.91 | 0.9240 | 0.63 | 0.0851 | 66.7% | 4.39 |
| Llama-3.2-3B | 1.1064 | 3.02 | 71.10 | 89.12 | 0.8286 | **3.50** | 0.1485 | 66.7% | 8.92 |
| Ministral-3-3B-Base | 1.2166 | 3.38 | 70.77 | 87.54 | **0.7489** | 2.03 | **0.2805** | 33.3% | 8.78 |
| Qwen3.5-4B-Base | 0.8696 | 2.39 | 76.72 | 91.90 | 0.7719 | 1.79 | 0.1651 | 33.3% | 12.13 |

The keyword probe contains only 3 items.

**CPT training time**

| Model | Hours |
|---|---:|
| Qwen3.5-4B-Base | 13.21 |
| Ministral-3-3B-Base | 14.48 |
| Llama-3.2-3B | 15.97 |
| Tiny-Aya-Base | 19.72 |
| Gemma-4-E2B | 23.47 |

### Supervised fine-tuning

Measured on the QA validation split.

| Model | Val loss ↓ | PPL ↓ | ROUGE-1 ↑ | ROUGE-2 ↑ | ROUGE-L ↑ | BLEU ↑ | METEOR ↑ | EM ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny-Aya-Base | **0.3878** | **1.47** | 0.0209 | 0.0034 | 0.0209 | 10.13 | 0.2476 | 0.38% | 27.44% |
| Gemma-4-E2B | 1.1688 | 3.22 | 0.0122 | 0.0027 | 0.0120 | 4.56 | 0.1642 | 0.04% | 21.41% |
| Llama-3.2-3B | 0.5716 | 1.77 | 0.0220 | 0.0035 | 0.0217 | 10.80 | 0.2506 | 0.08% | 28.71% |
| Ministral-3-3B-Base | 0.5889 | 1.80 | **0.0226** | **0.0052** | **0.0225** | **13.03** | **0.2862** | **0.76%** | **32.48%** |
| Qwen3.5-4B-Base | 0.4167 | 1.52 | 0.0174 | 0.0033 | 0.0173 | 12.46 | 0.2750 | 0.34% | 30.09% |

### Key findings

- **Ministral-3-3B** has the best BPC after CPT (0.7489) and leads every overlap metric after SFT.
- **Tiny-Aya-Base** has the lowest within-tokenizer perplexity after both CPT (2.27) and SFT (1.47).
- **Qwen3.5-4B** comes close to Tiny-Aya on perplexity (2.39) and top-1 accuracy (76.72%) in the shortest CPT time (13.21 h).
- **Gemma-4-E2B** has the weakest BPC, BLEU, METEOR and F1 after CPT, and the weakest results after SFT. This coincides with its far smaller trainable share (0.0525% against 0.50%–0.89%). No higher-rank run was performed to confirm the cause.
- **Self-consistency is low.** Self-agreement F1 across repeated sampling is 0.2221–0.2328 for four models and 0.4022 for Tiny-Aya-Base. The same question often receives substantially different answers.

Values after CPT and after SFT come from different validation sets (and, for BLEU, sets of different sizes). The change between stages is therefore not a controlled measure of SFT's effect.

## Tokenizer Efficiency

| Tokenizer | Vocab size | Corpus tokens | Chars/token ↑ | Fertility (tokens/char) ↓ | Unique IDs used | Vocab coverage | Chars per 512-token window |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-E2B | 262,144 | 13,254,389 | **2.94** | **0.3121** | 30,090 | 11.48% | ~1,505 |
| Ministral-3-3B | 131,072 | 18,477,707 | 2.11 | 0.4417 | 19,013 | 14.51% | ~1,080 |
| Llama-3.2-3B | 128,000 | 21,415,975 | 1.82 | 0.5361 | 19,721 | 15.41% | ~932 |
| Qwen3.5-4B | 248,044 | 26,955,446 | 1.45 | 0.6756 | 19,045 | 7.68% | ~742 |
| Tiny-Aya-Base | 261,000 | 29,230,805 | 1.33 | 0.7612 | 19,417 | 7.44% | ~681 |

Fertility is measured on the CPT evaluation text and the other columns on the full corpus, so fertility and chars/token are not exact reciprocals.

- Gemma 4 needs less than half as many tokens as Tiny-Aya for the same text (a 2.2× difference).
- Less efficient tokenizers see less context per sequence and need more tokens per pass over the corpus.
- Vocabulary size alone does not determine efficiency.
- All five tokenizers use only about 7%–15% of their vocabularies on this corpus.

![Tokenizer fertility against bits-per-character after CPT](assets/fertility_vs_bpc.png)

## Environment

**Hardware:** one NVIDIA RTX 3080 Ti (12 GB VRAM). Full-parameter training of these models does not fit in this memory budget.

**Software:** Python 3.14.3 with:

- `transformers`, `datasets`, `accelerate`, `evaluate`, `trl`
- `peft` (v0.19)
- `bitsandbytes`
- `sacrebleu`, `rouge-score`, `nltk`, `bert-score`

## Limitations

- **No ablation.** Every model receives CPT and then SFT. Without SFT-only baselines, SFT results cannot be attributed to CPT.
- **No retrieval baseline.** The study cannot say whether retrieval-augmented generation would outperform parameter updates.
- **Capacity-limited adaptation.** All runs use rank-16 QLoRA with 0.05%–0.89% trainable parameters. CPT results are not an upper bound.
- **Gemma configuration differs.** Its weak results are not a general claim about Gemma models.
- **Knowledge acquisition not isolated.** The study does not establish how much new legal knowledge the adapters internalize.
- **Synthetic QA data.** Pairs were LLM-generated and reviewed by non-lawyers, so errors may remain.
- **Small probes.** The keyword and hand-curated QA probes contain only 3 and 4 items.
- **No expert assessment.** Legal domain experts have not evaluated correctness.

## Future Work

- SFT-only baselines using the same recipe
- A retrieval-augmented baseline on the same base models
- Higher-rank or full-parameter adaptation
- Standard Nepali language-modeling benchmarks
- LLM-as-a-judge and human-in-the-loop evaluation with legal practitioners
- More downstream datasets and tasks

## Ethical Considerations

> [!WARNING]
> This is research work only. These models **cannot and should not replace qualified legal professionals**. Outputs may contain factual errors, outdated information or incorrect legal interpretations. Verify any AI-generated legal content with a licensed practitioner before real-world use.

The training data consist of publicly available legal texts (constitutions, statutes and published rulings). No private, confidential or personally identifiable information was used. Synthetic QA pairs were reviewed, but biases or inaccuracies from generation may remain.

## Data and Code Availability

| Resource | Availability |
|---|---|
| Raw CPT corpus | Not public because of ethical restrictions. De-identified data may be requested from the authors, subject to approval. |
| SFT QA dataset | Available in this repository |
| Code | Available in this repository |
| Model checkpoints | Intended for release alongside the code |

## References

Selected works. See the paper for the full list.

- Biderman et al. (2024). *LoRA learns less and forgets less.* TMLR. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
- Chalkidis et al. (2020). *LEGAL-BERT: The muppets straight out of law school.* Findings of EMNLP.
- Dettmers et al. (2023). *QLoRA: Efficient finetuning of quantized LLMs.* NeurIPS.
- Duwal et al. (2024). *Domain-adaptative continual learning for low-resource tasks: Evaluation on Nepali.* [arXiv:2412.13860](https://arxiv.org/abs/2412.13860)
- Gururangan et al. (2020). *Don't stop pretraining: Adapt language models to domains and tasks.* ACL.
- Hu et al. (2022). *LoRA: Low-rank adaptation of large language models.* ICLR.
- Timilsina et al. (2022). *NepBERTa: Nepali language model trained in a large corpus.* AACL-IJCNLP.
