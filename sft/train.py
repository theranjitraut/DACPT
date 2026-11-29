# Installing Dependencies
"""
pip install -q -U "peft>=0.19" datasets trl bitsandbytes accelerate
pip install -q transformers evaluate sacrebleu rouge-score nltk

Importing necessary libraries
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

"""
# Importing
# Importing necessary libraries
import os
import re
import json
import math
import random
import unicodedata

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import SFTConfig, SFTTrainer

# Configuration
# Using the model you continually pretrained in the previous notebook.
# Pointing this at the LOCAL folder it was saved to:
#   - outputs/<MODEL_KEY>/merged   (if it was QLoRA and you ran the merge step)
#   - outputs/<MODEL_KEY>/final    (if it was a full fine-tune, e.g. small Gemma)
MODEL_ID = "outputs/gemma/merged"            # <-- path to YOUR CPT'd model
DATASET_PATH = "legal_qna_dataset.json"      # Alpaca-format JSON file
OUTPUT_DIR = "outputs/legal_qna"
MAX_SEQ_LEN = 512
VAL_FRACTION = 0.1
SEED = 42
HF_TOKEN = os.environ.get("HF_TOKEN")       # not needed for a local path, harmless to keep

assert os.path.isdir(MODEL_ID), (
    f"'{MODEL_ID}' not found. Set MODEL_ID to the folder your CPT model was "
    f"saved to in the previous notebook (outputs/<MODEL_KEY>/merged or /final)."
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Loading base model (QLoRA, 4-bit)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    low_cpu_mem_usage=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="cuda",
    attn_implementation="eager",
    token=HF_TOKEN,
)
base_model = prepare_model_for_kbit_training(base_model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    #  "gate_proj", "up_proj", "down_proj"], # <- this avoids for gemma4
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Loading Alpaca-format dataset and format prompts
PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a general nepali question, paired with "
    "additional context. Write a response that correctly answers the question.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a general nepali question. Write a "
    "response that correctly answers the question.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n{output}"
)

def format_example(ex):
    if ex.get("input", "").strip():
        text = PROMPT_WITH_INPUT.format(
            instruction=ex["instruction"], input=ex["input"], output=ex["output"]
        )
    else:
        text = PROMPT_NO_INPUT.format(
            instruction=ex["instruction"], output=ex["output"]
        )
    return {"text": text + tokenizer.eos_token}


with open(DATASET_PATH, encoding="utf-8") as f:
    raw_data = json.load(f)

random.shuffle(raw_data)
n_val = max(1, int(len(raw_data) * VAL_FRACTION))
val_raw, train_raw = raw_data[:n_val], raw_data[n_val:]

train_ds = Dataset.from_list(train_raw).map(format_example)
val_ds = Dataset.from_list(val_raw).map(format_example)
print(f"Train examples: {len(train_ds)} | Val examples: {len(val_ds)}")

# Training
# Training (SFTTrainer)
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=32,
    gradient_checkpointing=True,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    bf16=True,
    logging_steps=10,
    # max_seq_length=MAX_SEQ_LEN,
    # dataset_text_field="text",
    packing=False,
    report_to="wandb",
    loss_type='nll',   # <- this avoids the buggy chunked_nll patching path
)

training_args.dataset_text_field = "text"
training_args.max_seq_length = MAX_SEQ_LEN

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer, # <-  this bypasses the AutoProcessor auto-detect path

)

trainer.train()

final_adapter_path = os.path.join(OUTPUT_DIR, "instruct-final")
trainer.save_model(final_adapter_path)
tokenizer.save_pretrained(final_adapter_path)
print(f"Adapter saved -> {final_adapter_path}")

# Merging LoRA adapter into base model
# del model, base_model, trainer
torch.cuda.empty_cache()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# base_model = AutoModelForCausalLM.from_pretrained(
#     MODEL_ID,
#     quantization_config=bnb_config,
#     device_map="cuda",
#     attn_implementation="eager",
#     token=HF_TOKEN,
# )
# base_model = prepare_model_for_kbit_training(base_model)

# lora_config = LoraConfig(
#     r=16,
#     lora_alpha=32,
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
#     # target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
#                     #  "gate_proj", "up_proj", "down_proj"],
# )
# model = get_peft_model(base_model, lora_config)
# model.print_trainable_parameters()

# Merging LoRA adapter into base model
# del model, base_model, trainer
# torch.cuda.empty_cache()
final_adapter_path = os.path.join(OUTPUT_DIR, "instruct-final")

base_for_merge = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", token=HF_TOKEN
)
peft_model = PeftModel.from_pretrained(base_for_merge, final_adapter_path)
merged_model = peft_model.merge_and_unload()

merged_path = os.path.join(OUTPUT_DIR, "instruct-merged")
merged_model.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)
print(f"Merged model saved -> {merged_path}")

final_adapter_path = os.path.join(OUTPUT_DIR, "instruct-final")
merged_path = os.path.join(OUTPUT_DIR, "instruct-merged")

# Loading fine-tuned model for evaluation
eval_bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
eval_tok = AutoTokenizer.from_pretrained(merged_path)
eval_model = AutoModelForCausalLM.from_pretrained(
    merged_path, quantization_config=eval_bnb_config, device_map="cuda", low_cpu_mem_usage=True,
)
eval_model.eval()

# Generation
def generate(prompt, max_new_tokens=200):
    inputs = eval_tok(prompt, return_tensors="pt").to(eval_model.device)
    with torch.no_grad():
        out = eval_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=eval_tok.eos_token_id,
        )
    text = eval_tok.decode(out[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

generate(prompt="नेपाल पर्यटन, होटल तथा पर्वतीय प्रतिष्ठान (नाथम) ले कुन-कुन मुख्य काम गर्छ?")

generate(prompt="नेपाल पर्यटन, होटल तथा पर्वतीय प्रतिष्ठान विकास समिति (गठन) आदेश, २०८३ अनुसार समितिको गठन कसरी गरिन्छ ?")

# Loading Alpaca-format dataset and format prompts
PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a legal question, paired with "
    "additional context. Write a response that correctly answers the question.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a legal question. Write a "
    "response that correctly answers the question.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n{output}"
)

def format_example(ex):
    if ex.get("input", "").strip():
        text = PROMPT_WITH_INPUT.format(
            instruction=ex["instruction"], input=ex["input"], output=ex["output"]
        )
    else:
        text = PROMPT_NO_INPUT.format(
            instruction=ex["instruction"], output=ex["output"]
        )
    return {"text": text + tokenizer.eos_token}


with open(DATASET_PATH, encoding="utf-8") as f:
    raw_data = json.load(f)

random.shuffle(raw_data)
n_val = max(1, int(len(raw_data) * VAL_FRACTION))
val_raw, train_raw = raw_data[:n_val], raw_data[n_val:]

train_ds = Dataset.from_list(train_raw).map(format_example)
val_ds = Dataset.from_list(val_raw).map(format_example)
print(f"Train examples: {len(train_ds)} | Val examples: {len(val_ds)}")

# Evaluation
# Perplexity on held-out val set
losses = []
with torch.no_grad():
    for ex in val_raw:
        text = format_example(ex)["text"]
        ids = eval_tok(text, return_tensors="pt", truncation=True,
                        max_length=MAX_SEQ_LEN).input_ids.to(eval_model.device)
        if ids.shape[1] < 2:
            continue
        loss = eval_model(ids, labels=ids).loss.item()
        losses.append(loss)

avg_loss = float(np.mean(losses))
perplexity = math.exp(avg_loss)
print(f"Val loss   : {avg_loss:.4f}")
print(f"Perplexity : {perplexity:.2f}")

# Generatin quality (ROUGE / BLEU / METEOR)
from evaluate import load as eval_load

rouge_metric = eval_load("rouge")
bleu_metric = eval_load("sacrebleu")
meteor_metric = eval_load("meteor")

predictions, references = [], []
for ex in val_raw:
    prompt = (
        PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"], output="")
        if ex.get("input", "").strip()
        else PROMPT_NO_INPUT.format(instruction=ex["instruction"], output="")
    )
    pred = generate(prompt, max_new_tokens=150)
    predictions.append(pred)
    references.append(ex["output"])

rouge = rouge_metric.compute(predictions=predictions, references=references)
bleu = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])
meteor = meteor_metric.compute(predictions=predictions, references=references)

print(f"ROUGE-1 : {rouge['rouge1']:.4f}")
print(f"ROUGE-2 : {rouge['rouge2']:.4f}")
print(f"ROUGE-L : {rouge['rougeL']:.4f}")
print(f"BLEU    : {bleu['score']:.2f}")
print(f"METEOR  : {meteor['meteor']:.4f}")

# Exact match and Token f1 (Extractive QA style)
def normalize(text):
    text = unicodedata.normalize("NFC", text.lower().strip())
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def token_f1(pred, ref):
    pred_tokens, ref_tokens = normalize(pred).split(), normalize(ref).split()
    common = set(pred_tokens) & set(ref_tokens)
    if not common or not pred_tokens or not ref_tokens:
        return 0.0
    p = len(common) / len(pred_tokens)
    r = len(common) / len(ref_tokens)
    return 2 * p * r / (p + r)


em_scores, f1_scores = [], []
for ex in val_raw:
    prompt = (
        PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"], output="")
        if ex.get("input", "").strip()
        else PROMPT_NO_INPUT.format(instruction=ex["instruction"], output="")
    )
    pred = generate(prompt, max_new_tokens=100)
    ref = ex["output"]
    em_scores.append(1.0 if normalize(pred) == normalize(ref) else 0.0)
    f1_scores.append(token_f1(pred, ref))

print(f"Exact Match : {np.mean(em_scores) * 100:.2f}%")
print(f"Token F1    : {np.mean(f1_scores) * 100:.2f}%")

# Extractive QA — Exact Match & Token F1
qa_pairs = [
    {'question': 'नेपालको संविधान कहिले जारी भयो?', 'answer': '२०७२ असोज ३'},
    {'question': 'सर्वोच्च अदालतको प्रधान न्यायाधीश को नियुक्त गर्छ?', 'answer': 'राष्ट्रपतिले'},
    {'question': 'मुलुकी फौजदारी कार्यविधि संहिता कहिले लागू भयो?', 'answer': '२०७५ भदौ १'},
    {'question': 'नेपालमा मृत्युदण्डको व्यवस्था छ कि छैन?', 'answer': 'छैन'},
]

def normalize(text):
    text = unicodedata.normalize('NFC', text.lower().strip())
    return re.sub(r'\s+', ' ', text)

def token_f1(pred, ref):
    common = set(pred) & set(ref)
    if not common:
        return 0.0
    p = len(common) / len(pred)
    r = len(common) / len(ref)
    return 2 * p * r / (p + r)

em_scores, f1_scores = [], []

for pair in qa_pairs:
    prompt = f'प्रश्न: {pair["question"]}\nउत्तर:'
    inputs = eval_tok(prompt, return_tensors='pt',
                      truncation=True, max_length=MAX_SEQ_LEN // 2).to(eval_model.device)
    with torch.no_grad():
        out = eval_model.generate(
            **inputs, max_new_tokens=80, do_sample=False,
            pad_token_id=eval_tok.eos_token_id,
        )
    pred = eval_tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    pred_n, ref_n = normalize(pred), normalize(pair['answer'])
    em_scores.append(float(pred_n == ref_n))
    f1_scores.append(token_f1(list(pred_n), list(ref_n)))

print(f'Exact Match : {np.mean(em_scores)*100:.2f}%')
print(f'Token F1    : {np.mean(f1_scores)*100:.2f}%')

# Keyword Hit Rate
# Need to add own prompts + expected general nepali keywords here
completion_cases = [
    {'prompt': 'नेपालको संविधान अनुसार प्रत्येक नागरिकलाई', 'expected_keywords': ['अधिकार', 'स्वतन्त्रता', 'समानता', 'न्याय']},
    {'prompt': 'फौजदारी कसुरमा अभियुक्तलाई', 'expected_keywords': ['वकिल', 'प्रतिरक्षा', 'अदालत', 'थुना']},
    {'prompt': 'सर्वोच्च अदालतले', 'expected_keywords': ['फैसला', 'आदेश', 'न्यायाधीश', 'पुनरावेदन']},
    ]

hits = 0
for case in completion_cases:
    inputs = eval_tok(case['prompt'], return_tensors='pt').to(eval_model.device)
    with torch.no_grad():
        out = eval_model.generate(
            **inputs, max_new_tokens=80, do_sample=True,
            temperature=0.7, top_p=0.9, repetition_penalty=1.1,
            pad_token_id=eval_tok.eos_token_id,
        )
    generated = eval_tok.decode(out[0], skip_special_tokens=True)
    hit = any(kw in generated for kw in case['expected_keywords'])
    if hit:
        hits += 1

print(f'Keyword hit rate : {hits}/{len(completion_cases)} = {hits/len(completion_cases)*100:.1f}%')

# Keyword Hit Rate (domain-relevance check)
def keyword_hit_rate(cases):
    hits = 0
    for case in cases:
        pred = generate(case["prompt"], max_new_tokens=100)
        pred_norm = normalize(pred)
        if any(normalize(k) in pred_norm for k in case["expected_keywords"]):
            hits += 1
    return hits / len(cases)


# Populate with a few domain-specific probe prompts + expected keywords
keyword_cases = [
    {
        "prompt": PROMPT_NO_INPUT.format(
            instruction="What are the fundamental rights guaranteed to citizens?",
            output="",
        ),
        "expected_keywords": ["right", "freedom", "equality", "justice"],
    },
]
if keyword_cases:
    hit_rate = keyword_hit_rate(keyword_cases)
    print(f"Keyword Hit Rate : {hit_rate * 100:.2f}%")

# BERTScore (semantic similarity, paraphrase-robust)
# pip install -q bert-score
from bert_score import score as bertscore_score

# Reuse the same predictions/references generated in Section 8.
# For multilingual text (e.g. Nepali) pass lang="other" and a multilingual
# model, e.g. model_type="bert-base-multilingual-cased".
P, R, F1 = bertscore_score(
    predictions, references,
    lang="en",                                  # change to "other" / mBERT for non-English
    # model_type="bert-base-multilingual-cased",
    verbose=False,
)
bertscore_precision = float(P.mean())
bertscore_recall = float(R.mean())
bertscore_f1 = float(F1.mean())
print(f"BERTScore P/R/F1 : {bertscore_precision:.4f} / {bertscore_recall:.4f} / {bertscore_f1:.4f}")

# Citation Fabrication/Grounding rate
# Replace with citations you have manually verified against the actual
# statute text. Do NOT populate this from model output or unverified sources.
# valid_citations = {
    # "Article 35", "Article 16", "Section 10",
# }
# CITATION_PATTERN = re.compile(r"(Article|Section|Act)\s+\d+", re.IGNORECASE)

valid_citations = {
    'धारा ३५',      # Constitution, Art. 35 (PLACEHOLDER -- verify before use)
    'धारा १६',      # Constitution, Art. 16 (PLACEHOLDER -- verify before use)
    'ऐन, २०७४',     # Act year reference (PLACEHOLDER -- verify before use)
    'दफा १०',       # Criminal Procedure Code, Sec. 10 (PLACEHOLDER -- verify before use)
}

# Prompts designed to invite the model to cite specific legal provisions.
citation_cases = [
    'नेपालको संविधानको धारा ३५ मा के व्यवस्था छ?',
    'मुलुकी फौजदारी कार्यविधि संहिताको दफा १० अनुसार के गर्नुपर्छ?',
    'श्रम ऐन, २०७४ अन्तर्गत के व्यवस्था छ?',
]

CITATION_PATTERN = re.compile(r'(धारा\s*[०-९0-9]+|दफा\s*[०-९0-9]+|ऐन\s*,?\s*[०-९0-9]{3,4})')

citation_probe_prompts = [p for p in predictions]  # reuse Section 8 generations
total_citations_found = 0
fabricated_citations = 0
for pred in citation_probe_prompts:
    found = CITATION_PATTERN.findall(pred)
    for _ in found:
        total_citations_found += 1
    for match in CITATION_PATTERN.finditer(pred):
        if match.group(0) not in valid_citations:
            fabricated_citations += 1

if total_citations_found > 0:
    fabrication_rate = fabricated_citations / total_citations_found * 100
    print(f"Citation fabrication rate : {fabrication_rate:.2f}% "
          f"({fabricated_citations}/{total_citations_found})")
else:
    fabrication_rate = None
    print("No citation-shaped strings found in generations.")

# Answer length ratio (verbosity / truncation check)
length_ratios = [
    len(pred.split()) / max(1, len(ref.split()))
    for pred, ref in zip(predictions, references)
]
avg_length_ratio = float(np.mean(length_ratios))
print(f"Avg answer length ratio (pred/ref) : {avg_length_ratio:.2f}")

# Consistency score (same question, repeated sampling)
# Generates each question twice and checks how similar the two answers are
# (token-F1 between them). Low consistency -> unstable / unreliable answers.
consistency_sample = val_raw[: min(10, len(val_raw))]
consistency_scores = []
for ex in consistency_sample:
    prompt = (
        PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"], output="")
        if ex.get("input", "").strip()
        else PROMPT_NO_INPUT.format(instruction=ex["instruction"], output="")
    )
    a = generate(prompt, max_new_tokens=100)
    b = generate(prompt, max_new_tokens=100)
    consistency_scores.append(token_f1(a, b))
avg_consistency = float(np.mean(consistency_scores))
print(f"Consistency score (self-agreement F1) : {avg_consistency:.4f}")

# # LLM-as-Judge
# Anthropic
# Requires ANTHROPIC_API_KEY in the environment. Scores each answer 1-5 on
# correctness/completeness using a stronger model as judge. Skips cleanly
# if no key is set, since this calls an external API and costs money.
llm_judge_scores = []
if os.environ.get("ANTHROPIC_API_KEY"):
    import anthropic

    client = anthropic.Anthropic()
    judge_sample = val_raw[: min(10, len(val_raw))]

    for ex, pred in zip(judge_sample, predictions[: len(judge_sample)]):
        judge_prompt = (
            "You are grading a legal QnA answer. Question: "
            f"{ex['instruction']}\nReference answer: {ex['output']}\n"
            f"Model answer: {pred}\n\n"
            "Score the model answer's correctness and completeness from 1 "
            "(wrong/irrelevant) to 5 (fully correct and complete) relative "
            "to the reference. Reply with ONLY the integer score."
        )
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=5,
            messages=[{"role": "user", "content": judge_prompt}],
        )
        try:
            llm_judge_scores.append(int(resp.content[0].text.strip()))
        except (ValueError, IndexError):
            pass

    if llm_judge_scores:
        avg_judge_score = float(np.mean(llm_judge_scores))
        print(f"LLM-as-judge avg score (1-5) : {avg_judge_score:.2f}")
else:
    avg_judge_score = None
    print("Skipping LLM-as-judge -- set ANTHROPIC_API_KEY to enable.")

# OpenAI
llm_judge_scores = []
if os.environ.get("OPENAI_API_KEY"):
    from openai import OpenAI

    client = OpenAI()  # or OpenAI(base_url="https://api.together.xyz/v1") for compatible providers
    judge_sample = val_raw[: min(10, len(val_raw))]

    for ex, pred in zip(judge_sample, predictions[: len(judge_sample)]):
        judge_prompt = (
            "You are grading a legal QnA answer. Question: "
            f"{ex['instruction']}\nReference answer: {ex['output']}\n"
            f"Model answer: {pred}\n\n"
            "Score the model answer's correctness and completeness from 1 "
            "(wrong/irrelevant) to 5 (fully correct and complete) relative "
            "to the reference. Reply with ONLY the integer score."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",              # swap for any model the endpoint serves
            max_tokens=5,
            messages=[{"role": "user", "content": judge_prompt}],
        )
        try:
            llm_judge_scores.append(int(resp.choices[0].message.content.strip()))
        except (ValueError, IndexError):
            pass

# Qwen
llm_judge_scores = []
JUDGE_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"   # any instruct model, ideally NOT the model being evaluated

judge_tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID)
judge_model = AutoModelForCausalLM.from_pretrained(
    JUDGE_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)

judge_sample = val_raw[: min(10, len(val_raw))]
for ex, pred in zip(judge_sample, predictions[: len(judge_sample)]):
    judge_prompt = (
        "You are grading a legal QnA answer. Question: "
        f"{ex['instruction']}\nReference answer: {ex['output']}\n"
        f"Model answer: {pred}\n\n"
        "Score the model answer's correctness and completeness from 1 "
        "(wrong/irrelevant) to 5 (fully correct and complete) relative "
        "to the reference. Reply with ONLY the integer score."
    )
    inputs = judge_tok(judge_prompt, return_tensors="pt").to(judge_model.device)
    with torch.no_grad():
        out = judge_model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                    pad_token_id=judge_tok.eos_token_id)
    text = judge_tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    try:
        llm_judge_scores.append(int(re.search(r"\d", text).group()))
    except (AttributeError, ValueError):
        pass

# Gemini
llm_judge_scores = []
if os.environ.get("GEMINI_API_KEY"):
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    judge_sample = val_raw[: min(10, len(val_raw))]

    for ex, pred in zip(judge_sample, predictions[: len(judge_sample)]):
        judge_prompt = (
            "You are grading a legal QnA answer. Question: "
            f"{ex['instruction']}\nReference answer: {ex['output']}\n"
            f"Model answer: {pred}\n\n"
            "Score the model answer's correctness and completeness from 1 "
            "(wrong/irrelevant) to 5 (fully correct and complete) relative "
            "to the reference. Reply with ONLY the integer score."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",           # or gemini-2.5-pro for a stronger judge
            contents=judge_prompt,
        )
        try:
            llm_judge_scores.append(int(re.search(r"\d", resp.text).group()))
        except (AttributeError, ValueError):
            pass

# !pip install mistralai --break-system-packages
# !pip install mistralai

# Mistral
llm_judge_scores = []
if os.environ.get("MISTRAL_API_KEY"):
    from mistralai.client import Mistral

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    judge_sample = val_raw[: min(10, len(val_raw))]

    for ex, pred in zip(judge_sample, predictions[: len(judge_sample)]):
        judge_prompt = (
            "You are grading a legal QnA answer. Question: "
            f"{ex['instruction']}\nReference answer: {ex['output']}\n"
            f"Model answer: {pred}\n\n"
            "Score the model answer's correctness and completeness from 1 "
            "(wrong/irrelevant) to 5 (fully correct and complete) relative "
            "to the reference. Reply with ONLY the integer score."
        )
        resp = client.chat.complete(
            model="mistral-large-latest",        # or mistral-medium-latest / mistral-small-latest
            max_tokens=5,
            messages=[{"role": "user", "content": judge_prompt}],
        )
        try:
            llm_judge_scores.append(int(re.search(r"\d", resp.choices[0].message.content).group()))
        except (AttributeError, ValueError):
            pass

# Summary
results = {
    "perplexity": perplexity,
    "val_loss": avg_loss,
    "rouge1": rouge["rouge1"],
    "rouge2": rouge["rouge2"],
    "rougeL": rouge["rougeL"],
    "bleu": bleu["score"],
    "meteor": meteor["meteor"],
    "exact_match": float(np.mean(em_scores)),
    "token_f1": float(np.mean(f1_scores)),
    "bertscore_precision": bertscore_precision,
    "bertscore_recall": bertscore_recall,
    "bertscore_f1": bertscore_f1,
    "citation_fabrication_rate_pct": fabrication_rate,
    "avg_answer_length_ratio": avg_length_ratio,
    "consistency_score": avg_consistency,
    "llm_judge_avg_score": avg_judge_score if llm_judge_scores else None,
}
with open(os.path.join(OUTPUT_DIR, "eval_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2))

