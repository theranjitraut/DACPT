# 1. Install Dependencies
"""
# install necessary dependencies
# !pip install -q -U "git+https://github.com/huggingface/transformers.git"
# !pip install -q -U "peft>=0.19" datasets trl bitsandbytes accelerate
# !pip install -q evaluate sacrebleu bert-score rouge-score nltk
"""
# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 2. Imports
import os
import re
import math
import json
import datetime
import unicodedata
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import SFTTrainer
from transformers import Trainer, TrainingArguments

# 3. Config
# Chose model
MODEL_KEY = 'gemma'

# Sequence / output
MAX_SEQ_LEN = 512
OUTPUT_DIR  = Path('outputs')
ACTS_DIR = Path('acts')
PATTERN = '*.txt'
RECURSIVE = False
VAL_FRACTION = 0.1
DATA_DIR = Path('data')

OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
HF_TOKEN = os.environ.get('HF_TOKEN')

# Model
MODELS = {
    'gemma':       {'id': 'google/gemma-4-E2B',                    'method': 'qlora', 'lr': 1e-4,  'epochs': 3, 'batch': 1, 'grad_accum': 32},
    'qwen':        {'id': 'Qwen/Qwen3.5-4B',                       'method': 'qlora', 'lr': 1e-4,  'epochs': 3, 'batch': 2, 'grad_accum': 16},
}

LORA_TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

cfg = MODELS[MODEL_KEY]
print(f'Model : {cfg["id"]}')
print(f'Method: {cfg["method"]}')

# 4. Data Preparation
train_path = DATA_DIR / f'train_{MODEL_KEY}.npy'
val_path   = DATA_DIR / f'val_{MODEL_KEY}.npy'

# Building HuggingFace Dataset from .npy
def make_dataset(npy_path, seq_len=MAX_SEQ_LEN):
    ids    = np.load(npy_path).tolist()
    chunks = [ids[i:i+seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    return Dataset.from_dict({'input_ids': chunks, 'labels': chunks})

train_ds = make_dataset(train_path)
val_ds   = make_dataset(val_path)
print(f'Train samples: {len(train_ds):,}  |  Val samples: {len(val_ds):,}')

# 5. Load Model
tokenizer = AutoTokenizer.from_pretrained(cfg['id'], token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token

if cfg['method'] == 'full':
    # only for small models
    model = AutoModelForCausalLM.from_pretrained(
        cfg['id'],
        torch_dtype=torch.bfloat16,
        device_map='cuda',
        low_cpu_mem_usage=True,
        token=HF_TOKEN,
    )
    print('Full model loaded.')

else:
    # QLoRA (larger models)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg['id'],
        quantization_config=bnb_config,
        device_map='cuda',
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        token=HF_TOKEN,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print('QLoRA model loaded.')

# 6. Train
out_dir = OUTPUT_DIR / MODEL_KEY
out_dir.mkdir(parents=True, exist_ok=True)

from trl import SFTConfig, SFTTrainer

training_args = SFTConfig(
    output_dir=str(out_dir),
    num_train_epochs=cfg['epochs'],
    per_device_train_batch_size=cfg['batch'],
    per_device_eval_batch_size=cfg['batch'],
    gradient_accumulation_steps=cfg['grad_accum'],
    gradient_checkpointing=True,
    report_to="wandb",
    eval_strategy='steps',
    eval_steps=20,
    save_steps=200,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    learning_rate=cfg['lr'],
    weight_decay=0.01,
    warmup_ratio=0.03,
    lr_scheduler_type='cosine',
    optim='paged_adamw_8bit' if cfg['method'] == 'qlora' else 'adamw_torch',
    bf16=True,
    logging_steps=20,
    # report_to='none',
    dataloader_num_workers=2,
    # dataset_text_field=None,
    # max_seq_length=MAX_SEQ_LEN,
    loss_type='nll',   # <-- avoids the buggy chunked_nll patching path
)

training_args.dataset_text_field = None
training_args.max_seq_length = MAX_SEQ_LEN

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
)

print('Starting training ...')
start = datetime.datetime.now()
trainer.train()
elapsed = (datetime.datetime.now() - start).total_seconds() / 3600

final_dir = out_dir / 'final'
trainer.save_model(str(final_dir))
tokenizer.save_pretrained(str(final_dir))
print(f'Done. Elapsed: {elapsed:.2f}h  -> {final_dir}')

# 7. (Optional) Merge LoRA Adapters into Base Model
# Only needed for QLoRA models.
if cfg['method'] == 'qlora':
    adapter_path = OUTPUT_DIR / MODEL_KEY / 'final'
    merged_path  = OUTPUT_DIR / MODEL_KEY / 'merged'

    base = AutoModelForCausalLM.from_pretrained(
        cfg['id'], torch_dtype=torch.bfloat16, device_map='cpu')
    peft_model    = PeftModel.from_pretrained(base, str(adapter_path))
    merged_model  = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_path))

    tok = AutoTokenizer.from_pretrained(str(adapter_path))
    tok.save_pretrained(str(merged_path))
    print(f'Merged model saved → {merged_path}')
else:
    print('Full fine-tune — no merge needed.')

# 8. Evaluation - Perplexity & Token Accuracy
# Load best checkpoint for evaluation
merged_path = OUTPUT_DIR / MODEL_KEY / 'merged'
final_path  = OUTPUT_DIR / MODEL_KEY / 'final'
eval_path   = merged_path if merged_path.exists() else final_path

eval_bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

if not merged_path.exists() and (OUTPUT_DIR / MODEL_KEY / 'final').exists():
    eval_model = AutoModelForCausalLM.from_pretrained(
        cfg['id'], quantization_config=eval_bnb_config, device_map='auto', token=HF_TOKEN)
    eval_model = PeftModel.from_pretrained(eval_model, str(final_path))
else:
    eval_model = AutoModelForCausalLM.from_pretrained(
        str(eval_path), quantization_config=eval_bnb_config, device_map='auto')

eval_tok = AutoTokenizer.from_pretrained(str(eval_path) if eval_path.exists() else cfg['id'])
eval_model.eval()
print(f'Loaded from {eval_path}')

# Perplexity
val_ids = torch.tensor(np.load(val_path), dtype=torch.long)
losses  = []

with torch.no_grad():
    for i in range(0, len(val_ids) - MAX_SEQ_LEN, MAX_SEQ_LEN):
        chunk = val_ids[i:i+MAX_SEQ_LEN].unsqueeze(0).to(eval_model.device)
        loss  = eval_model(chunk, labels=chunk).loss.item()
        losses.append(loss)

avg_loss   = float(np.mean(losses))
perplexity = math.exp(avg_loss)
print(f'Val loss   : {avg_loss:.4f}')
print(f'Perplexity : {perplexity:.2f}')

# Top-1 / Top-5 Token Accuracy
top1_correct = top5_correct = total = 0
max_start = len(val_ids) - MAX_SEQ_LEN
indices   = torch.randint(0, max_start, (min(300, max_start),))

with torch.no_grad():
    for i in indices:
        chunk  = val_ids[i:i+MAX_SEQ_LEN].unsqueeze(0).to(eval_model.device)
        logits = eval_model(chunk).logits          # (1, seq, vocab)
        labels = chunk[:, 1:]                       # (1, seq-1)
        logits = logits[:, :-1, :]                  # (1, seq-1, vocab)

        top1_correct += (logits.argmax(-1) == labels).sum().item()
        top5_correct += (labels.unsqueeze(-1) == logits.topk(5, dim=-1).indices).any(-1).sum().item()
        total        += labels.numel()

print(f'Top-1 accuracy : {top1_correct/total*100:.2f}%')
print(f'Top-5 accuracy : {top5_correct/total*100:.2f}%')

# Bits-per-character (BPC)
clean_path = DATA_DIR / 'corpus_clean.txt'
with open(clean_path, encoding='utf-8') as f:
    clean_text = f.read()

ids_bpc  = eval_tok.encode(clean_text)
ids_t    = torch.tensor(ids_bpc, dtype=torch.long)
bpc_losses = []

with torch.no_grad():
    for i in range(0, len(ids_t) - MAX_SEQ_LEN, MAX_SEQ_LEN):
        chunk = ids_t[i:i+MAX_SEQ_LEN].unsqueeze(0).to(eval_model.device)
        bpc_losses.append(eval_model(chunk, labels=chunk).loss.item())

tokens_per_char = len(ids_bpc) / len(clean_text)
bpc = float(np.mean(bpc_losses)) / math.log(2) * tokens_per_char
print(f'Bits-per-character (BPC) : {bpc:.4f}')

# Token Fertility
sample   = clean_text[:50_000]
fertility = len(eval_tok.encode(sample)) / len(sample)
print(f'Token fertility: {fertility:.4f}  (tokens/char)')

# 9. Evaluation — Generation Quality (ROUGE/BLEU/METEOR)
from evaluate import load as eval_load

rouge_metric  = eval_load('rouge')
bleu_metric   = eval_load('sacrebleu')
meteor_metric = eval_load('meteor')

generation_cases = [
    {'prompt': 'नेपालको संविधानको मौलिक हकहरू के के हुन्?',
     'reference': 'नेपालको संविधानले स्वतन्त्रता, समानता, सम्पत्ति, शिक्षा लगायत मौलिक हकहरू प्रत्याभूत गर्दछ।'},
    {'prompt': 'फौजदारी अपराधमा के हुन्छ?',
     'reference': 'फौजदारी अपराधमा अभियुक्तलाई गिरफ्तार गरी अदालतमा पेश गरिन्छ र न्यायिक प्रक्रिया अपनाइन्छ।'},
    {'prompt': 'सर्वोच्च अदालतको अधिकार क्षेत्र के हो?',
     'reference': 'सर्वोच्च अदालतलाई संविधान र कानुनको व्याख्या गर्ने र अन्तिम निर्णय गर्ने अधिकार छ।'},
]

predictions, references = [], []
for case in generation_cases:
    inputs = eval_tok(case['prompt'], return_tensors='pt',
                      truncation=True, max_length=MAX_SEQ_LEN // 2).to(eval_model.device)
    with torch.no_grad():
        out = eval_model.generate(
            **inputs, max_new_tokens=100, do_sample=False,
            repetition_penalty=1.1, pad_token_id=eval_tok.eos_token_id,
        )
    generated = eval_tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    predictions.append(generated)
    references.append(case['reference'])
    print(f'PROMPT: {case["prompt"]}')
    print(f'GEN   : {generated}\n')

rouge  = rouge_metric.compute(predictions=predictions, references=references)
bleu   = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])
meteor = meteor_metric.compute(predictions=predictions, references=references)

print(f'ROUGE-1 : {rouge["rouge1"]:.4f}')
print(f'ROUGE-2 : {rouge["rouge2"]:.4f}')
print(f'ROUGE-L : {rouge["rougeL"]:.4f}')
print(f'BLEU : {bleu["score"]:.2f}')
print(f'METEOR : {meteor["meteor"]:.4f}')

# 10. Evaluation — Keyword Hit Rate & Extractive QA
# Keyword Hit Rate
completion_cases = [
    {'prompt': 'नेपालको संविधान अनुसार प्रत्येक नागरिकलाई',  'expected_keywords': ['अधिकार', 'स्वतन्त्रता', 'समानता', 'न्याय']},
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

# Evalation Charts
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'text.color': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.size': 11,
})

CHART_DIR = OUTPUT_DIR / 'charts'
CHART_DIR.mkdir(exist_ok=True)

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2', '#937860', '#DA8BC3']

def save_and_show(fig, name):
    path = CHART_DIR / f'{name}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved -> {path}')
    plt.show()

print('Plotting utilities ready.')

# Training & Eval Loss Curves
log_history = getattr(trainer.state, 'log_history', []) if 'trainer' in globals() else []

train_steps, train_losses = [], []
eval_steps, eval_losses = [], []

for entry in log_history:
    if 'loss' in entry and 'eval_loss' not in entry:
        train_steps.append(entry['step'])
        train_losses.append(entry['loss'])
    if 'eval_loss' in entry:
        eval_steps.append(entry['step'])
        eval_losses.append(entry['eval_loss'])

if train_losses or eval_losses:
    fig, ax = plt.subplots(figsize=(9, 5))
    if train_losses:
        ax.plot(train_steps, train_losses, label='Train loss', color=COLORS[0], linewidth=2)
    if eval_losses:
        ax.plot(eval_steps, eval_losses, label='Eval loss', color=COLORS[1], linewidth=2, marker='o')
    ax.set_xlabel('Training step')
    ax.set_ylabel('Loss')
    ax.set_title(f'{MODEL_KEY.upper()} — Training & Evaluation Loss')
    ax.legend()
    save_and_show(fig, f'{MODEL_KEY}_loss_curves')
else:
    print('No training log history found -- run the Train cell first.')

# Validation Loss & Perplexity
if 'avg_loss' in globals() and 'perplexity' in globals():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].bar(['Val Loss'], [avg_loss], color=COLORS[0], width=0.5)
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Validation Loss')
    axes[0].text(0, avg_loss, f'{avg_loss:.4f}', ha='center', va='bottom', fontweight='bold')

    axes[1].bar(['Perplexity'], [perplexity], color=COLORS[1], width=0.5)
    axes[1].set_ylabel('Perplexity')
    axes[1].set_title('Perplexity')
    axes[1].text(0, perplexity, f'{perplexity:.2f}', ha='center', va='bottom', fontweight='bold')

    fig.suptitle(f'{MODEL_KEY.upper()} — Language Modeling Metrics', fontsize=13)
    fig.tight_layout()
    save_and_show(fig, f'{MODEL_KEY}_perplexity')
else:
    print('Run the Perplexity cell first.')

# Top-1 / Top-5 Token Accuracy
if 'top1_correct' in globals() and 'total' in globals():
    top1_acc = top1_correct / total * 100
    top5_acc = top5_correct / total * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(['Top-1', 'Top-5'], [top1_acc, top5_acc], color=[COLORS[0], COLORS[2]], width=0.5)
    for b, v in zip(bars, [top1_acc, top5_acc]):
        ax.text(b.get_x() + b.get_width()/2, v, f'{v:.2f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 100)
    ax.set_title(f'{MODEL_KEY.upper()} — Token Prediction Accuracy')
    save_and_show(fig, f'{MODEL_KEY}_token_accuracy')
else:
    print('Run the Top-1 / Top-5 Accuracy cell first.')

# Bits-per-Character & Token Fertility
if 'bpc' in globals() and 'fertility' in globals():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].bar(['BPC'], [bpc], color=COLORS[3], width=0.5)
    axes[0].set_title('Bits-per-Character')
    axes[0].text(0, bpc, f'{bpc:.4f}', ha='center', va='bottom', fontweight='bold')

    axes[1].bar(['Fertility'], [fertility], color=COLORS[4], width=0.5)
    axes[1].set_title('Token Fertility (tokens/char)')
    axes[1].text(0, fertility, f'{fertility:.4f}', ha='center', va='bottom', fontweight='bold')

    fig.suptitle(f'{MODEL_KEY.upper()} — Tokenization Efficiency', fontsize=13)
    fig.tight_layout()
    save_and_show(fig, f'{MODEL_KEY}_bpc_fertility')
else:
    print('Run the BPC / Fertility cell first.')

# Generation Quality -- ROUGE / BLEU / METEOR
if 'rouge' in globals() and 'bleu' in globals() and 'meteor' in globals():
    metric_names = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BLEU', 'METEOR']
    metric_vals  = [rouge['rouge1'], rouge['rouge2'], rouge['rougeL'],
                     bleu['score'] / 100, meteor['meteor']]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(metric_names, metric_vals, color=COLORS[:5])
    for b, v in zip(bars, metric_vals):
        ax.text(b.get_x() + b.get_width()/2, v, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Score (0-1, BLEU scaled /100)')
    ax.set_ylim(0, 1)
    ax.set_title(f'{MODEL_KEY.upper()} — Generation Quality Metrics')
    save_and_show(fig, f'{MODEL_KEY}_generation_quality')
else:
    print('Run the ROUGE / BLEU / METEOR cell first.')

# Downstream Task Performance
has_kw = 'hits' in globals() and 'completion_cases' in globals()
has_qa = 'em_scores' in globals() and 'f1_scores' in globals()

if has_kw or has_qa:
    labels, values = [], []
    if has_kw:
        labels.append('Keyword\nHit Rate')
        values.append(hits / len(completion_cases) * 100)
    if has_qa:
        labels.append('Exact\nMatch')
        values.append(float(np.mean(em_scores)) * 100)
        labels.append('Token F1')
        values.append(float(np.mean(f1_scores)) * 100)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=COLORS[:len(labels)])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.set_ylim(0, 100)
    ax.set_title(f'{MODEL_KEY.upper()} — Downstream Task Performance')
    save_and_show(fig, f'{MODEL_KEY}_downstream_tasks')
else:
    print('Run the Keyword Hit Rate / Extractive QA cells first.')

# Catastrophic forgetting
RUN_RETENTION_CHECK = True  # (loads a 2nd model -- memory heavy)
GENERAL_CORPUS_PATH = Path('general_nepali_text.txt')  # model pretrain general Nepali text

if RUN_RETENTION_CHECK:
    if not GENERAL_CORPUS_PATH.exists():
        print(f'Set GENERAL_CORPUS_PATH to a real general-domain Nepali file. '
              f'{GENERAL_CORPUS_PATH} not found -- skipping.')
    else:
        with open(GENERAL_CORPUS_PATH, encoding='utf-8') as f:
            general_text = f.read()
        general_ids = torch.tensor(eval_tok.encode(general_text), dtype=torch.long)

        def general_ppl(model, ids, seq_len=MAX_SEQ_LEN):
            losses = []
            with torch.no_grad():
                for i in range(0, len(ids) - seq_len, seq_len):
                    chunk = ids[i:i+seq_len].unsqueeze(0).to(model.device)
                    losses.append(model(chunk, labels=chunk).loss.item())
            avg = float(np.mean(losses))
            return avg, math.exp(avg)

        # CPT model on general-domain text
        cpt_general_loss, cpt_general_ppl = general_ppl(eval_model, general_ids)

        # Base (pre-CPT) model on the same general-domain text
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg['id'], torch_dtype=torch.bfloat16, device_map='auto')
        base_model.eval()
        base_general_loss, base_general_ppl = general_ppl(base_model, general_ids)
        del base_model
        torch.cuda.empty_cache()

        retention_gap_pct = (cpt_general_ppl - base_general_ppl) / base_general_ppl * 100

        print(f'Base model  -- general PPL : {base_general_ppl:.2f}')
        print(f'CPT model   -- general PPL : {cpt_general_ppl:.2f}')
        print(f'Relative change             : {retention_gap_pct:+.1f}%  '
              f'({"forgetting risk" if retention_gap_pct > 20 else "acceptable"})')
else:
    print('RUN_RETENTION_CHECK is False. Set it to True (with a real GENERAL_CORPUS_PATH) to run this check.')

if 'base_general_ppl' in globals() and 'cpt_general_ppl' in globals():
    fig, ax = plt.subplots(figsize=(7, 5))
    vals = [base_general_ppl, cpt_general_ppl]
    bars = ax.bar(['Base model', 'CPT model'], vals, color=[COLORS[2], COLORS[3]])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Perplexity (general-domain Nepali text)')
    ax.set_title(f'{MODEL_KEY.upper()} \u2014 Forgetting Check ({retention_gap_pct:+.1f}% change)')
    save_and_show(fig, f'{MODEL_KEY}_retention_check')
else:
    print('Run the General-Domain Retention Check cell (Section 8b, RUN_RETENTION_CHECK=True) first.')

# Verified ground-truth citations
import re
valid_citations = {
    'धारा ३५',      # Constitution, Art. 35
    'धारा १६',      # Constitution, Art. 16
    'ऐन, २०७४',     # Act year reference
    'दफा १०',       # Criminal Procedure Code, Sec. 10
}

# Prompts designed to invite the model to cite specific legal provisions.
citation_cases = [
    'नेपालको संविधानको धारा ३५ मा के व्यवस्था छ?',
    'मुलुकी फौजदारी कार्यविधि संहिताको दफा १० अनुसार के गर्नुपर्छ?',
    'श्रम ऐन, २०७४ अन्तर्गत के व्यवस्था छ?',
]

CITATION_PATTERN = re.compile(r'(धारा\s*[०-९0-9]+|दफा\s*[०-९0-9]+|ऐन\s*,?\s*[०-९0-9]{3,4})')

total_citations_found = 0
fabricated_citations  = 0
matched_citations      = []

for prompt in citation_cases:
    inputs = eval_tok(prompt, return_tensors='pt').to(eval_model.device)
    with torch.no_grad():
        out = eval_model.generate(
            **inputs, max_new_tokens=120, do_sample=False,
            repetition_penalty=1.1, pad_token_id=eval_tok.eos_token_id,
        )
    generated = eval_tok.decode(out[0], skip_special_tokens=True)
    found = CITATION_PATTERN.findall(generated)
    for c in found:
        total_citations_found += 1
        c_norm = re.sub(r'\s+', ' ', c.strip())
        if c_norm in valid_citations:
            matched_citations.append(c_norm)
        else:
            fabricated_citations += 1
    print(f'PROMPT: {prompt}')
    print(f'CITATIONS FOUND: {found}\n')

fabrication_rate = (fabricated_citations / total_citations_found * 100) if total_citations_found else 0.0
print(f'Total citation-shaped strings generated : {total_citations_found}')
print(f'Matched verified citations               : {len(matched_citations)}')
print(f'Unverified / likely fabricated           : {fabricated_citations}')
print(f'Fabrication rate                         : {fabrication_rate:.1f}%')

if 'total_citations_found' in globals() and total_citations_found > 0:
    fig, ax = plt.subplots(figsize=(7, 5))
    verified = total_citations_found - fabricated_citations
    vals = [verified, fabricated_citations]
    ax.bar(['Verified\ncitations', 'Unverified /\nfabricated'], vals, color=[COLORS[2], COLORS[3]])
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Count of citation-shaped strings')
    ax.set_title(f'{MODEL_KEY.upper()} \u2014 Legal Citation Grounding ({fabrication_rate:.1f}% fabricated)')
    save_and_show(fig, f'{MODEL_KEY}_citation_grounding')
else:
    print('Run the Legal Citation Grounding Check cell (Section 10b) first, and confirm citations were generated.')

# 11. Generate Text
prompt = 'नेपालको'   # can change this

inputs = eval_tok(prompt, return_tensors='pt').to(eval_model.device)
with torch.no_grad():
    out = eval_model.generate(
        **inputs,
        max_new_tokens=500,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.1,
        pad_token_id=eval_tok.eos_token_id,
    )
print(eval_tok.decode(out[0], skip_special_tokens=True))
