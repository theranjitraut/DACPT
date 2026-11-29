# Pre-processing
# Page-number removal (English + Nepali/Devanagari)
DEVANAGARI_DIGITS = "०१२३४५६७८९"
DIGIT_CLASS = r"0-9" + DEVANAGARI_DIGITS

NEPALI_PAGE_WORDS = r"(?:पृष्ठ|पेज|पन्ना)"
ENGLISH_PAGE_WORDS = r"(?:page|pg\.?)"

def remove_page_numbers(text: str) -> str:
"""
Removes standalone page-number lines/tokens in both English and Nepali (Devanagari) numerals. Handles patterns such as:
        12          १२            Page 12        page - 12
        पृष्ठ १२    पेज: १२       - 12 -         ~ १२ ~
"""
    digit = f"[{DIGIT_CLASS}]"

    line_only_pattern = re.compile(
        rf"(?m)^[\s\-–—_~.\|\[\]()]*{digit}{{1,4}}[\s\-–—_~.\|\[\]()]*$"
    )
    text = line_only_pattern.sub("", text)

    labeled_line_pattern = re.compile(
        rf"(?mi)^[\s\-–—_~.\|]*(?:{ENGLISH_PAGE_WORDS}|{NEPALI_PAGE_WORDS})"
        rf"[\s:\-–—.]*{digit}{{1,4}}[\s\-–—_~.\|]*$"
    )
    text = labeled_line_pattern.sub("", text)

    inline_labeled_pattern = re.compile(
        rf"(?i)\b(?:{ENGLISH_PAGE_WORDS}|{NEPALI_PAGE_WORDS})[\s:\-–—.]*{digit}{{1,4}}\b"
    )
    text = inline_labeled_pattern.sub(" ", text)

    return text

# Structure-preserving cleaning (per file)
def clean_nepali_legal(text: str) -> str:
    text = unicodedata.normalize('NFC', text)               # compose Devanagari
    text = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', '', text)    # strip control chars
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = remove_page_numbers(text)                        # English + Nepali

    # Markdown horizontal rules
    text = re.sub(r"(?m)^\s*([-*_])\1{2,}\s*$", "", text)

    # Heading markers -> keep heading text
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)

    # Bold/italic -> keep enclosed text
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*(?!\s)(.*?)(?<!\s)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.*?)(?<!\s)_(?!\w)", r"\1", text)

    # Markdown links -> keep link text
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)

    # Inline code backticks
    text = text.replace("`", "")

    # NOTE: legal clause numbering ("-", "(a)", "(क)", "१.") is
    # intentionally left untouched -- it's structure, not markdown noise.

    # Collapse intra-line whitespace only
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]

    # Collapse 2+ blank lines into a single blank line (keep paragraphs)
    cleaned_lines, blank_run = [], 0
    for ln in lines:
        if ln == "":
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append(ln)
        else:
            blank_run = 0
            cleaned_lines.append(ln)

    return "\n".join(cleaned_lines).strip("\n")


def collect_files(folder: Path, pattern: str, recursive: bool):
    return sorted(folder.rglob(pattern) if recursive else folder.glob(pattern))

# Corpus report: text-level stats (Devanagari-aware) + tokenizer-level
# stats (token counts, packing efficiency, per-file distribution)

def text_stats(text: str) -> dict:
    """Devanagari-aware character/word/sentence stats over the cleaned corpus."""
    n_chars = len(text)
    n_chars_no_space = len(text.replace(' ', '').replace('\n', ''))
    n_lines = text.count('\n') + 1
    n_words = len(text.split())

    devanagari_chars = re.findall(r'[\u0900-\u097F]', text)
    n_devanagari_chars = len(devanagari_chars)

    akshara_pattern = re.compile(
        r'[\u0904-\u0939\u0958-\u0961][\u093E-\u094D\u0951-\u0957]*|[\u0966-\u096F]|[\u0900-\u0903]'
    )
    n_aksharas = len(akshara_pattern.findall(text))

    n_latin_chars = len(re.findall(r'[a-zA-Z]', text))
    n_digits_devanagari = len(re.findall(r'[\u0966-\u096F]', text))
    n_digits_latin = len(re.findall(r'[0-9]', text))
    n_punctuation = len(re.findall(r'[।॥.,;:!?()"\'\-]', text))

    n_sentences = len(re.findall(r'[।॥]|\.(?!\d)', text))

    words = text.split()
    unique_words = set(words)
    n_unique_words = len(unique_words)
    ttr = n_unique_words / n_words if n_words else 0

    lines = text.splitlines()
    n_empty_lines = sum(1 for l in lines if not l.strip())
    n_nonempty_lines = len(lines) - n_empty_lines

    nfc_text = unicodedata.normalize('NFC', text)
    if len(text) == len(nfc_text):
        n_chars_changed_by_nfc = sum(1 for a, b in zip(text, nfc_text) if a != b)
    else:
        n_chars_changed_by_nfc = 'length differs -- mixed normalization present'

    return dict(
        n_chars=n_chars, n_chars_no_space=n_chars_no_space, n_lines=n_lines,
        n_nonempty_lines=n_nonempty_lines, n_empty_lines=n_empty_lines,
        n_words=n_words, n_unique_words=n_unique_words, ttr=ttr,
        n_devanagari_chars=n_devanagari_chars, n_aksharas=n_aksharas,
        n_latin_chars=n_latin_chars, n_digits_devanagari=n_digits_devanagari,
        n_digits_latin=n_digits_latin, n_punctuation=n_punctuation,
        n_sentences=n_sentences, n_chars_changed_by_nfc=n_chars_changed_by_nfc,
    )

def token_stats(tokens_per_file: list[int], all_ids: list[int], tokenizer) -> dict:
    """Tokenizer-level stats: totals, per-file distribution, vocab coverage."""
    total_tokens = len(all_ids)
    n_files = len(tokens_per_file)
    avg_tokens = total_tokens / n_files if n_files else 0
    min_tokens = min(tokens_per_file) if tokens_per_file else 0
    max_tokens = max(tokens_per_file) if tokens_per_file else 0
    sorted_tf = sorted(tokens_per_file)
    median_tokens = sorted_tf[len(sorted_tf) // 2] if sorted_tf else 0

    unique_token_ids = len(set(all_ids))
    vocab_coverage = unique_token_ids / tokenizer.vocab_size if tokenizer.vocab_size else 0

    chars_per_token = None  # filled in by caller (needs raw char count)

    return dict(
        total_tokens=total_tokens, n_files=n_files, avg_tokens=avg_tokens,
        min_tokens=min_tokens, max_tokens=max_tokens, median_tokens=median_tokens,
        unique_token_ids=unique_token_ids, vocab_size=tokenizer.vocab_size,
        vocab_coverage=vocab_coverage,
    )

def print_corpus_report(txt_stats: dict, tok_stats: dict, total_chars: int, model_id: str, report_path: Path | None = None):
    lines_out = []

    def p(line=''):
        lines_out.append(line)
        print(line)

    p(f'Model tokenizer : {model_id}')
    p(f'Files tokenized : {tok_stats["n_files"]:,}')
    p(f'Total lines : {txt_stats["n_lines"]:,}')
    p(f'non-empty lines : {txt_stats["n_nonempty_lines"]:,}')
    p(f'empty lines : {txt_stats["n_empty_lines"]:,}')

    p(f'Total characters : {txt_stats["n_chars"]:,}')
    p(f'  (excl. spaces/newlines) : {txt_stats["n_chars_no_space"]:,}')
    p(f'Devanagari characters : {txt_stats["n_devanagari_chars"]:,}  '
      f'({txt_stats["n_devanagari_chars"]/txt_stats["n_chars"]*100:.1f}% of total)'
      if txt_stats["n_chars"] else 'Devanagari characters     : 0')
    p(f'Approx. akshara count : {txt_stats["n_aksharas"]:,}')
  
    p(f'Total words (whitespace) : {txt_stats["n_words"]:,}')
    p(f'Unique words : {txt_stats["n_unique_words"]:,}')
    p(f'Type-token ratio : {txt_stats["ttr"]:.4f}')
    p(f'Approx. sentences : {txt_stats["n_sentences"]:,}')
    p(f'Avg words/sentence : {txt_stats["n_words"]/txt_stats["n_sentences"]:.1f}'
      if txt_stats["n_sentences"] else 'Avg words/sentence : N/A')

    p(f'Latin characters : {txt_stats["n_latin_chars"]:,}')
    p(f'Devanagari numerals : {txt_stats["n_digits_devanagari"]:,}')
    p(f'Latin/Arabic numerals : {txt_stats["n_digits_latin"]:,}')
    p(f'Punctuation marks : {txt_stats["n_punctuation"]:,}')
    
    p(f'Chars changed by NFC norm : {txt_stats["n_chars_changed_by_nfc"]}')
   
    p('Tokenizer Stats')
    p(f'Total tokens (incl. eos) : {tok_stats["total_tokens"]:,}')
    p(f'  avg tokens / PDF : {tok_stats["avg_tokens"]:.1f}')
    p(f'  median tokens / PDF : {tok_stats["median_tokens"]:,}')
    p(f'  min tokens / PDF : {tok_stats["min_tokens"]:,}')
    p(f'  max tokens / PDF : {tok_stats["max_tokens"]:,}')
    p(f'Unique token ids used : {tok_stats["unique_token_ids"]:,}')
    p(f'Tokenizer vocab size : {tok_stats["vocab_size"]:,}')
    p(f'Vocab coverage : {tok_stats["vocab_coverage"]*100:.2f}%')
    if total_chars:
        p(f'Compression (chars/token) : {total_chars / tok_stats["total_tokens"]:.2f}')

    if report_path is not None:
        report_path.write_text('\n'.join(lines_out), encoding='utf-8')
        print(f'\nReport saved -> {report_path}')

# main: per-file tokenize, single eos per file, concatenate, split, save
def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / f'train_{MODEL_KEY}.npy'
    val_path = DATA_DIR / f'val_{MODEL_KEY}.npy'

    if train_path.exists() and val_path.exists():
        print('Tokenized splits already exist, skipping.')
        return

    files = collect_files(ACTS_DIR, PATTERN, RECURSIVE)
    if not files:
        print(f"No files matching '{PATTERN}' found in {ACTS_DIR}.")
        return
    print(f"Found {len(files)} Act files in {ACTS_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(cfg['id'], token=HF_TOKEN)
    if tokenizer.eos_token_id is None:
        raise ValueError(
            "This tokenizer has no eos_token_id. Set tokenizer.eos_token "
            "explicitly (e.g. tokenizer.eos_token = '</s>') before running."
        )
    eos_id = tokenizer.eos_token_id
    print(f"Using eos_token={tokenizer.eos_token!r} (id={eos_id})")

    all_ids: list[int] = []
    tokens_per_file: list[int] = []
    cleaned_chunks: list[str] = []   # accumulated for the text-level report
    kept, skipped = 0, 0

    # Save a cleaned copy of each file too, for inspection/debugging
    clean_dir = DATA_DIR / 'cleaned_acts'
    clean_dir.mkdir(parents=True, exist_ok=True)

    for fpath in files:
        try:
            raw = fpath.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            raw = fpath.read_text(encoding='utf-8-sig')

        cleaned = clean_nepali_legal(raw)
        if len(cleaned) < 1:
            print(f"Note: {fpath.name} empty after cleaning, skipping.")
            skipped += 1
            continue

        (clean_dir / fpath.name).write_text(cleaned, encoding='utf-8')
        cleaned_chunks.append(cleaned)

        # One tokenize call per Act, eos appended exactly once at the end
        ids = tokenizer.encode(cleaned, add_special_tokens=False)
        all_ids.extend(ids)
        all_ids.append(eos_id)
        tokens_per_file.append(len(ids) + 1)  # +1 for the eos token
        kept += 1

    print(f"Tokenized {kept} Acts ({skipped} skipped)")
    print(f"Total tokens (incl. eos boundaries): {len(all_ids):,}")

    dtype = np.uint16 if tokenizer.vocab_size < 65536 else np.uint32
    data = np.array(all_ids, dtype=dtype)

    split = int((1 - VAL_FRACTION) * len(data))
    np.save(train_path, data[:split])
    np.save(val_path, data[split:])
    print(f'Train tokens: {split:,}  |  Val tokens: {len(data) - split:,}')
    print(f'Saved -> {train_path}, {val_path}')

    # corpus report 
    full_cleaned_text = '\n\n'.join(cleaned_chunks)  # for reporting stats only
    t_stats = text_stats(full_cleaned_text)
    tk_stats = token_stats(tokens_per_file, all_ids, tokenizer)
  
    print('Corpus Report')
    print_corpus_report(
        t_stats, tk_stats,
        total_chars=t_stats['n_chars'],
        model_id=cfg['id'],
        report_path=DATA_DIR / f'corpus_report_{MODEL_KEY}.txt',
    )
  
if __name__ == "__main__":
main()
