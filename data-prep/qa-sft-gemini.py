# installing prerequisities
# !pip install google-genai --break-system-packages

# Setup
import os
import glob
import json
import time
import re
from google import genai
from google.genai import types

# Config
GEMINI_API_KEY   = os.environ["GEMINI_API_KEY"]
TXT_FOLDER       = "/content/aades"
OUTPUT_PATH      = "output.json"
REJECTED_PATH    = "output.rejected.json"
MODEL             = "gemini-2.5-pro"  # strongest available; don't downgrade for legal data
PAIRS_PER_CHUNK   = 4
CHUNK_SIZE_CHARS  = 3000
CHUNK_OVERLAP     = 300
RECURSIVE         = False             # include subfolders?

client = genai.Client(api_key=GEMINI_API_KEY)

# Section-citation patterns (edit if your docs use others)
SECTION_PATTERNS = [
    r"धारा\s*[०-९0-9]+",
    r"दफा\s*[०-९0-9]+",
    r"उपधारा\s*[०-९0-9]+",
    r"खण्ड\s*[\(\uk]*[०-९0-9क-ङ]+",
]

# Schema + prompts
RESPONSE_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "instruction": types.Schema(type=types.Type.STRING),
            "input": types.Schema(type=types.Type.STRING),
            "output": types.Schema(type=types.Type.STRING),
        },
        required=["instruction", "input", "output"],
    ),
)

SYSTEM_INSTRUCTION = """तपाईं कानूनी दस्तावेजबाट तालिम डेटा तयार गर्ने प्रणाली हुनुहुन्छ। तपाईंको काम विश्लेषण होइन, extraction हो।

कडाइका साथ पालना गर्नुपर्ने नियमहरू:

1. दिइएको पाठमा नभएको कुनै पनि तथ्य, धारा नम्बर, प्रक्रिया, वा व्याख्या नबनाउनू। तपाईंलाई नेपाली कानून बारे पहिल्यै थाहा भएको जानकारी प्रयोग नगर्नू — केवल दिइएको अंशमा लेखिएको कुरा मात्र प्रयोग गर्नू।
2. यदि दिइएको अंशले प्रश्न बनाउनका लागि पर्याप्त र स्पष्ट जानकारी दिँदैन भने, त्यो विषयमा प्रश्न नबनाउनू। थोरै असल जोडी राम्रो हो, धेरै अनिश्चित जोडी भन्दा।
3. उत्तरमा धारा/दफा नम्बर उल्लेख गर्दा, त्यो नम्बर दिइएको पाठमा ठ्याक्कै त्यसै गरी लेखिएको हुनुपर्छ।
4. कुनै पनि दावी नरम नबनाउनू, अतिरिक्त आश्वासन नथप्नू, र नम्र देखिनका लागि जानकारी बढाइचढाइ नगर्नू। पाठमा जे लेखिएको छ त्यही मात्र लेख्नू — न बढी, न घटी।
5. "वकिलसँग परामर्श गर्नु महत्त्वपूर्ण छ" जस्तो सुझाव केवल तब मात्र थप्नू जब पाठले नै कुनै प्रक्रिया वा अधिकार प्रयोग गर्ने कुरा उल्लेख गर्छ — हरेक जवाफमा यान्त्रिक रूपमा नथप्नू।
6. आफ्नो शब्दमा व्याख्या गर्दा पनि अर्थ नबदलिने गरी गर्नू। अस्पष्ट भए, अस्पष्ट नै भन्नू, आफैं टुंगो नलगाउनू।

बनावट (structure) बारे — यो महत्त्वपूर्ण छ:
7. हरेक उत्तरलाई एउटै ढाँचामा (numbered list + सुझाव लाइन) नहाल्नू। पाठको प्रकृति अनुसार फरक-फरक ढाँचा प्रयोग गर्नू:
   - छोटो, सिधा तथ्यात्मक प्रश्नको लागि: सिधा एक अनुच्छेदमा जवाफ दिनू, नम्बर सूची नचाहिँदो ठाउँमा नथप्नू।
   - धेरै भाग वा शर्तहरू भएको प्रश्नको लागि मात्र: नम्बर वा बुँदा सूची प्रयोग गर्नू।
   - प्रश्नको प्रकार पनि विविध होस्: परिभाषा सोध्ने, तुलना सोध्ने, "के हुन्छ यदि..." जस्तो शर्तसहितको प्रश्न, प्रक्रिया सोध्ने — सबै एउटै ढाँचामा नबनाउनू।
8. दिइएको अंशमा कुनै ठ्याक्कै धारा/दफा नम्बर नभए पनि सोध्न लायक सामान्य प्रश्न भेटिन्छ भने, त्यस्तो प्रश्न पनि बनाउनू र उत्तरमा स्पष्ट भन्नू — जस्तै "यस अंशमा यसको ठ्याक्कै धारा नम्बर उल्लेख छैन, तर पाठ अनुसार..." यसले मोडेललाई नबनी नम्बर नखोज्ने बानी सिकाउँछ।

जवाफ दिइएको JSON schema अनुसार मात्र देऊ।"""

PROMPT_TEMPLATE = """तलको कानूनी पाठको अंशबाट ठ्याक्कै {n} वटा प्रश्न-उत्तर जोडी बनाउनुहोस् (वा यदि पाठमा पर्याप्त छुट्टाछुट्टै जानकारी छैन भने कम बनाउनुहोस्)।

पाठको अंश:
---
{chunk}
---
"""

# Helper functions
def list_txt_files(folder, recursive=False):
    pattern = "**/*.txt" if recursive else "*.txt"
    files = sorted(glob.glob(os.path.join(folder, pattern), recursive=recursive))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {folder}")
    return files

def read_text_file(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()

def chunk_text(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def extract_citations(s):
    found = set()
    for pat in SECTION_PATTERNS:
        found.update(re.findall(pat, s))
    return {re.sub(r"\s+", "", c) for c in found}

def verify_pair(pair, source_chunk):
    output = pair.get("output", "")
    cited = extract_citations(output)
    source_citations = extract_citations(source_chunk)
    missing = cited - source_citations
    if missing:
        return False, f"cites section(s) not found in source chunk: {missing}"
    if not pair.get("instruction", "").strip() or not pair.get("output", "").strip():
        return False, "empty instruction or output"
    return True, None

def generate_pairs_for_chunk(chunk, n=PAIRS_PER_CHUNK, retries=3):
    prompt = PROMPT_TEMPLATE.format(n=n, chunk=chunk)
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0,
                    top_p=0.1,
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                ),
            )
            data = json.loads(resp.text)
            if isinstance(data, list):
                return data
        except Exception as e:
            print(f"  retry {attempt+1}/{retries}: {e}")
            time.sleep(2)
    print("  failed after retries, skipping chunk")
    return []

def dedupe(pairs):
    seen = set()
    out = []
    for p in pairs:
        key = p.get("instruction", "").strip()
        if key and key not in seen:
            seen.add(key)
            out.append(p)
    return out

# Run — processes every file, prints progress
files = list_txt_files(TXT_FOLDER, recursive=RECURSIVE)
print(f"Found {len(files)} .txt files")

accepted, rejected = [], []

for fpath in files:
    fname = os.path.basename(fpath)
    text = read_text_file(fpath)
    chunks = chunk_text(text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP)
    print(f"\n{fname}: {len(text)} chars -> {len(chunks)} chunks")

    for i, chunk in enumerate(chunks):
        if len(chunk.strip()) < 200:
            continue
        print(f"  chunk {i+1}/{len(chunks)}...")
        pairs = generate_pairs_for_chunk(chunk)
        for p in pairs:
            ok, reason = verify_pair(p, chunk)
            if ok:
                p["_source_file"] = fname
                accepted.append(p)
            else:
                rejected.append({**p, "_reject_reason": reason, "_source_file": fname, "_chunk_index": i})
        time.sleep(0.5)

accepted = dedupe(accepted)
print(f"\nAccepted {len(accepted)} pairs, rejected {len(rejected)}")

# Save
clean_accepted = [
    {"instruction": p["instruction"], "input": p.get("input", ""), "output": p["output"]}
    for p in accepted
]

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(clean_accepted, f, ensure_ascii=False, indent=2)

with open(REJECTED_PATH, "w", encoding="utf-8") as f:
    json.dump(rejected, f, ensure_ascii=False, indent=2)

print(f"Saved accepted -> {OUTPUT_PATH}")
print(f"Saved rejected -> {REJECTED_PATH}")