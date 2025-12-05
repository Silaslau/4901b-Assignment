import argparse
import re
import requests
import json
from utils import  read_warc_file, read_wet_file
from datasets import load_dataset
from typing import Set, Dict
import string

def retrieve_bad_words() -> set[str]:
    """Helper function - that reads a list of bad words from a file and returns them as a set.
    Returns:
        Set[str]: A set containing lowercase bad words.
    """
    with open('./bad_word_list.txt', 'r') as file:
        records = file.read().strip().split('\n')
        bad_words = [record.lower() for record in records]
        return set(bad_words)


def html_to_text(html) -> str:
    """Converts HTML content to plain text..
    Args:
        html (bytes): HTML content as bytes.
    Returns:
        str: Plain text extracted from HTML.
    """
    # html comes as bytes; detect encoding robustly
    try:
        import chardet
        det = chardet.detect(html if isinstance(html, (bytes, bytearray)) else bytes(str(html), 'utf-8', errors='ignore'))
        encoding = det.get('encoding') or 'utf-8'
    except Exception:
        encoding = 'utf-8'

    try:
        text = html.decode(encoding, errors='ignore') if isinstance(html, (bytes, bytearray)) else str(html)
    except Exception:
        text = str(html)

    # strip HTML using BeautifulSoup; drop script/style
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(text, 'html.parser')
        for tag in soup(['script', 'style']):
            tag.decompose()
        plain = soup.get_text(separator='\n')
    except Exception:
        # fallback: naive tag removal
        import re
        plain = re.sub(r'<[^>]+>', ' ', text)
    # normalize whitespace
    lines = [ln.strip() for ln in plain.splitlines()]
    lines = [ln for ln in lines if ln]
    return '\n'.join(lines)

def replace_pii(text: str) -> str:
    """Masks personally identifiable information (PII) from text with the specified masking formats.
    Args:
        text (str): Candidate text.
    Returns:
        str: Text with PII obfuscated.
    """
    import re

    def mask_digits_keep_symbols(m: re.Match) -> str:
        s = m.group(0)
        return ''.join('X' if ch.isdigit() else ch for ch in s)

    # US Social Security Numbers: 123-45-6789 -> XXX-XX-XXXX (preserve dashes)
    ssn_pattern = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
    text = ssn_pattern.sub(lambda m: mask_digits_keep_symbols(m), text)

    # +1-prefixed 10-digit US phone numbers, allow common separators
    # Examples: +11234567890, +1 123 456 7890, +1-123-456-7890, +1.123.456.7890
    phone_pattern = re.compile(r'\+1(?:[\s\-.]?\d){10}\b')
    text = phone_pattern.sub(lambda m: mask_digits_keep_symbols(m), text)
    return text 
    

def clean_text(text: str) -> str:
    """Removes substrings identified as low-quality according to alphanumeric, whitespace and valid document checks.
    Args:
        text (str): document to process.
    Returns:
        str: cleaned document
    """
    import re
    paragraphs = text.split("\n")
    kept: list[str] = []
    for p in paragraphs:
        p_strip = p.strip()
        if not p_strip:
            continue
        # Drop paragraphs that contain >100 consecutive alnum chars without whitespace
        if re.search(r'[A-Za-z0-9]{101,}', p_strip):
            continue
        # Drop paragraphs without punctuation
        import string
        if not any(ch in string.punctuation for ch in p_strip):
            continue
        kept.append(p_strip)
    return "\n".join(kept)


def heuristic_quality_filter(text: str) -> bool:
    """Rejects documents based on the presence of bad words and punctuation.
    Args:
        text (str): document to check
    Returns:
        bool: returns True if the document passes the filters, False otherwise.
    """
    import string
    t = text or ""
    # some non-whitespace content
    if not any(not ch.isspace() for ch in t):
        return False

    # at least one punctuation
    if not any(ch in string.punctuation for ch in t):
        return False

    # 80%+ characters are alnum, punctuation, or whitespace
    total = len(t)
    if total == 0:
        return False
    allowed = sum(1 for ch in t if ch.isalnum() or ch in string.punctuation or ch.isspace())
    if allowed / total < 0.8:
        return False

    # no bad words
    bad = retrieve_bad_words()
    lower_t = t.lower()
    for bw in bad:
        if bw and bw in lower_t:
            return False
    return True 


def is_english_text(text: str) -> bool:
    """Detects if text is primarily in English based on character distribution.
    Args:
        text (str): Text to analyze
    Returns:
        bool: True if text is primarily English, False otherwise
    """
    import string
    t = text or ""
    if not t:
        return False
    # Consider only printable characters
    printable = [ch for ch in t if ch.isprintable()]
    if not printable:
        return False
    english_like = set(string.ascii_letters + string.digits + string.punctuation + string.whitespace)
    eng_count = sum(1 for ch in printable if ch in english_like)
    ratio = eng_count / len(printable)
    # require high proportion of ASCII-printable characters
    return ratio >= 0.85
    

def deduplicate_texts(texts: list[str]) -> list[str]:
    """Deduplicates text by removing duplicate sentences.
    Args:
        texts (list[str]): List of text strings to deduplicate.
    Returns:
        list[str]: Deduplicated list of texts. Implemented a simple Jaccard similarity based deduplication.
    """
    import re
    def to_tokens(s: str) -> set[str]:
        # tokenize to alnum words, lowercased
        return set(re.findall(r"\w+", (s or '').lower()))

    kept: list[str] = []
    kept_tokens: list[set[str]] = []
    jaccard_threshold = 0.9
    for s in texts:
        tokens = to_tokens(s)
        if not tokens:
            # keep empty-ish once
            if not kept:
                kept.append(s)
                kept_tokens.append(tokens)
            continue
        duplicate = False
        for kt in kept_tokens:
            if not kt and not tokens:
                duplicate = True
                break
            inter = len(tokens & kt)
            union = len(tokens | kt)
            if union == 0:
                sim = 1.0
            else:
                sim = inter / union
            if sim >= jaccard_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(s)
            kept_tokens.append(tokens)
    return kept


if __name__ == '__main__' :
    parser = argparse.ArgumentParser()
    parser.add_argument('--fname', type = str,  default = '', help = 'Specify the path for your warc file.')
    parser.add_argument('--dfname', type = str,  default = '', help = 'Specify the path where you stored topic_dataset.json')
    parser.add_argument('--num_records', type = int,  default=30, help = 'Specify the number of records you want to parse (only used for debugging with smaller sets)')
    parser.add_argument('--output', type = str,  default='cleaned_documents.txt', help = 'Output file for cleaned text documents')
    # parser.add_argument('--wet_name', type = str, default = '', help = 'Specify the path for your wet file.')
    args = parser.parse_args()

    if args.fname:
        seen = 0
        passes = 0

        with open(args.output, 'w', encoding='utf-8') as output_file:
            for url, html_text in read_warc_file(args.fname, args.num_records):
                seen += 1
                # print("Before HTML to text: ", str(html_text))
                text = html_to_text(html_text)
                # print("\n\n\nAfter HTML to text: ", text)
                cleaned_text = clean_text(text)
                # print("After cleaning: ", cleaned_text)
                cleaned_nopii_text = replace_pii(cleaned_text)
                # print("After PII removal: ", cleaned_nopii_text)
                passes_check = heuristic_quality_filter(cleaned_nopii_text)
                is_english = is_english_text(cleaned_nopii_text)
                print(url)
                print("Passes heuristic quality filter:", passes_check)
                print("Is English text:", is_english)
                if passes_check and is_english:
                    passes += 1
                    # Replace newlines with spaces to keep each document on one line
                    single_line_text = cleaned_nopii_text.replace('\n', ' ').replace('\r', ' ').strip()
                    output_file.write(single_line_text + '\n')
                    print("Saved cleaned English document to output file")
                elif passes_check and not is_english:
                    print("Document filtered out: not English")

        print(f"{passes} passed out of {seen} records processed.")
        print(f"Cleaned documents saved to: {args.output}")

    if args.dfname:
        with open(args.dfname, 'r') as f:
            raw_texts = json.load(f)
        raw_texts = [item['text'] for item in raw_texts['data']]
        deduplicated_texts = deduplicate_texts(raw_texts)
        print(f"{len(deduplicated_texts)} deduplicated out of {len(raw_texts)} records processed.")
    else:
        print("Usage: python homework.py --fname data.warc")