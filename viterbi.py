import re, math, json, random, itertools, collections
import regex as reg  # Unicode-aware regex
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
from sklearn.metrics import f1_score

import ast
from datasets import load_dataset


langs = ['spa_Latn', 'eng_Latn', 'hin_Deva', 'npi_Deva', 'arb_Arab', 'zho_Hant', 'ben_Beng', 'mar_Deva', 'tam_Taml', 'mal_Mlym', 'fra_Latn', 'nld_Latn','deu_Latn', 'grn_Latn']
# langs = ['ace_Arab', 'bam_Latn', 'dzo_Tibt', 'hin_Deva', 'khm_Khmr', 'mag_Deva', 'pap_Latn', 'sot_Latn', 'tur_Latn', 'ace_Latn', 'ban_Latn', 'ell_Grek', 'hne_Deva', 'kik_Latn', 'mai_Deva', 'pbt_Arab', 'spa_Latn', 'twi_Latn', 'acm_Arab', 'bel_Cyrl', 'eng_Latn', 'hrv_Latn', 'kin_Latn', 'mal_Mlym', 'pes_Arab', 'srd_Latn', 'tzm_Tfng', 'acq_Arab', 'bem_Latn', 'epo_Latn', 'hun_Latn', 'kir_Cyrl', 'mar_Deva', 'plt_Latn', 'srp_Cyrl', 'uig_Arab', 'aeb_Arab', 'ben_Beng', 'est_Latn', 'hye_Armn', 'kmb_Latn', 'min_Arab', 'pol_Latn', 'ssw_Latn', 'ukr_Cyrl', 'afr_Latn', 'bho_Deva', 'eus_Latn', 'ibo_Latn', 'kmr_Latn', 'min_Latn', 'por_Latn', 'sun_Latn', 'umb_Latn', 'ajp_Arab', 'bjn_Arab', 'ewe_Latn', 'ilo_Latn', 'knc_Arab', 'mkd_Cyrl', 'prs_Arab', 'swe_Latn', 'urd_Arab', 'aka_Latn', 'bjn_Latn', 'fao_Latn', 'ind_Latn', 'knc_Latn', 'mlt_Latn', 'quy_Latn', 'swh_Latn', 'uzn_Latn', 'als_Latn', 'bod_Tibt', 'fij_Latn', 'isl_Latn', 'kon_Latn', 'mni_Beng', 'ron_Latn', 'szl_Latn', 'vec_Latn', 'amh_Ethi', 'bos_Latn', 'fin_Latn', 'ita_Latn', 'kor_Hang', 'mos_Latn', 'run_Latn', 'tam_Taml', 'vie_Latn', 'apc_Arab', 'bug_Latn', 'fon_Latn', 'jav_Latn', 'lao_Laoo', 'mri_Latn', 'rus_Cyrl', 'taq_Latn', 'war_Latn', 'arb_Arab', 'bul_Cyrl', 'fra_Latn', 'jpn_Jpan', 'lij_Latn', 'mya_Mymr', 'sag_Latn', 'taq_Tfng', 'wol_Latn', 'arb_Latn', 'cat_Latn', 'fur_Latn', 'kab_Latn', 'lim_Latn', 'nld_Latn', 'san_Deva', 'tat_Cyrl', 'xho_Latn', 'ars_Arab', 'ceb_Latn', 'fuv_Latn', 'kac_Latn', 'lin_Latn', 'nno_Latn', 'sat_Olck', 'tel_Telu', 'ydd_Hebr', 'ary_Arab', 'ces_Latn', 'gaz_Latn', 'kam_Latn', 'lit_Latn', 'nob_Latn', 'scn_Latn', 'tgk_Cyrl', 'yor_Latn', 'arz_Arab', 'cjk_Latn', 'gla_Latn', 'kan_Knda', 'lmo_Latn', 'npi_Deva', 'shn_Mymr', 'tgl_Latn', 'yue_Hant', 'asm_Beng', 'ckb_Arab', 'gle_Latn', 'kas_Arab', 'ltg_Latn', 'nso_Latn', 'sin_Sinh', 'tha_Thai', 'zho_Hans', 'ast_Latn', 'crh_Latn', 'glg_Latn', 'kas_Deva', 'ltz_Latn', 'nus_Latn', 'slk_Latn', 'tir_Ethi', 'zho_Hant', 'awa_Deva', 'cym_Latn', 'grn_Latn', 'kat_Geor', 'lua_Latn', 'nya_Latn', 'slv_Latn', 'tpi_Latn', 'zsm_Latn', 'ayr_Latn', 'dan_Latn', 'guj_Gujr', 'kaz_Cyrl', 'lug_Latn', 'oci_Latn', 'smo_Latn', 'tsn_Latn', 'zul_Latn', 'azb_Arab', 'deu_Latn', 'hat_Latn', 'kbp_Latn', 'luo_Latn', 'ory_Orya', 'sna_Latn', 'tso_Latn', 'azj_Latn', 'dik_Latn', 'hau_Latn', 'kea_Latn', 'lus_Latn', 'pag_Latn', 'snd_Arab', 'tuk_Latn', 'bak_Cyrl', 'dyu_Latn', 'heb_Hebr', 'khk_Cyrl', 'lvs_Latn', 'pan_Guru', 'som_Latn', 'tum_Latn']
# langs = ['spa_Latn', 'eng_Latn']
lang_pairs =['gsm8k_araeng', 'gsm8k_chieng', 'gsm8k_hineng', 'gsm8k_spaeng','lid_chieng', 'lid_gereng', 'lid_guaspa','mmlu_beneng','mmlu_tameng','mmlu_mareng','mmlu_nepeng', 'mmlu_freeng','mmlu_duteng']
mapping_corrections = {'ara':'arb', 'pun':'oth', 'chi':'zho', 'D':'deu','E': 'eng','M':'oth','es':'spa','gn':'grn','mix':'oth','for':'oth','ne':'oth', 'nep':'npi', 'fre':'fra','dut':'nld'}

def load_flores(lang_codes: List[str]):
    ds_map = {}
    for lc in lang_codes:
        ds = load_dataset("facebook/flores", lc)
        # We'll use 'dev' split; you can also include 'devtest' to enlarge.
        df = ds["dev"].to_pandas()[["id", "sentence"]].rename(columns={"sentence": f"sentence_{lc}"})
        ds_map[lc] = df
    # Merge on id to align sentences (parallel)
    merged = None
    for i, lc in enumerate(lang_codes):
        df = ds_map[lc]
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on="id")
    return merged

flores_wide = load_flores(langs)

## Tokenization


URL_RE   = reg.compile(r'(?i)\bhttps?://\S+|www\.[\p{L}\p{N}][\S]*')
MENTION  = reg.compile(r'@\w+')
HASHTAG  = reg.compile(r'#\w+')
EMOJI_RE = reg.compile(r'[\p{Emoji}]')
PUNCT_RE = reg.compile(r'^[\p{P}\p{S}]+$')  # punctuation/symbol tokens
NUM_RE   = reg.compile(r'^[\p{N}]+$')


TOKEN_RE = reg.compile(
    r"[\p{Script=Han}]|"      # Chinese/Japanese Kanji
    r"[\p{Script=Hiragana}]|" # Japanese Hiragana
    r"[\p{Script=Katakana}]|" # Japanese Katakana
    r"[\p{Script=Hangul}]|"   # Korean Hangul
    r"[\p{L}\p{M}\p{N}]+|"    # normal word pieces (Latin, Cyrillic, Arabic, etc.)
    r"[\p{P}\p{S}]"           # punctuation & symbols
)

def simple_tokenize(text: str) -> List[str]:
    """
    Language-agnostic tokenizer that:
      - preserves word-level tokens for space-separated languages
      - splits CJK into per-character or per-script tokens
    """
    return TOKEN_RE.findall(str(text))

def is_other(tok: str) -> bool:
    if not tok: return True
    if URL_RE.search(tok): return True
    if MENTION.search(tok): return True
    if HASHTAG.search(tok): return True
    if EMOJI_RE.search(tok): return True
    if PUNCT_RE.match(tok): return True
    if NUM_RE.match(tok): return True
    return False

# Build monolingual token streams per language from FLORES columns
mono_tokens: Dict[str, List[str]] = {}
for lc in langs:
    col = f"sentence_{lc}"
    toks = []
    for sent in flores_wide[col].astype(str).tolist():
        toks.extend([t.lower() for t in simple_tokenize(sent) if not is_other(t)])
    mono_tokens[lc] = toks

## Unigrams
ALPHA = 1.0  # Laplace smoothing

# Shared vocabulary
vocab = set()
for lc in langs:
    vocab.update(mono_tokens[lc])
vocab = sorted(vocab)
V = len(vocab)

# Counts and totals
from collections import Counter
counts: Dict[str, Counter] = {lc: Counter(mono_tokens[lc]) for lc in langs}
totals: Dict[str, int] = {lc: sum(counts[lc].values()) for lc in langs}

def pw_lang(word: str, lang: str) -> float:
    # P(w|lang) with Laplace smoothing α=1 over shared V
    c = counts[lang][word]
    return (c + ALPHA) / (totals[lang] + ALPHA * V)

# Vectorized helper to get per-lang probs for a token
def p_all_langs(word: str) -> np.ndarray:
    return np.array([pw_lang(word, lc) for lc in langs], dtype=float)

def turn_string_list_to_list(string_list):
    return ast.literal_eval(string_list)

all_possible_langs = [i[:3] for i in langs]
all_possible_langs.append('oth')  # adding 'other' label
# Load the CodeMixBench main dataset
with open('results/unigram_viterbi_results.txt', 'w+') as f:
    for lp in lang_pairs:
        print(f"Processing language pair: {lp}")
        dataset_dict = load_dataset('CodeMixBench/CodeMixBench', lp)
        per_lang_acc = 0
        per_lang_f1 = 0
        for index in range(len(dataset_dict['test']['tokens'])):
            raw_sent = dataset_dict['test']['tokens'][index]
            tokens = turn_string_list_to_list(raw_sent)
            pred = [langs[int(np.argmax(p_all_langs(i)))][:3] for i in tokens]
            
            try:
                true = [i[:3] for i in turn_string_list_to_list(dataset_dict['test']['lids'][index])]
            except:
                true = [i[:3] for i in turn_string_list_to_list(dataset_dict['test']['answer'][index])]

            # Cleaning true labels to match predicted labels
            new_true = []
            for i in true:
                if i not in all_possible_langs:
                    new_true.append(mapping_corrections[i])
                else:
                    new_true.append(i)
            true = new_true
            labels_used = list(set(true) | set(pred))
            accuracy = sum([1 if v==t else 0 for v, t in zip(pred, true)]) / len(true)
            f1 = f1_score(true, pred, labels=labels_used, average='weighted')
            per_lang_acc += accuracy
            per_lang_f1 += f1
        print(f"F1 Score for {lp}: {per_lang_f1/len(dataset_dict['test']['tokens']):.4f}")
        f.write(f"F1 Score for {lp}: {per_lang_f1/len(dataset_dict['test']['tokens']):.4f}\n")
        print(f"Average token-level accuracy for {lp}: {per_lang_acc/len(dataset_dict['test']['tokens']):.4f}")


USE_CHAR_BACKOFF = True  # set True to enable char bigram fallback when all probs are (near) zero

def char_bigrams(token: str) -> List[str]:
    t = f"^{token}$"
    return [t[i:i+2] for i in range(len(t)-1)]

# Pre-compute char bigram frequencies per language (only if backoff is on)
cb_counts: Dict[str, Counter] = {}
cb_totals: Dict[str, int] = {}
cb_vocab_size = 0
if USE_CHAR_BACKOFF:
    cb_vocab = set()
    for lc in langs:
        c = Counter()
        for w in counts[lc]:
            for g in char_bigrams(w):
                c[g] += counts[lc][w]
        cb_counts[lc] = c
        cb_totals[lc] = sum(c.values())
        cb_vocab.update(c.keys())
    cb_vocab_size = max(1, len(cb_vocab))

# how flat is too flat?
UNIGRAM_FLAT_MAX = 1.2   # best_prob <= UNIGRAM_FLAT_MAX * (1/L) → “flat”
MIX_ALPHA = 0.5          # mix unigram and char models when backing off

def emission(word: str) -> np.ndarray:
    ps = p_all_langs(word)          # raw P(w|lang) from unigrams
    s = ps.sum()

    # Safety fallback: shouldn't happen with Laplace
    if s <= 0:
        return np.ones(len(langs)) / len(langs)

    uni_rel = ps / s               # relative unigram emission
    L = len(langs)
    best = uni_rel.max()
    chance = 1.0 / L

    # decide if the distribution is too flat
    too_flat = (best <= UNIGRAM_FLAT_MAX * chance)

    if not USE_CHAR_BACKOFF or not too_flat:
        # normal case: just use unigram emissions
        return uni_rel

    # ---- char bigram backoff when unigrams are too flat ----
    gs = char_bigrams(word)
    scores = []
    for lc in langs:
        tot = cb_totals.get(lc, 0)
        score = 1.0
        for g in gs:
            c = cb_counts[lc].get(g, 0)
            score *= (c + 1.0) / (tot + cb_vocab_size)
        scores.append(score)

    cb = np.array(scores, dtype=float)
    if cb.sum() == 0:
        # if char model has no signal either, fall back to the unigrams
        return uni_rel

    cb_rel = cb / cb.sum()

    # mix char and unigram distributions
    return MIX_ALPHA * uni_rel + (1.0 - MIX_ALPHA) * cb_rel

def log(x: float) -> float:
    return -1e9 if x <= 0.0 else math.log(x)


def print_transition_matrix(langs_subset, trans):
    for a in langs_subset:
        for b in langs_subset:
            print(f"P({b}|{a}) = {trans[a][b]:.4f}")
    print()


def print_emissions_for_token(token: str,
                              langs_subset,
                              all_langs,
                              lang2idx,
                              show_relative: bool = True,
                              show_unigram: bool = True):
    """
    token: word string
    langs_subset: which languages to print (debug_langs)
    all_langs: global langs list
    lang2idx: mapping lang -> index in emission vector
    """
    print(f"  Emissions for token '{token}':")
    # Relative emission used in HMM (from emission())
    rel = emission(token) if show_relative else None

    for lang in langs_subset:
        idx = lang2idx[lang]
        parts = []
        if show_unigram:
            p_uni = pw_lang(token, lang)   # smoothed P(w|lang)
            parts.append(f"P_uni({token}|{lang})={p_uni:.4e}")
        if show_relative and rel is not None:
            parts.append(f"e_{lang}({token})={rel[idx]:.4f}")
        print("   - " + "  ".join(parts))
    print()


def viterbi_decode(tokens: List[str],
                   init_priors: Dict[str, float] = None,
                   p_stay: float = 0.85,
                   debug_transitions: bool = False,
                   debug_emissions: bool = False,
                   debug_langs: List[str] = None) -> List[str]:
    L = len(langs)
    if init_priors is None:
        init_priors = {lc: 1.0 / L for lc in langs}

    # Map lang -> index (for emission vector access)
    lang2idx = {lc: i for i, lc in enumerate(langs)}

    # ----- TRANSITIONS -----
    # Interpret p_stay as a *weight* for staying,
    # and p_other = 1 - p_stay as the *weight* for each other language.
    p_other = 1.0 - p_stay

    trans = {}
    for a in langs:
        row_weights = []
        for b in langs:
            if a == b:
                w = p_stay          # raw stay weight
            else:
                w = p_other         # raw weight for each other language
            row_weights.append(w)
        row_weights = np.array(row_weights, dtype=float)
        s = row_weights.sum()
        probs = row_weights / s     # normalize so row sums to 1
        trans[a] = {b: probs[j] for j, b in enumerate(langs)}
    # ------------------------

    if debug_langs is None:
        debug_langs = langs

    if debug_transitions:
        print("==== Transition Matrix (normalized) ====")
        print_transition_matrix(debug_langs, trans)

    # Identify 'other' positions and mask them out of decoding
    is_o = [is_other(tok) for tok in tokens]
    labels = ["other" if o else None for o in is_o]

    def decode_segment(start: int, end: int):
        seg = [tokens[i].lower() for i in range(start, end)]
        T = len(seg)
        if T == 0:
            return []

        dp = np.full((T, L), -1e18, dtype=float)
        bp = np.full((T, L), -1, dtype=int)

        # --- t = 0 ---
        if debug_emissions and T > 0:
            print(f"--- token index 0: '{seg[0]}' ---")
            print_emissions_for_token(seg[0], debug_langs, langs, lang2idx)

        e0 = emission(seg[0])
        for j, lc in enumerate(langs):
            dp[0, j] = log(init_priors[lc]) + log(e0[j])

        # --- t >= 1 ---
        for t in range(1, T):
            if debug_emissions:
                print(f"--- token index {t}: '{seg[t]}' ---")
                print_emissions_for_token(seg[t], debug_langs, langs, lang2idx)

            if debug_transitions:
                print_transition_matrix(debug_langs, trans)

            et = emission(seg[t])

            for j, lc in enumerate(langs):
                trans_logs_into_j = np.array(
                    [log(trans[langs[k]][lc]) for k in range(L)]
                )
                cand = dp[t - 1] + trans_logs_into_j
                k_best = int(np.argmax(cand))
                dp[t, j] = cand[k_best] + log(et[j])
                bp[t, j] = k_best

        # backtrack
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = bp[t + 1, path[t + 1]]
        return [langs[i] for i in path]

    # Decode each non-'other' segment
    i = 0
    while i < len(tokens):
        if is_o[i]:
            i += 1
            continue
        j = i
        while j < len(tokens) and not is_o[j]:
            j += 1
        labels[i:j] = decode_segment(i, j)
        i = j

    return labels


def turn_string_list_to_list(string_list):
    return ast.literal_eval(string_list)

all_possible_langs = [i[:3] for i in langs]
all_possible_langs.append('oth')  # adding 'other' label
# Load the CodeMixBench main dataset
with open('results/viterbi_results.txt', 'w+') as f:
    for lp in lang_pairs:
        print(f"Processing language pair: {lp}")
        dataset_dict = load_dataset('CodeMixBench/CodeMixBench', lp)
        per_lang_acc = 0
        per_lang_f1 = 0
        for index in range(len(dataset_dict['test']['tokens'])):
            raw_sent = dataset_dict['test']['tokens'][index]
            tokens = turn_string_list_to_list(raw_sent)
            pred = [i[:3] for i in viterbi_decode(
                tokens=tokens,
                p_stay=0.65)]
            if 'lids' in dataset_dict['test'].column_names:
                true = [i[:3] for i in turn_string_list_to_list(dataset_dict['test']['lids'][index])]
            elif 'answer' in dataset_dict['test'].column_names:
                true = [i[:3] for i in turn_string_list_to_list(dataset_dict['test']['answer'][index])]

            # Cleaning true labels to match predicted labels
            new_true = []
            for i in true:
                if i not in all_possible_langs:
                    new_true.append(mapping_corrections[i])
                else:
                    new_true.append(i)
            true = new_true
            labels_used = list(set(true) | set(pred))
            accuracy = sum([1 if v==t else 0 for v, t in zip(pred, true)]) / len(true)
            f1 = f1_score(true, pred, labels=labels_used, average='weighted')
            per_lang_acc += accuracy
            per_lang_f1 += f1
            
        print(f"F1 Score for {lp}: {per_lang_f1/len(dataset_dict['test']['tokens']):.4f}")
        f.write(f"F1 Score for {lp}: {per_lang_f1/len(dataset_dict['test']['tokens']):.4f}\n")
        print(f"Average token-level accuracy for {lp}: {per_lang_acc/len(dataset_dict['test']['tokens']):.4f}")

from typing import List, Dict

def read_conll_sentences(
    path: str,
    token_col: int = 0,
    label_col: int = -1,
    sep: str = None,
    comment_prefix: str = "#",
) -> List[Dict[str, List[str]]]:
    """
    Read a CoNLL-style file into a list of sentences.
    Each sentence is a dict: {"tokens": [...], "labels": [...]}

    - path: path to test.conll
    - token_col: index of token column (default 0)
    - label_col: index of label column (default last)
    - sep: column separator; None = split on any whitespace
    - comment_prefix: lines starting with this are ignored
    """
    sents = []
    tokens, labels = [], []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            # sentence boundary
            if not line.strip():
                if tokens:
                    sents.append({"tokens": tokens, "labels": labels})
                    tokens, labels = [], []
                continue

            # comments
            if comment_prefix and line.startswith(comment_prefix):
                continue

            parts = line.split(sep) if sep is not None else line.split()
            if len(parts) == 0:
                continue

            tok = parts[token_col]
            lab = parts[label_col]

            tokens.append(tok)
            labels.append(lab)

    # last sentence (if file doesn't end with blank line)
    if tokens:
        sents.append({"tokens": tokens, "labels": labels})

    return sents

# Load your test set
conll_path = os.getcwd() + "/msc-code-switching/datasets/bilingual-annotated/en-es/test.conll"  # adjust if needed
test_sents = read_conll_sentences(conll_path)
unique_labels = sorted({lab for sent in test_sents for lab in sent["labels"]})
label_to_lang = {
    "lang1":  "eng_Latn",
    "lang2":  "spa_Latn"
     
    # ...
}

ignore_labels = ['ambiguous', 'mixed', 'ne', 'unk']

from sklearn.metrics import classification_report, accuracy_score

def evaluate_conll_lid(
    sents: List[Dict[str, List[str]]],
    label_to_lang: Dict[str, str],
    ignore_labels: set = None,
    viterbi_kwargs: Dict = None,
):
    if ignore_labels is None:
        ignore_labels = set()
    if viterbi_kwargs is None:
        viterbi_kwargs = {}

    gold_all = []
    pred_all = []

    for sent in sents:
        tokens = sent["tokens"]
        gold_labels = sent["labels"]

        pred_lang_seq = viterbi_decode(tokens, **viterbi_kwargs)

        # align and collect
        for tok, gold_lab, pred_lang in zip(tokens, gold_labels, pred_lang_seq):
            # skip ignored labels
            if gold_lab in ignore_labels:
                continue

            # map gold label to language code
            gold_lang = label_to_lang.get(gold_lab)
            if gold_lang is None:
                # unknown label; skip
                continue

            # if model predicts "other", treat as error for proper comparison
            if pred_lang == "other":
                # you could decide to skip these or map to a dedicated 'other' class
                pred_all.append("other")
            else:
                pred_all.append(pred_lang)

            gold_all.append(gold_lang)

    print(f"# evaluated tokens: {len(gold_all)}")
    print("Accuracy:", accuracy_score(gold_all, pred_all))
    print()
    print(classification_report(gold_all, pred_all, digits=4))

with open('results/viterbi_mult_spa_results.txt', 'w+') as f:
    import sys
    # Redirect stdout to the file
    original_stdout = sys.stdout
    sys.stdout = f
    evaluate_conll_lid(
        test_sents,
        label_to_lang=label_to_lang,
        ignore_labels=ignore_labels,
        viterbi_kwargs={
            "p_stay": 0.65
            # "debug_transitions": True,
            # "debug_emissions": True,
            # "debug_langs": ["eng_Latn", "spa_Latn"]
        }
    )
    sys.stdout = original_stdout  # restore stdout
# Identify sentences with lowest F1 (per-sentence) using the Viterbi model from cell 17

from sklearn.metrics import f1_score



def sentence_f1(true_labels, pred_labels):

    labels_used = list(set(true_labels) | set(pred_labels))

    return f1_score(true_labels, pred_labels, labels=labels_used, average="weighted")



all_possible_langs = [lc[:3] for lc in langs] + ["oth"]



worst_examples = []

for lp in lang_pairs:

    ds = load_dataset("CodeMixBench/CodeMixBench", lp)

    for idx in range(len(ds["test"]["tokens"])):

        raw_tokens = ds["test"]["tokens"][idx]

        tokens = turn_string_list_to_list(raw_tokens)



        # true labels

        if "lids" in ds["test"].column_names:

            true_raw = [i[:3] for i in turn_string_list_to_list(ds["test"]["lids"][idx])]

        else:

            true_raw = [i[:3] for i in turn_string_list_to_list(ds["test"]["answer"][idx])]
        new_true = []
        for i in true_raw:
            if i not in all_possible_langs:
                new_true.append(mapping_corrections[i])
            else:
                new_true.append(i)
        true = new_true



        # predictions from the same model setup as cell 17

        pred_full = viterbi_decode(tokens=tokens, p_stay=0.65)

        pred = [p[:3] for p in pred_full]

        if len(pred) != len(true):
            min_len = min(len(pred), len(true))
            pred = pred[:min_len]
            true = true[:min_len]


        f1 = sentence_f1(true, pred)

        worst_examples.append({

            "lang_pair": lp,

            "idx": idx,

            "f1": f1,

            "tokens": tokens,

            "pred": pred,

            "true": true,

        })



# sort ascending by F1 and show 20 lowest

worst_examples = sorted(worst_examples, key=lambda x: x["f1"])[:20]

for rank, ex in enumerate(worst_examples, 1):

    print(f"#{rank:02d} | pair={ex['lang_pair']} | idx={ex['idx']} | f1={ex['f1']:.4f}")

    print("tokens:", ex["tokens"])

    print("pred:  ", ex["pred"])

    print("true:  ", ex["true"])

    print("-")


# Choose your languages here (at least 2)
# langs = ['spa_Latn', 'eng_Latn', 'hin_Deva','npi_Deva','acm_Arab','arz_Arab','arb_Arab', 'zho_Hant', 'ben_Beng', 'mar_Deva', 'tam_Taml','mal_Mlym', 'fra_Latn', 'nld_Latn','deu_Latn', 'grn_Latn']
# langs = ['ace_Arab', 'bam_Latn', 'dzo_Tibt', 'hin_Deva', 'khm_Khmr', 'mag_Deva', 'pap_Latn', 'sot_Latn', 'tur_Latn', 'ace_Latn', 'ban_Latn', 'ell_Grek', 'hne_Deva', 'kik_Latn', 'mai_Deva', 'pbt_Arab', 'spa_Latn', 'twi_Latn', 'acm_Arab', 'bel_Cyrl', 'eng_Latn', 'hrv_Latn', 'kin_Latn', 'mal_Mlym', 'pes_Arab', 'srd_Latn', 'tzm_Tfng', 'acq_Arab', 'bem_Latn', 'epo_Latn', 'hun_Latn', 'kir_Cyrl', 'mar_Deva', 'plt_Latn', 'srp_Cyrl', 'uig_Arab', 'aeb_Arab', 'ben_Beng', 'est_Latn', 'hye_Armn', 'kmb_Latn', 'min_Arab', 'pol_Latn', 'ssw_Latn', 'ukr_Cyrl', 'afr_Latn', 'bho_Deva', 'eus_Latn', 'ibo_Latn', 'kmr_Latn', 'min_Latn', 'por_Latn', 'sun_Latn', 'umb_Latn', 'ajp_Arab', 'bjn_Arab', 'ewe_Latn', 'ilo_Latn', 'knc_Arab', 'mkd_Cyrl', 'prs_Arab', 'swe_Latn', 'urd_Arab', 'aka_Latn', 'bjn_Latn', 'fao_Latn', 'ind_Latn', 'knc_Latn', 'mlt_Latn', 'quy_Latn', 'swh_Latn', 'uzn_Latn', 'als_Latn', 'bod_Tibt', 'fij_Latn', 'isl_Latn', 'kon_Latn', 'mni_Beng', 'ron_Latn', 'szl_Latn', 'vec_Latn', 'amh_Ethi', 'bos_Latn', 'fin_Latn', 'ita_Latn', 'kor_Hang', 'mos_Latn', 'run_Latn', 'tam_Taml', 'vie_Latn', 'apc_Arab', 'bug_Latn', 'fon_Latn', 'jav_Latn', 'lao_Laoo', 'mri_Latn', 'rus_Cyrl', 'taq_Latn', 'war_Latn', 'arb_Arab', 'bul_Cyrl', 'fra_Latn', 'jpn_Jpan', 'lij_Latn', 'mya_Mymr', 'sag_Latn', 'taq_Tfng', 'wol_Latn', 'arb_Latn', 'cat_Latn', 'fur_Latn', 'kab_Latn', 'lim_Latn', 'nld_Latn', 'san_Deva', 'tat_Cyrl', 'xho_Latn', 'ars_Arab', 'ceb_Latn', 'fuv_Latn', 'kac_Latn', 'lin_Latn', 'nno_Latn', 'sat_Olck', 'tel_Telu', 'ydd_Hebr', 'ary_Arab', 'ces_Latn', 'gaz_Latn', 'kam_Latn', 'lit_Latn', 'nob_Latn', 'scn_Latn', 'tgk_Cyrl', 'yor_Latn', 'arz_Arab', 'cjk_Latn', 'gla_Latn', 'kan_Knda', 'lmo_Latn', 'npi_Deva', 'shn_Mymr', 'tgl_Latn', 'yue_Hant', 'asm_Beng', 'ckb_Arab', 'gle_Latn', 'kas_Arab', 'ltg_Latn', 'nso_Latn', 'sin_Sinh', 'tha_Thai', 'zho_Hans', 'ast_Latn', 'crh_Latn', 'glg_Latn', 'kas_Deva', 'ltz_Latn', 'nus_Latn', 'slk_Latn', 'tir_Ethi', 'zho_Hant', 'awa_Deva', 'cym_Latn', 'grn_Latn', 'kat_Geor', 'lua_Latn', 'nya_Latn', 'slv_Latn', 'tpi_Latn', 'zsm_Latn', 'ayr_Latn', 'dan_Latn', 'guj_Gujr', 'kaz_Cyrl', 'lug_Latn', 'oci_Latn', 'smo_Latn', 'tsn_Latn', 'zul_Latn', 'azb_Arab', 'deu_Latn', 'hat_Latn', 'kbp_Latn', 'luo_Latn', 'ory_Orya', 'sna_Latn', 'tso_Latn', 'azj_Latn', 'dik_Latn', 'hau_Latn', 'kea_Latn', 'lus_Latn', 'pag_Latn', 'snd_Arab', 'tuk_Latn', 'bak_Cyrl', 'dyu_Latn', 'heb_Hebr', 'khk_Cyrl', 'lvs_Latn', 'pan_Guru', 'som_Latn', 'tum_Latn']
langs = ['spa_Latn', 'eng_Latn']
lang_pairs =['gsm8k_araeng', 'gsm8k_chieng', 'gsm8k_hineng', 'gsm8k_spaeng','lid_chieng', 'lid_gereng', 'lid_guaspa','mmlu_beneng','mmlu_tameng','mmlu_mareng','mmlu_nepeng', 'mmlu_freeng','mmlu_duteng']
mapping_corrections = {'ara':'arb', 'pun':'oth', 'chi':'zho', 'D':'deu','E': 'eng','M':'oth','es':'spa','gn':'grn','mix':'oth','for':'oth','ne':'oth', 'nep':'npi', 'fre':'fra','dut':'nld'}

def load_flores(lang_codes: List[str]):
    ds_map = {}
    for lc in lang_codes:
        ds = load_dataset("facebook/flores", lc)
        # We'll use 'dev' split; you can also include 'devtest' to enlarge.
        df = ds["dev"].to_pandas()[["id", "sentence"]].rename(columns={"sentence": f"sentence_{lc}"})
        ds_map[lc] = df
    # Merge on id to align sentences (parallel)
    merged = None
    for i, lc in enumerate(lang_codes):
        df = ds_map[lc]
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on="id")
    return merged

flores_wide = load_flores(langs)
flores_wide.head()


URL_RE   = reg.compile(r'(?i)\bhttps?://\S+|www\.[\p{L}\p{N}][\S]*')
MENTION  = reg.compile(r'@\w+')
HASHTAG  = reg.compile(r'#\w+')
EMOJI_RE = reg.compile(r'[\p{Emoji}]')
PUNCT_RE = reg.compile(r'^[\p{P}\p{S}]+$')  # punctuation/symbol tokens
NUM_RE   = reg.compile(r'^[\p{N}]+$')


TOKEN_RE = reg.compile(
    r"[\p{Script=Han}]|"      # Chinese/Japanese Kanji
    r"[\p{Script=Hiragana}]|" # Japanese Hiragana
    r"[\p{Script=Katakana}]|" # Japanese Katakana
    r"[\p{Script=Hangul}]|"   # Korean Hangul
    r"[\p{L}\p{M}\p{N}]+|"    # normal word pieces (Latin, Cyrillic, Arabic, etc.)
    r"[\p{P}\p{S}]"           # punctuation & symbols
)

def simple_tokenize(text: str) -> List[str]:
    """
    Language-agnostic tokenizer that:
      - preserves word-level tokens for space-separated languages
      - splits CJK into per-character or per-script tokens
    """
    return TOKEN_RE.findall(str(text))

def is_other(tok: str) -> bool:
    if not tok: return True
    if URL_RE.search(tok): return True
    if MENTION.search(tok): return True
    if HASHTAG.search(tok): return True
    if EMOJI_RE.search(tok): return True
    if PUNCT_RE.match(tok): return True
    if NUM_RE.match(tok): return True
    return False

# Build monolingual token streams per language from FLORES columns
mono_tokens: Dict[str, List[str]] = {}
for lc in langs:
    col = f"sentence_{lc}"
    toks = []
    for sent in flores_wide[col].astype(str).tolist():
        toks.extend([t.lower() for t in simple_tokenize(sent) if not is_other(t)])
    mono_tokens[lc] = toks

# Quick sanity
{lc: len(mono_tokens[lc]) for lc in langs}


ALPHA = 1.0  # Laplace smoothing

# Shared vocabulary
vocab = set()
for lc in langs:
    vocab.update(mono_tokens[lc])
vocab = sorted(vocab)
V = len(vocab)

# Counts and totals
from collections import Counter
counts: Dict[str, Counter] = {lc: Counter(mono_tokens[lc]) for lc in langs}
totals: Dict[str, int] = {lc: sum(counts[lc].values()) for lc in langs}

def pw_lang(word: str, lang: str) -> float:
    # P(w|lang) with Laplace smoothing α=1 over shared V
    c = counts[lang][word]
    return (c + ALPHA) / (totals[lang] + ALPHA * V)

# Vectorized helper to get per-lang probs for a token
def p_all_langs(word: str) -> np.ndarray:
    return np.array([pw_lang(word, lc) for lc in langs], dtype=float)

# Quick check
w = "aowudbawpifaw[ogfhq[owjgf[oa]]]"
probs = {lc: pw_lang(w, lc) for lc in langs}


#using simple unigram probability lookup to detect language of each token in a sentence
test_sentence = "El мужфвфафа decided that today's online exercise de hoy : let's probar algo 123 !!!"
token_lang = {}
for tok in simple_tokenize(test_sentence):
    probs = p_all_langs(tok.lower())
    token_lang[tok] = langs[int(np.argmax(probs))]
token_lang
# Unigram test on test set
def turn_string_list_to_list(string_list):
    return ast.literal_eval(string_list)

all_possible_langs = [i[:3] for i in langs]
all_possible_langs.append('oth')  # adding 'other' label
from sklearn.metrics import classification_report, accuracy_score

def evaluate_conll_lid(
    sents: List[Dict[str, List[str]]],
    label_to_lang: Dict[str, str],
    ignore_labels: set = None,
    viterbi_kwargs: Dict = None,
):
    if ignore_labels is None:
        ignore_labels = set()
    if viterbi_kwargs is None:
        viterbi_kwargs = {}

    gold_all = []
    pred_all = []

    for sent in sents:
        tokens = sent["tokens"]
        gold_labels = sent["labels"]

        pred_lang_seq = viterbi_decode(tokens, **viterbi_kwargs)

        # align and collect
        for tok, gold_lab, pred_lang in zip(tokens, gold_labels, pred_lang_seq):
            # skip ignored labels
            if gold_lab in ignore_labels:
                continue

            # map gold label to language code
            gold_lang = label_to_lang.get(gold_lab)
            if gold_lang is None:
                # unknown label; skip
                continue

            # if model predicts "other", treat as error for proper comparison
            if pred_lang == "other":
                # you could decide to skip these or map to a dedicated 'other' class
                pred_all.append("other")
            else:
                pred_all.append(pred_lang)

            gold_all.append(gold_lang)

    print(f"# evaluated tokens: {len(gold_all)}")
    print("Accuracy:", accuracy_score(gold_all, pred_all))
    print()
    print(classification_report(gold_all, pred_all, digits=4))
with open('results/viterbi_spa_only_results.txt', 'w+') as f:
    import sys
    # Redirect stdout to the file
    original_stdout = sys.stdout
    sys.stdout = f
    # Example call:
    evaluate_conll_lid(
        test_sents,
        label_to_lang=label_to_lang,
        ignore_labels=ignore_labels,
        viterbi_kwargs={
            "p_stay": 0.85
            # "debug_transitions": True,
            # "debug_emissions": True,
            # "debug_langs": ["eng_Latn", "spa_Latn"]
        }
    )
    sys.stdout = original_stdout  # restore stdout