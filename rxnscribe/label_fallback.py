"""
Layout + OCR fallback for molecule labels that the MolDetect coref decoder misses.

The decoder reliably finds [Mol] boxes on patent images but often emits no [Idt]
box for captions such as "EC0575" (single structure) or Roman numerals "XXIX"
(reaction schemes), and sometimes pairs a molecule with a wrong "label" (e.g. "HCl").

Approach:
  1. drop existing [Idt] boxes whose OCR text is clearly not a label (e.g. "HCl");
  2. OCR the whole page, keep label-like tokens (digits, 2a, EC0575, Roman numerals);
  3. match tokens to unlabelled molecules one-to-one by geometry (label below the
     molecule, horizontally aligned), cheapest pairs first;
  4. for molecules that are still unlabelled, re-read a strip under the molecule on a
     3x upscaled crop (page-wide OCR misses small captions such as XXX, IX);
  5. as a last resort attach a strong token (Roman numeral, "(Ia)") that sits just beside
     the molecule (e.g. a corner of the page);
  6. repair labels the model read truncated ("A-1-" -> "A-1-2") by re-reading the box;
  0. (first) clean the model's own labels: re-read empty/garbled ones, fix OCR slips
     (CHz -> CH2), drop junk and duplicate boxes, keep letter labels (A..H) on letter pages;
  7. keep labels in the page's dominant style, e.g. "(c22)" in a grid, even when their
     molecule was not detected (unpaired [Idt], no coref).

Label grammar: 12, 2a, EC0575, A-1-2, E-3.1, XXIX, (I), (Ia), (c22), (X-25), (S-1),
P-THDT-DBTH-FFTDZ, E-1.17"', d-4a-I. Rejected: HCl/CH3, R-groups (R2, R35O), isotopes (18F),
formula fragments (C8H17, 8H), and bare numbers on pages whose labels have another style.

Usage:
    preds = model.predict_image(img, coref=True, ocr=True)   # img = ORIGINAL image
    preds = add_missing_labels(preds, img, ocr=model.ocr_model)

`ocr` is an easyocr.Reader, or a callable(np.ndarray RGB) -> [(x1, y1, x2, y2, text), ...].
"""
import hashlib
import os
import re
import threading
import time
from collections import Counter

import numpy as np

MOL, IDT = 1, 3

# Version of the label logic in this file (OCR fallback, label grammar, clean-up). Recorded in OmniChem's export
# (`pipeline.label_detection.label_fallback`). Raise it whenever the behaviour of this file changes. It is independent of the
# RxnScribe package version on purpose: that one is part of OmniChem's results-cache key of reaction rows.
LABEL_FALLBACK_VERSION = "0.0.6"      # 0.0.6: RapidOCR rule profile (EasyOCR results unchanged); 0.0.5: drug names / codes under a molecule (below); 0.0.4: Phase 2 rules; 0.0.3: Phase 1 label rules; 0.0.2: strips under unlabelled molecules are read at 2x (was 3x), see STRIP_SCALE

# Rules added after 0.0.2 (label quality, "Phase 1"): (IA)/(III-1A)/4a-b labels, RO1-RO9 = R-groups, yields cut from labels ('6a-b 9 95-97%'),
# empty label boxes dropped (a lone 'I' is first read with the recognizer alone), numbered series repaired (CPS -> CP5, never to a label already
# on the image; one gap in the series is filled). LABEL_PHASE1=off (or set_phase1(False)) restores the 0.0.2 behaviour,
# for A/B comparisons.
PHASE1 = True


def set_phase1(on):
    global PHASE1
    PHASE1 = str(on).strip().lower() not in ('off', '0', 'false', 'no', '') if not isinstance(on, bool) else on


set_phase1(os.getenv("LABEL_PHASE1", "on"))

# Phase 2 (false positives on text pages, charts and fragment lists): a fallback label that is much smaller than the text of the page is a
# subscript / atom index / axis tick, not a caption ('2', '72', '1S' next to a structure); a bare '0' is no label; a model 'label' that is an
# English function word ('and', 'In') is prose; an [Idt] box of an image without any molecule box labels nothing.
# LABEL_PHASE2=off restores 0.0.3.
PHASE2 = True
SMALL_LABEL_REL = 0.65         # label height / median height of the page words (>= 3 characters); Roman numerals are exempt
_STOPWORDS = {'and', 'in', 'the', 'or', 'of', 'to', 'with', 'for', 'from', 'is', 'as', 'at', 'by', 'on', 'an', 'are', 'was', 'were', 'be', 'it'}


# 'Ar12', 'K19', 'Q2', 'RK3': letters + a number found by the fallback are mostly substituent / atom text of a structure; trusted only when the
# page has such a series of labels (CP1..CP18, BD1..BD12: the page style, see `dominant`).
SHORT_ALNUM_RE = re.compile(r'^[A-Za-z]{1,3}\d{1,3}[a-z]?$')
PANEL_RE = re.compile(r'^[A-Za-z]\)$')       # 'A)', 'B)': panel letters of a figure, never a compound label


# Phase 3: drug names and codes as labels ('Takinib', 'Hesperadin', 'A-443654', 'Go 6983'). Never accepted as ordinary label text (a word is far too common);
# accepted only for a molecule that still has no label, when the text is the only thing on its line, sits directly under the molecule and is
# centred on it. LABEL_NAMES=off restores 0.0.4.
NAMES = True
NAME_WORD_RE = re.compile(r'^[A-Z][a-z]{3,19}$')                        # Takinib, Hesperadin, Staurosporine
NAME_CODE_RE = re.compile(r'^[A-Z][A-Za-z]?[- ]?\d{3,7}[a-z]?$')        # A-443654, Go 6983, BI-2536
NAME_STOPWORDS = {'scheme', 'figure', 'table', 'example', 'examples', 'formula', 'compound', 'compounds', 'structure', 'structures', 'general',
                  'reaction', 'step', 'procedure', 'method', 'results', 'product', 'products', 'yield', 'solvent', 'reagent', 'reagents', 'conditions',
                  'synthesis', 'preparation', 'embodiment', 'embodiments', 'wherein', 'where', 'comparative', 'intermediate', 'inhibitor', 'inhibitors',
                  'formulation', 'treatment', 'control', 'vehicle', 'substrate', 'catalyst', 'ligand', 'target', 'protein', 'sequence', 'optional',
                  'preferred', 'alternatively', 'such', 'these', 'those', 'which', 'when', 'then', 'thus', 'here', 'there', 'with', 'from', 'into'}
NAME_CENTRE = 0.12             # |centre of the name - centre of the molecule| <= this x the molecule width
NAME_DROP_ABOVE = 0.5          # the name may start this x its own height above the bottom edge of the molecule box (boxes overlap a little)
NAME_MAX_BELOW = 0.35          # ... and at most this x the molecule height below it


def set_names(on):
    global NAMES
    NAMES = str(on).strip().lower() not in ('off', '0', 'false', 'no', '') if not isinstance(on, bool) else on


set_names(os.getenv("LABEL_NAMES", "on"))


def set_phase2(on):
    global PHASE2
    PHASE2 = str(on).strip().lower() not in ('off', '0', 'false', 'no', '') if not isinstance(on, bool) else on


set_phase2(os.getenv("LABEL_PHASE2", "on"))

# 030, 2a, 5-b, EC0575, CPD-12, "Compound 5"
LABEL_RE = re.compile(r'^(?:(?:compound|cpd\.?|example|ex\.?)\s*)?'
                      r'(?:[A-Za-z]{1,4}-?\d{1,5}(?:[-.]\d{1,3})*[A-Za-z]?|\d{1,5}[A-Za-z]?)(?:\(\w+\))?$', re.I)
# (I), (Ia), (IV), (12), (2a): parenthesised labels
PAREN_RE = re.compile(r'^\((?:[IVXLC]{1,6}|\d{1,3})[a-z]?\)$')
# (c22), (C5), (X-25), (S-1), (AB-3a): letter prefix + number in parentheses (dense grids of structures)
PAREN_ALNUM_RE = re.compile(r'^\([A-Za-z]{1,3}-?\d{1,3}[a-z]?\)$')
# (IA), (IIIB), (IVA), (III-1A), (II-2): Roman numeral + capital letter and/or -number (formula families in patents)
PAREN_ROMAN_RE = re.compile(r'^\(([IVX]{1,5})([A-H]?)(?:-(\d{1,3})([A-Za-z]?))?\)$')
# 4a-b, 12a-c: a range of compounds under one structure
RANGE_RE = re.compile(r'^\d{1,3}[a-z]-[a-z]$')
# P-THDT-DBTH-FFTDZ, DMO-DPP-DB: hyphenated acronym names (polymers, building blocks)
ACRONYM_RE = re.compile(r'^[A-Z]{1,6}(?:-[A-Z]{1,6}){1,5}$')
# E-1.17, E-1.17', E-1.17"' : label + primes
PRIME_RE = re.compile(r'^([^\'"]+)([\'"]{1,3})$')
# d-4a-I, ent-5-I, A-1-2: prefix-number-suffix
STEREO_RE = re.compile(r'^[A-Za-z]{1,4}-\d{1,3}[a-z]{0,2}(?:-(?:\d{1,3}|[IVX]{1,4}))+$')
# valid Roman numerals, case-sensitive (so "Cl" is not "CI")
ROMAN_RE = re.compile(r'^(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$')
# chemical annotation, not a label: CH3, NH2, HCl, H3C, OH ...
ATOM_RE = re.compile(r'^(?:(?:Cl|Br|[CHNOSPFI])\d*)+$')
# substituent placeholders inside structures: R, R1, R2, Ra, R35O ... (not compound labels); R01-R10 read as RO1 (letter O)
RGROUP_RE = re.compile(r'^R(?:\d*[A-Za-z]?|[Oo]\d{1,2})$')
_RGROUP_RE_0_0_2 = re.compile(r'^R\d*[A-Za-z]?$')
# radiolabels written next to atoms: 18F, 11C, 125I, 99mTc ...
ISOTOPE_RE = re.compile(r'^(?:18F|11C|13C|14C|15N|17O|18O|2H|3H|32P|35S|123I|124I|125I|131I|64Cu|68Ga|89Zr|99mTc|177Lu)$')
# formula fragments read from structures: C8H17 (OCR: CsH17, CgH17), 8H, 17H
FORMULA_RE = re.compile(r'^(?:C\w{0,2}H\d+|\d{1,2}H)$')
# OCR confusions inside a digit position
_DIGIT_FIX = str.maketrans({'l': '1', 'I': '1', '|': '1', 'o': '0', 'O': '0', 'S': '5'})


def _fix_paren(t):
    """'(cl7)' -> '(c17)', '(clo)' -> '(c10)', '(CS)' -> '(C5)', '(c8_' -> '(c8)'.
    Returns (text, weak); weak = the number contains no real digit (e.g. '(CS)'), so only trust it in context."""
    m = re.fullmatch(r'\(([A-Za-z]{1,3}-?)([0-9lIoOS|]{1,4})([a-z]?)[)_\]]?', t)
    if not m or PAREN_RE.match(t):
        return t, False
    prefix, num, suf = m.groups()
    # the prefix may have swallowed a confusable digit: '(cl7)' = c + l7
    while len(prefix.rstrip('-')) > 1 and prefix[-1] in 'lIoOS|':
        num, prefix = prefix[-1] + num, prefix[:-1]
    fixed = num.translate(_DIGIT_FIX)
    if not fixed.isdigit():
        return t, False
    return f'({prefix}{fixed}{suf})', not re.search(r'\d', num)


def normalize(text):
    t = text.strip().strip(',:;').replace('’', "'").replace('”', '"').replace('″', '"')
    # OCR often reads the last I of a Roman numeral as l / | / 1
    if re.fullmatch(r'[IVXl|1]+', t) and re.search('[VX]', t):
        t = re.sub(r'[l|1]', 'I', t)
    elif re.fullmatch(r'[Il|]{2,}', t):          # "Il", "lI", "||" -> "II" (digits like "11" stay)
        t = 'I' * len(t)
    if t.startswith('('):
        fixed, weak = _fix_paren(t)
        if not weak:
            t = fixed
    t = re.sub(r'-\|$', '-I', t)                  # 'd-4a-|' -> 'd-4a-I'
    return t


def _is_core_label(t):
    if PHASE2 and t == '0':
        return False
    if ROMAN_RE.match(t):
        return len(t) >= 2 or t in ('I', 'V', 'X')
    if ATOM_RE.match(t) and (re.search(r'[H\d]', t)):
        return False
    if (RGROUP_RE if PHASE1 else _RGROUP_RE_0_0_2).match(t) or ISOTOPE_RE.match(t) or FORMULA_RE.match(t):
        return False
    if ACRONYM_RE.match(t):
        return len(t) >= 6 and not ATOM_RE.match(t.replace('-', ''))
    if PAREN_RE.match(t):                         # (I), (Ia), (12): the Roman part must be a real numeral, not '(Cl)'
        inner = t[1:-1].rstrip('abcdefghijklmnopqrstuvwxyz')
        return inner.isdigit() or (bool(ROMAN_RE.match(inner)) and (len(inner) >= 2 or inner in 'IVX'))
    m = PAREN_ROMAN_RE.match(t) if PHASE1 else None   # (IA), (IIIB), (III-1A): a real Roman numeral + a letter or a number
    if m and ROMAN_RE.match(m.group(1)) and (m.group(2) or m.group(3)):
        return True
    return bool(LABEL_RE.match(t) or PAREN_ALNUM_RE.match(t) or STEREO_RE.match(t) or (PHASE1 and RANGE_RE.match(t)))


def is_label(text):
    t = normalize(text)
    if not t or len(t) > 24:
        return False
    m = PRIME_RE.match(t)                         # E-1.17"' : judge the part before the primes
    if m:
        return _is_core_label(m.group(1))
    return _is_core_label(t)


def signature(text):
    """Label style on a page: digits collapsed and primes dropped, '(c22)' -> '(C9)', "E-1.17'" -> 'E-9.9', 'XXIV' -> 'ROMAN'."""
    t = normalize(text).rstrip('\'"')
    if ROMAN_RE.match(t):
        return 'ROMAN'
    if t.startswith('(') and t.endswith(')') and ROMAN_RE.match(t[1:-1].rstrip('abcdefghijklmnopqrstuvwxyz') or '-'):
        return '(ROMAN)'
    m = PAREN_ROMAN_RE.match(t) if PHASE1 else None
    if m and ROMAN_RE.match(m.group(1)):          # (IA), (IIIB) -> '(ROMANA)'; (III-1A) -> '(ROMAN-9A)'
        return '(ROMAN' + ('A' if m.group(2) else '') + ('-9' if m.group(3) else '') + ('A' if m.group(4) else '') + ')'
    return re.sub(r'\d+', '9', t).upper()


# yields / amounts / substituent notes the model reads together with the label: '6a-b 9 95-97%', '2, 50%', '7a R1: 3-Nitrobenzyl'
_ANNOT_RE = re.compile(r'%|:')


def strip_annotations(text):
    """'6a-b 9 95-97%' -> '6a-b', '2, 50%' -> '2', '80% 3' -> '3', '7a RI: 3-Nitrobenzyl 7b R1: 4-Nitrophenyl' -> '7a'.
    Only for texts with a yield (%) or a colon that are not a label as a whole; keeps the first label-like word. Else unchanged."""
    t = text.strip()
    if not PHASE1 or not t or not _ANNOT_RE.search(t) or is_label(t) or re.fullmatch(r'\(R\s*=.*\)', t):
        return text
    words = [w.strip(',;:') for w in re.split(r'[\s,;]+', t)]
    words = [w for w in words if w and '%' not in w]
    for w in words:
        if is_label(w):
            return w
    return text


def is_strong(text):
    """Unambiguous label: Roman numeral, (I)/(Ia), or letters+digits. Plain numbers ("80") are not strong."""
    t = normalize(text)
    return is_label(t) and not re.fullmatch(r'\d+', t)


def is_junk(text):
    """Clearly NOT a label: empty, or a chemical annotation such as HCl, CH3, NH2 (OCR may read HCl as HCI).
    Deliberately narrow: unusual but valid labels (A, 3aa, A-1-1, E3.1, (IV)) must never be dropped."""
    t = normalize(text)
    return not t or bool(ATOM_RE.match(t) and 'H' in t)


# ---- reading a box that is already known ------------------------------------------------------------------------------------
# EasyOCR's readtext() first FINDS the text (the CRAFT detector, the slow part) and then reads it. When the box is already known - a label box the
# model found, a label we re-read - only the reader is needed: Reader.recognize(img, horizontal_list=[the whole crop]). Off by default;
# LABEL_RECOGNIZE_ONLY=on (or set_recognize_known_boxes(True)) switches it on for the label-box text, the re-reads and the repairs.
_MODES = {"on": {"labelbox", "reread", "repair"}, "reread": {"reread", "repair"}, "labelbox": {"labelbox"}}
RECOGNIZE_KNOWN_BOXES = set()      # which reads skip the detector: any of 'labelbox' (text of the model's label boxes), 'reread', 'repair'
KNOWN_BOX_MARGIN = 10          # white pixels around a known box (the whole-crop and strip passes use 40-60: they need room for the detector)


def set_recognize_known_boxes(mode):
    """mode: 'off' | False | 'on' | True (label boxes + re-reads + repairs) | 'reread' (re-reads + repairs only) | 'labelbox' (label-box text only)."""
    global RECOGNIZE_KNOWN_BOXES
    mode = 'on' if mode is True else ('off' if mode in (False, None) else str(mode).strip().lower())
    mode = 'on' if mode in ('1', 'true', 'yes') else mode
    if mode not in _MODES and mode not in ('off', '0', 'false', 'no', ''):
        raise ValueError(f"LABEL_RECOGNIZE_ONLY={mode!r}: expected off, on, reread or labelbox")
    RECOGNIZE_KNOWN_BOXES = set(_MODES.get(mode, ()))


set_recognize_known_boxes(os.getenv("LABEL_RECOGNIZE_ONLY", "off"))


def known_boxes_enabled(ocr, kind='labelbox'):
    return kind in RECOGNIZE_KNOWN_BOXES and hasattr(ocr, 'recognize')


def read_known_box(ocr, arr, min_conf=0.0, kind='crop', margin=KNOWN_BOX_MARGIN):
    """
    The text of an image that IS one text box (no detector). arr: HxWx3 (or HxW) uint8. -> [(0, 0, W, H, text)] in the pixels of `arr`
    (the text found, or [] when below min_conf / empty).
    """
    arr = np.asarray(arr)
    if margin:
        pad = ((margin, margin), (margin, margin)) + ((0, 0),) * (arr.ndim - 2)
        arr = np.pad(arr, pad, constant_values=255)
    h, w = arr.shape[:2]
    t0, w0 = time.perf_counter(), _lock_waited()
    try:
        out = ocr.recognize(arr, horizontal_list=[[0, w, 0, h]], free_list=[])
    finally:
        _count(kind, _ocr_seconds(t0, w0))
    return [(0, 0, w - 2 * margin, h - 2 * margin, text) for _, text, conf in out if conf >= min_conf and text.strip()]


# ---- cheaper whole-crop OCR and strips (Phase 2) -----------------------------------------------------------
# PAGE_CANVAS: EasyOCR's detector works on the image enlarged/shrunk so that its longest side is at most `canvas_size` (default 2560); the
#   cost grows with the pixels. LABEL_PAGE_CANVAS=1600 caps the whole-crop pass at 1600 px. Strips and re-reads are not affected.
# STRIP_SCALE: the strips under unlabelled molecules are enlarged before OCR (small captions). Default 2x: half the strip detector time of the
#   old 3x (4/9 of the pixels) and the same F1 on the 115 ground-truth images (0.948 vs 0.947); LABEL_STRIP_SCALE=3 restores the old setting. (Stacking all strips of a crop into one detector call was tried: slower, since the
#   detector's cost follows the pixels, not the number of calls, and the padding adds pixels.)
PAGE_CANVAS = None
STRIP_SCALE = 2


def set_page_canvas(size):
    """None / 0 / 'off' -> EasyOCR's default; an int (e.g. 1600) -> cap of the whole-crop pass."""
    global PAGE_CANVAS
    size = None if size in (None, '', 0, '0') or str(size).strip().lower() in ('off', 'none') else int(size)
    if size is not None and size < 320:
        raise ValueError(f"LABEL_PAGE_CANVAS={size}: too small (use e.g. 1280-2560, or off)")
    PAGE_CANVAS = size


def set_strip_scale(scale):
    global STRIP_SCALE
    scale = int(scale or 2)
    if scale not in (2, 3):
        raise ValueError(f"LABEL_STRIP_SCALE={scale}: expected 2 or 3")
    STRIP_SCALE = scale


set_page_canvas(os.getenv("LABEL_PAGE_CANVAS", "off"))
set_strip_scale(os.getenv("LABEL_STRIP_SCALE", "2"))


# ---- rule profile per OCR engine ------------------------------------------------------------------------------------------------------
# The rules of this file were tuned on EasyOCR's mistakes. RapidOCR (PP-OCR, rxnscribe/ocr_engines.py) makes other ones, so a few rules
# differ for it (see RAPID below). The profile follows the reader that is passed in (its `ocr_engine` attribute; wrappers such as
# CachedOCR pass it through): EasyOCR results are unchanged. set_ocr_rules('easyocr' | 'rapidocr') forces one (A/B tests).
_RULES_OVERRIDE = None


def set_ocr_rules(engine):
    """None / 'auto' -> the profile of the reader passed in; 'easyocr' / 'rapidocr' -> that profile for every reader."""
    global _RULES_OVERRIDE
    engine = None if engine in (None, '', 'auto') else str(engine).strip().lower()
    if engine not in (None, 'easyocr', 'rapidocr'):
        raise ValueError(f"OCR rules {engine!r}: expected auto, easyocr or rapidocr")
    _RULES_OVERRIDE = engine


def ocr_engine_of(ocr):
    """'rapidocr' or 'easyocr': the rule profile for this reader."""
    if _RULES_OVERRIDE:
        return _RULES_OVERRIDE
    return getattr(ocr, 'ocr_engine', None) or 'easyocr' if ocr is not None else 'easyocr'


def _rapid(ocr):
    return ocr_engine_of(ocr) == 'rapidocr'


# RapidOCR profile (tuned on notebooks/Coref ground truth, run_8):
# - confidence: PP-OCR's recognizer always returns a text, also for a bond end or a speck, with a low score (0.15-0.45), and reads
#   atom / numbering text at 0.5-0.75; real captions score 0.85-1.0. Its minimum confidence per kind of read is therefore higher than
#   EasyOCR's (whose defaults are the `min_conf` arguments below). LABEL_RAPID_MIN_CONF="page=0.7,strip=0.7" overrides single values.
# - junk it produces that EasyOCR does not: punctuation only ('.', ')'), chlorine read as 'CI', iodine isotopes read with a 1 ('1231' =
#   123I), aryl placeholders (Ar5, Ar15: substituents, never compound labels).
# - Roman numerals in parentheses read with ones ('(1)', '(11)', '(1I1)'): repaired per image (see _fix_roman_ones).
RAPID_MIN_CONF = {'page': 0.7, 'strip': 0.8, 'reread': 0.6, 'repair': 0.5, 'glyph': 0.5}   # run_8 sweep: F1 0.842 -> 0.917
_RAPID_JUNK_RE = re.compile(r'^(?:C[Il1|]|(?:123|124|125|131)[Il1|]|Ar\d{0,3}[a-z]?)$')


def set_rapid_min_conf(spec):
    """'page=0.7,strip=0.6' -> RAPID_MIN_CONF updated for those kinds."""
    for part in filter(None, (p.strip() for p in str(spec or '').split(','))):
        kind, _, value = part.partition('=')
        if kind.strip() not in RAPID_MIN_CONF:
            raise ValueError(f"LABEL_RAPID_MIN_CONF: unknown kind {kind!r} (expected {', '.join(RAPID_MIN_CONF)})")
        RAPID_MIN_CONF[kind.strip()] = float(value)


set_rapid_min_conf(os.getenv("LABEL_RAPID_MIN_CONF", ""))


def _min_conf(ocr, kind, default):
    """The minimum OCR confidence of a read of this kind: the caller's default for EasyOCR, RAPID_MIN_CONF for RapidOCR."""
    return max(default, RAPID_MIN_CONF.get(kind, default)) if _rapid(ocr) else default


def _engine_junk(ocr, text):
    """Junk that only RapidOCR produces (see above); always False for EasyOCR."""
    if not _rapid(ocr):
        return False
    t = normalize(text)
    return not re.search(r'[0-9A-Za-z]', t) or bool(_RAPID_JUNK_RE.match(t))


def _engine_fix(ocr, text):
    """RapidOCR's slips in R-group captions: a subscript 3 read as s ('CHs' -> 'CH3'), chlorine read with a one ('(R = C1)' -> 'Cl')."""
    if not _rapid(ocr) or not text:
        return text
    t = re.sub(r'(?<=CH)s(?=[\s)_,]|$)', '3', text)
    if re.match(r'^\(R\s*=', t):
        t = re.sub(r'(?<=[=\s(-])C1(?=[\s)_,]|$)', 'Cl', t)
    return t


_ROMAN_ONES_RE = re.compile(r'^\(([1Il|]{1,4}|[1il|]{1,4})\)([\'"]*)$')


def _fix_roman_ones(bboxes):
    """RapidOCR reads the I of a serif Roman numeral as 1: '(1)', '(11)', '(1I1)'. On one image, such labels are Roman numerals when one of
    them already has an I (or l, |), or when there are at least two of them and no other number in parentheses ('(1)' and '(11)' without
    '(2)'...'(10)' is a Roman series). Returns the number of labels changed."""
    items = [(i, _ROMAN_ONES_RE.match(b['text'][0])) for i, b in enumerate(bboxes)
             if b['category_id'] == IDT and b.get('text') and len(b['text']) == 1]
    items = [(i, m) for i, m in items if m]
    if not items:
        return 0
    others = [b for b in bboxes if b['category_id'] == IDT and b.get('text') and re.fullmatch(r'\(\d{1,3}[a-z]?\)', ' '.join(b['text']))
              and not _ROMAN_ONES_RE.match(' '.join(b['text']))]
    roman = any(re.search(r'[Iil|]', m.group(1)) for _, m in items) or (len(items) >= 2 and not others)
    if not roman:
        return 0
    n = 0
    for i, m in items:
        one = 'i' if 'i' in m.group(1) else 'I'                 # '(i1i)' -> '(iii)', '(1I1)' -> '(III)'
        new = '(' + one * len(m.group(1)) + ')' + m.group(2)
        if new != bboxes[i]['text'][0]:
            bboxes[i]['text'] = [new]
            bboxes[i]['roman_fixed'] = True
            n += 1
    return n


# ---- timing of the OCR calls, per kind (page | strip | reread | repair | crop), for the current thread -------------------------------
_stats = threading.local()


def ocr_stats_reset():
    _stats.data = {}
    _stats.lock_wait = 0.0


def _lock_waited():
    """Seconds this thread has waited for a CachedOCR lock since ocr_stats_reset() (subtracted from the OCR timings: they show OCR work)."""
    return getattr(_stats, 'lock_wait', 0.0)


def _ocr_seconds(t0, waited0):
    """OCR time of a call started at perf_counter() t0, without the time it waited for the reader's lock."""
    return time.perf_counter() - t0 - (_lock_waited() - waited0)


def ocr_stats():
    """{kind: {'calls': n, 'seconds': s}} of the OCR calls made by this thread since ocr_stats_reset()."""
    return {k: {'calls': v[0], 'seconds': round(v[1], 3)} for k, v in getattr(_stats, 'data', {}).items()}


def _count(kind, seconds):
    d = getattr(_stats, 'data', None)
    if d is None:
        d = _stats.data = {}
    rec = d.setdefault(kind, [0, 0.0])
    rec[0] += 1
    rec[1] += seconds


class CachedOCR:
    """
    Wraps an easyocr.Reader for ONE image: identical OCR calls (same pixels, same arguments) are answered from memory.
    The label pass reads the same page / strip / label crop more than once when a crop is processed in several passes
    (its segments, its single structure, a reaction). Same answers as without the cache, only faster. Not shared between threads.

    lock: a lock shared by all threads that use the same reader. It is held only while the reader itself runs, so another thread can
    use the reader while this one does the label logic between its OCR calls. lock_wait: seconds this object waited for it.
    """

    def __init__(self, ocr, lock=None):
        self._ocr = ocr
        self._lock = lock
        self._cache = {}
        self.hits = 0
        self.misses = 0
        self.lock_wait = 0.0

    def _run(self, fn, arr, args, kwargs):
        if self._lock is None:
            return fn(arr, *args, **kwargs)
        t = time.perf_counter()
        with self._lock:
            waited = time.perf_counter() - t
            self.lock_wait += waited
            _stats.lock_wait = _lock_waited() + waited
            return fn(arr, *args, **kwargs)

    def readtext(self, arr, *args, **kwargs):
        a = np.ascontiguousarray(arr)
        key = (hashlib.blake2b(a.tobytes(), digest_size=16).digest(), a.shape, str(a.dtype), args, tuple(sorted(kwargs.items())))
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        self._cache[key] = out = self._run(self._ocr.readtext, arr, args, kwargs)
        return out

    def recognize(self, arr, *args, **kwargs):
        a = np.ascontiguousarray(arr)
        key = ('recognize', hashlib.blake2b(a.tobytes(), digest_size=16).digest(), a.shape, str(a.dtype), repr(args), repr(sorted(kwargs.items())))
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        self._cache[key] = out = self._run(self._ocr.recognize, arr, args, kwargs)
        return out

    def __getattr__(self, name):                       # anything else (device, ...) goes to the reader
        return getattr(self._ocr, name)


def _read(ocr, arr, min_conf, kind='crop', **readtext_kwargs):
    """-> [(x1, y1, x2, y2, text)] in the pixel coordinates of `arr`. readtext_kwargs: extra easyocr.readtext arguments (canvas_size)."""
    t0, w0 = time.perf_counter(), _lock_waited()
    try:
        if hasattr(ocr, 'readtext'):                   # easyocr.Reader
            words = []
            for poly, text, conf in ocr.readtext(arr, detail=1, paragraph=False, **readtext_kwargs):
                if conf < min_conf:
                    continue
                xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                words.append((min(xs), min(ys), max(xs), max(ys), text))
            return words
        return list(ocr(arr))
    finally:
        _count(kind, _ocr_seconds(t0, w0))


def _page_words(ocr, rgb, min_conf=0.2, margin=40):
    """-> list of (x1, y1, x2, y2, text) in original-image pixels.
    A white margin is added first: captions touching the scan edge are otherwise missed."""
    padded = np.pad(rgb, ((margin, margin), (margin, margin), (0, 0)), constant_values=255)
    min_conf = _min_conf(ocr, 'page', min_conf)
    return [(x1 - margin, y1 - margin, x2 - margin, y2 - margin, t)
            for x1, y1, x2, y2, t in _read(ocr, padded, min_conf, 'page', **({'canvas_size': PAGE_CANVAS} if PAGE_CANVAS else {}))]


def _crop_words(ocr, rgb, box, scale=3, margin=60, min_conf=0.5, kind='crop', known=False, **readtext_kwargs):
    """OCR of an upscaled crop of `box` (x1, y1, x2, y2 in px); words in original-image pixels.
    known=True: `box` is already a text box (a label being re-read), so with LABEL_RECOGNIZE_ONLY the detector is skipped: the crop is read as
    one line, the word box is the crop itself."""
    from PIL import Image
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return []
    min_conf = _min_conf(ocr, kind, min_conf)
    crop = Image.fromarray(rgb[y1:y2, x1:x2]).resize(((x2 - x1) * scale, (y2 - y1) * scale), Image.LANCZOS)
    if known and known_boxes_enabled(ocr, kind) and not readtext_kwargs:
        return [(x1, y1, x2, y2, t) for _, _, _, _, t in read_known_box(ocr, np.asarray(crop), min_conf, kind)]
    arr = np.pad(np.asarray(crop), ((margin, margin), (margin, margin), (0, 0)), constant_values=255)
    return [(x1 + (a - margin) / scale, y1 + (b - margin) / scale, x1 + (c - margin) / scale, y1 + (d - margin) / scale, t)
            for a, b, c, d, t in _read(ocr, arr, min_conf, kind, **readtext_kwargs)]


def _repair_truncated(ocr, rgb, text, box):
    """Model read "A-1-" for a box that says "A-1-2": re-read the box upscaled, accept a longer reading that extends it."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    for pad, scale in ((0.0, 3), (0.0, 2), (0.15, 3)):
        for _, _, _, _, t in _crop_words(ocr, rgb, (x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h),
                                         scale=scale, min_conf=0.3, kind='repair', known=True):
            t = normalize(t)
            if len(t) > len(text) and t.startswith(text) and is_label(t):
                return t
    return text


SINGLE_LETTER_RE = re.compile(r'^[A-Z]$')


def fix_text(text, letter_page=False):
    """Common OCR slips in labels and R-group captions:
    '(R= ~0-CH;' -> '(R= -O-CH3)', 'CHz' -> 'CH2', 'NOz' -> 'NO2', 'AczO' -> 'Ac2O', 'Il-13' -> 'II-13',
    and '0' -> 'O' on pages whose labels are single letters."""
    t = re.sub(r'\s+', ' ', text.strip())
    t = t.replace('~', '-')
    t = re.sub(r'(?<=C[HF])[;:](?=[\s)_,]|$)', '3', t)          # CH; CF; -> CH3 CF3
    t = re.sub(r'(?<=CH)y(?=[\s)_,]|$)', '3', t)                # CHy -> CH3
    t = re.sub(r'(?<=CH)z(?=[\s)_,]|$)', '3', t)                # terminal CHz -> CH3 (a methyl end group)
    t = re.sub(r'(?<=[CHNO])z(?=[\s)_,\-]|$)', '2', t)          # CHz- (chain) NOz -> CH2 NO2
    t = re.sub(r'(?<=Ac)z(?=O)', '2', t)                        # AczO -> Ac2O
    t = re.sub(r'(?<=[(=\s-])0(?=-)', 'O', t)                   # -0-CH3 -> -O-CH3
    t = t.rstrip('_;:, ')
    if t.startswith('(') and t.count('(') > t.count(')'):
        t += ')'
    t = re.sub(r'^I[lL](?=-\d)', 'II', t)                       # Il-13 / IL-13 -> II-13
    if letter_page and t == '0':
        t = 'O'
    return t


def _quality(t, letter_page=False):
    """How much a text looks like a finished label: 0 (empty/garbled) .. 5 (well-formed label)."""
    if not t:
        return 0
    s = 0
    if is_label(t) or (letter_page and SINGLE_LETTER_RE.match(t)) \
            or re.fullmatch(r'[ivx]{1,4}', t) or re.fullmatch(r'\d{1,3}\.\d{1,3}', t):   # i, ii, 4.12 are valid labels
        s += 3
    if t.count('(') == t.count(')'):
        s += 1
    if not re.search(r'[~_;:|]', t):
        s += 1
    if re.fullmatch(r'\(R\s*=\s*\S.*\)', t):                    # (R= CH3), (R = -O-CH2-Phenyl)
        s += 2
    return s


def _line_text(words):
    """Join OCR words of a crop in reading order (rows by y, then x)."""
    if not words:
        return ''
    words = sorted(words, key=lambda w: (w[1] + w[3]) / 2)
    rows, cur = [], [words[0]]
    for w in words[1:]:
        last = cur[-1]
        if (w[1] + w[3]) / 2 - (last[1] + last[3]) / 2 < 0.5 * max(last[3] - last[1], 1):
            cur.append(w)
        else:
            rows.append(cur)
            cur = [w]
    rows.append(cur)
    return ' '.join(' '.join(w[4] for w in sorted(r, key=lambda w: w[0])) for r in rows)


def _reread(ocr, rgb, box, letter_page=False):
    """Re-read a label box on upscaled crops; returns the best-looking reading ('' if none)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    reads = []
    for pad, scale in ((0.0, 3), (0.15, 3), (0.3, 2)):
        words = _crop_words(ocr, rgb, (x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h),
                            scale=scale, min_conf=0.2, kind='reread', known=True)
        reads += [fix_text(normalize(wd[4]), letter_page) for wd in words]
        reads.append(fix_text(normalize(_line_text(words)), letter_page))
    reads = [r for r in dict.fromkeys(reads) if r]
    if not reads:
        return ''
    return max(reads, key=lambda r: (_quality(r, letter_page), len(r)))


def _gap(a, b):
    """distance between two boxes (0 if they touch/overlap)"""
    dx = max(b[0] - a[2], 0, a[0] - b[2])
    dy = max(b[1] - a[3], 0, a[1] - b[3])
    return (dx * dx + dy * dy) ** 0.5


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _remove(bboxes, corefs, drop):
    """remove boxes `drop` (indices) and every coref pair that uses them; indices are remapped"""
    if not drop:
        return bboxes, corefs
    remap, kept = {}, []
    for i, b in enumerate(bboxes):
        if i not in drop:
            remap[i] = len(kept)
            kept.append(b)
    return kept, [[remap[m], remap[t]] for m, t in corefs if m in remap and t in remap]


def _plausible_glyph(t):
    """A label read from a lone glyph: I, II, III, IV ... (also in parentheses / with a hyphen). A single V or X is more often a crossing of
    bond lines than a label, so it is not accepted from a crop that the normal re-read could not read."""
    inner = t.strip('()-')
    return bool(re.fullmatch(r'I{1,4}', inner) or (len(inner) >= 2 and ROMAN_RE.match(inner)))


def _read_roman_glyph(ocr, rgb, box):
    """A lone thin glyph (I, II, (I), I-) the normal re-read cannot read: read the crop enlarged with the alphabet limited to I V X ( ) -.
    Returns '' when nothing label-like comes out."""
    if ocr is None or not hasattr(ocr, 'readtext'):
        return ''
    from PIL import Image
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = rgb.shape[:2]
    if hasattr(ocr, 'recognize'):             # the text detector does not find a single thin glyph: read the crop as one line
        cx1, cy1, cx2, cy2 = (int(round(v)) for v in (max(x1 - 0.2 * w, 0), max(y1 - 0.2 * h, 0), min(x2 + 0.2 * w, W), min(y2 + 0.2 * h, H)))
        if cx2 - cx1 >= 4 and cy2 - cy1 >= 4:
            crop = np.asarray(Image.fromarray(rgb[cy1:cy2, cx1:cx2]).resize(((cx2 - cx1) * 3, (cy2 - cy1) * 3), Image.LANCZOS))
            crop = np.pad(crop, ((20, 20), (20, 20), (0, 0)), constant_values=255)
            ch, cw = crop.shape[:2]
            t0, w0 = time.perf_counter(), _lock_waited()
            try:
                out = ocr.recognize(crop, horizontal_list=[[0, cw, 0, ch]], free_list=[], allowlist='IVX()-')
            finally:
                _count('reread', _ocr_seconds(t0, w0))
            t = normalize(re.sub(r'\s+', '', ''.join(text for _, text, conf in out if conf >= _min_conf(ocr, 'glyph', 0.05))))
            if t and is_label(t) and _plausible_glyph(t):
                return t
    for pad, scale in ((0.4, 4), (0.8, 3)):
        words = _crop_words(ocr, rgb, (x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h), scale=scale,
                            min_conf=_min_conf(ocr, 'glyph', 0.05), kind='reread', allowlist='IVX()-')
        t = normalize(re.sub(r'\s+', '', _line_text(words)))
        if t and is_label(t) and _plausible_glyph(t):
            return t
    return ''


def clean_model_labels(bboxes, corefs, rgb, ocr, reread=True):
    """
    Clean the model's own [Idt] boxes before the fallback runs:
      a. re-read boxes whose text is empty or garbled ('', '(IIE', '(G)', 'A-') and fix OCR slips (CHz -> CH2);
      b. drop junk ('HCl', 'CH3'; a lone 'H' is kept on pages whose labels are letters A, B, C ...)
         and degenerate empty boxes;
      c. remove duplicates: the model sometimes emits the same label twice (IoU > 0.5), e.g. 'E-211' and
         'E-2.11' - keep the more complete reading (OCR drops characters such as dots, it rarely invents
         them), then the one closer to its molecule.
    """
    H, W = rgb.shape[:2]
    px = lambda b: (b['bbox'][0] * W, b['bbox'][1] * H, b['bbox'][2] * W, b['bbox'][3] * H)
    text = lambda b: ' '.join(b.get('text') or [])
    idt = [i for i, b in enumerate(bboxes) if b['category_id'] == IDT]
    letters = sum(1 for i in idt if SINGLE_LETTER_RE.match(normalize(text(bboxes[i]))))
    letter_page = letters >= 2

    drop = set()
    paired = {t_ for _, t_ in corefs}
    for i in idt:
        b = bboxes[i]
        t = _engine_fix(ocr, strip_annotations(fix_text(normalize(text(b)), letter_page)))
        if t and _engine_junk(ocr, t):
            t = ''                                            # RapidOCR: '.', 'CI' ... from a box without a label
        if reread and ocr is not None and _quality(t, letter_page) < 4:
            new = _reread(ocr, rgb, px(b), letter_page)
            new = '' if new and _engine_junk(ocr, new) else new
            lost = sum(t.count(c) - new.count(c) for c in '.-') > 0     # a re-read must not drop a dot or hyphen
            if _quality(new, letter_page) > _quality(t, letter_page) and not (t and lost):
                t = new
                b['source'] = 'reread'
        if t != text(b):
            b['text'] = [t]
        x1, y1, x2, y2 = px(b)
        if not t and PHASE1 and i in paired and reread and ocr is not None:
            g = _read_roman_glyph(ocr, rgb, px(b))            # the model paired this box with a molecule: probably a lone 'I'
            if g:
                t = g
                b['text'] = [t]
                b['source'] = 'reread'
        if not t and (PHASE1 or x2 - x1 < 4 or y2 - y1 < 4):
            drop.add(i)                                       # nothing readable even re-read (a lone 'I' included): not a label (commas, bond ends)
        elif t and is_junk(t) and not (letter_page and SINGLE_LETTER_RE.match(t)):
            drop.add(i)

    if PHASE2:
        has_mol = any(b['category_id'] == MOL for b in bboxes)
        for i in idt:
            t = normalize(text(bboxes[i]))
            if not has_mol or t.lower() in _STOPWORDS or PANEL_RE.match(t):        # prose word / a label box on an image without any molecule box
                drop.add(i)
    mol_of = {t: m for m, t in corefs}
    keep = [i for i in idt if i not in drop]
    for a_i, a in enumerate(keep):
        for c in keep[a_i + 1:]:
            if a in drop or c in drop or _iou(px(bboxes[a]), px(bboxes[c])) <= 0.5:
                continue
            def rank(i):                                          # better text first, then the closer molecule
                d = _gap(px(bboxes[i]), px(bboxes[mol_of[i]])) if i in mol_of else float('inf')
                return (_quality(text(bboxes[i]), letter_page), len(text(bboxes[i])), -d, -i)
            drop.add(min((a, c), key=rank))
    return _remove(bboxes, corefs, drop)


def _components(rgb, box, pad=2):
    """Connected dark components of a label box: [(x1, y1, x2, y2)] in crop coordinates, plus the crop height."""
    from scipy import ndimage
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (max(box[0] - pad, 0), max(box[1] - pad, 0),
                                              min(box[2] + pad, W), min(box[3] + pad, H)))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return [], 0
    gray = rgb[y1:y2, x1:x2].mean(axis=2)
    ink = gray < max(min(gray.min() + 0.5 * (gray.max() - gray.min()), 200), 60)   # simple adaptive threshold
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    comps = []
    for sl in ndimage.find_objects(lab):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h * w >= 4:
            comps.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return sorted(comps), y2 - y1


def restore_punctuation(text, rgb, box):
    """
    Recover a dot or hyphen the OCR dropped from a short compound label ('412' -> '4.12', 'E3.1' -> 'E-3.1',
    'E44.1"' -> 'E-4.1"'). The label box is split into glyph blobs: tall blobs are letters/digits, a small blob on
    the baseline is a dot, a flat blob at mid height is a hyphen. A separator is inserted only when the blobs
    show it AND the number of tall blobs agrees with the number of characters of the text (otherwise the glyphs
    touch or the reading is unreliable and the text is left untouched).
    """
    m = re.fullmatch(r"([A-Za-z]{0,4}[\dA-Za-z.\-]*?)([\'\"]*)", text)
    if not m or len(text) > 12 or not re.search(r'\d', text):
        return text
    core, primes = m.groups()
    comps, ch = _components(rgb, box)
    if len(comps) < 2:
        return text
    top = max(c[3] - c[1] for c in comps)                    # height of the tallest glyph
    seps, tall = [], []
    for c in comps:
        w, h, cy = c[2] - c[0], c[3] - c[1], (c[1] + c[3]) / 2
        base = max(cc[3] for cc in comps if cc[3] - cc[1] >= 0.6 * top)    # baseline of the glyphs
        if h >= 0.6 * top:
            tall.append(c)
        elif h <= 0.3 * top and w <= 0.45 * top and abs(c[3] - base) <= 0.15 * top:
            seps.append(((c[0] + c[2]) / 2, '.'))
        elif h <= 0.3 * top and w >= 0.25 * top and 0.3 * top <= (base - cy) <= 0.75 * top:
            seps.append(((c[0] + c[2]) / 2, '-'))
    alnum = [ch_ for ch_ in core if ch_.isalnum()]
    # separator position = number of tall glyphs to its left
    found = [(sum(1 for t in tall if (t[0] + t[2]) / 2 < x), kind) for x, kind in seps]
    have = [(sum(1 for ch_ in core[:i] if ch_.isalnum()), ch_) for i, ch_ in enumerate(core) if ch_ in '.-']
    replaced = False
    if len(alnum) == len(tall) + 1 and [k for _, k in found].count('-') == 1 and '-' not in core:
        # the OCR read the hyphen as a letter/digit: 'E44.1' = E, hyphen, 4, ., 1  -> drop that character
        pos = [p for p, k in found if k == '-'][0]
        if 0 < pos < len(alnum):
            alnum = alnum[:pos] + alnum[pos + 1:]
            have = [(p - 1 if p > pos else p, k) for p, k in have]
            replaced = True
    if len(alnum) != len(tall):
        return text                                           # touching glyphs / unreliable reading
    want = sorted(set(found) | set(have))
    if not replaced and want == sorted(have):
        return text                                           # nothing missing
    return _build(alnum, want) + primes


def _build(alnum, seps):
    """rebuild 'E-4.1' from alnum chars and (position, separator) pairs"""
    out = []
    for i, ch_ in enumerate(alnum):
        for p, k in seps:
            if p == i:
                out.append(k)
        out.append(ch_)
    out += [k for p, k in seps if p >= len(alnum)]
    return ''.join(out)


def apply_page_dot_style(bboxes):
    """
    A dot fused with the previous digit cannot be seen by blob analysis ('4.12' read as '412'). If at least two
    labels of the page have the form '<prefix>.<n>' (4.1, 4.10, 4.2 ...), a label '<prefix><digits>' without a dot
    on the same page is written '<prefix>.<digits>'. Returns the number of labels changed.
    """
    texts = {i: b['text'][0] for i, b in enumerate(bboxes)
             if b['category_id'] == IDT and b.get('text') and len(b['text']) == 1}
    prefixes = Counter(m.group(1) for t in texts.values() for m in [re.fullmatch(r"(\D{0,3}\d)\.\d{1,3}", t)] if m)
    n = 0
    for pre, cnt in prefixes.items():
        if cnt < 2:
            continue
        for i, t in texts.items():
            m = re.fullmatch(re.escape(pre) + r"(\d{1,2})", t)
            if m:
                bboxes[i]['text'] = [pre + '.' + m.group(1)]
                bboxes[i]['punct_fixed'] = True
                n += 1
    return n


# ---- numbered series on one image: CP1 .. CP18, BD1 .. BD12, HT1 .. HT18 --------------------------------------------------------------
# OCR confuses the digits of such labels with letters ('CPS' = CP5, 'CPIO' = CP10, 'HT1o' = HT10, 'BDA' = BD4, 'CP?' = CP7). When at least
# SERIES_MIN labels of an image share a capital-letter prefix, a member whose number is not all digits (or that repeats another member) is
# re-read with only the prefix letters and digits allowed; if that fails, the confusable characters are mapped to digits.
SERIES_MIN = 3
_SERIES_TEXT_RE = re.compile(r'^([A-Z]{1,3})([0-9A-Za-z?|!]{1,4})$')
_DIGIT_LIKE = str.maketrans({'I': '1', 'l': '1', 'i': '1', '|': '1', '!': '1', 'O': '0', 'o': '0', 'D': '0', 'Q': '0',
                             'S': '5', 's': '5', 'Z': '2', 'z': '2', 'G': '6', 'A': '4', 'B': '8', '?': '7', 'T': '7', 'g': '9', 'q': '9'})


def _series_clean(t):
    """'C.P17' -> 'CP17', 'CP 2' -> 'CP2', 'BD.9' -> 'BD9' (separators inside a short letter+number label)."""
    return re.sub(r'(?<=[A-Za-z])[.\s](?=[0-9A-Za-z?|])', '', t.strip())


def fix_series(bboxes, rgb, ocr, min_members=SERIES_MIN):
    """Repair the numbers of a series of labels on one image (see above). Returns the number of labels changed."""
    H, W = rgb.shape[:2]
    items = []
    for i, b in enumerate(bboxes):
        if b['category_id'] == IDT and b.get('text') and len(b['text']) == 1:
            t = _series_clean(b['text'][0])
            if _SERIES_TEXT_RE.match(t):
                items.append((i, t))
    if len(items) < min_members:
        return 0
    # the series prefix: the longest capital prefix shared by >= min_members labels whose rest looks like a number
    best = None
    for k in (3, 2, 1):
        cnt = Counter(t[:k] for _, t in items if len(t) > k and t[:k].isalpha() and t[:k].isupper()
                      and all(c.isdigit() or c in 'IlLi|!OoDQSsZzGAB?Tgq' for c in t[k:]))
        if cnt:
            p, n = cnt.most_common(1)[0]
            if n >= min_members and any(re.fullmatch(re.escape(p) + r'\d+', t) for _, t in items):
                best = p
                break
    if best is None:
        return 0
    members = [(i, t) for i, t in items if t.startswith(best) and len(t) > len(best)]
    seen = Counter(t for _, t in members)
    # texts that are taken: every other label of the image. A repaired label must not equal one of them (two 'CP1' on one image mean one is wrong).
    taken = Counter(_series_clean(' '.join(b['text'])) for b in bboxes if b['category_id'] == IDT and b.get('text'))
    changed, unresolved, weak = 0, [], []
    strong = {int(t[len(best):]) for _, t in members if t[len(best):].isdigit() and seen[t] == 1}
    for i, t in members:
        rest = t[len(best):]
        if rest.isdigit() and seen[t] == 1:
            if t != bboxes[i]['text'][0]:
                bboxes[i]['text'] = [t]
                changed += 1
            continue
        x1, y1, x2, y2 = bboxes[i]['bbox']
        x1, y1, x2, y2 = x1 * W, y1 * H, x2 * W, y2 * H
        w, h = x2 - x1, y2 - y1
        new = None
        if ocr is not None and hasattr(ocr, 'readtext'):
            for pad in (0.1, 0.3):
                words = _crop_words(ocr, rgb, (x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h), scale=3, min_conf=0.1,
                                    kind='series', allowlist=''.join(sorted(set(best))) + '0123456789')
                read = re.sub(r'\s+', '', _line_text(words))
                if re.fullmatch(re.escape(best) + r'\d{1,4}', read) and (read != t or seen[t] == 1) \
                        and (taken[read] == 0 or read == t) and len(read) - len(best) >= len(rest):
                    new = read
                    break
        if new is None and not rest.isdigit():
            mapped = rest.translate(_DIGIT_LIKE)
            if mapped.isdigit() and taken[best + mapped] == 0 and len(mapped) >= len(rest):
                new = best + mapped
                weak.append(i)
        if new and new != bboxes[i]['text'][0]:
            taken[_series_clean(bboxes[i]['text'][0])] -= 1
            taken[new] += 1
            bboxes[i]['text'] = [new]
            bboxes[i]['series_fixed'] = True
            changed += 1
        elif not new and (not rest.isdigit() or seen[t] > 1):
            unresolved.append(i)
    # one label is still unreadable and exactly one number of the series (1..highest) is missing: it is that number
    # (a digit-mapped reading such as 'CPiz' -> CP12 is only a guess: it also counts as unresolved here)
    nums = {int(x[len(best):]) for x in taken if taken[x] > 0 and re.fullmatch(re.escape(best) + r'\d{1,3}', x)} \
        - {int(bboxes[i]['text'][0][len(best):]) for i in weak if bboxes[i]['text'][0][len(best):].isdigit()}
    gaps = [n for n in range(min(nums, default=1), max(nums, default=0) + 1) if n not in nums]
    todo = unresolved + weak
    if len(todo) == 1 and len(gaps) == 1 and len(nums) >= 4 and (gaps[0] - min(nums)) >= 0:
        bboxes[todo[0]]['text'] = [f'{best}{gaps[0]}']
        bboxes[todo[0]]['series_fixed'] = True
        changed += 1
    return changed


def add_missing_labels(predictions, image, ocr, max_below=0.6, x_margin=0.15, repair=True, unpaired=True, punctuation=True,
                       extra_candidates=None, series=True):
    """
    predictions: output of MolDetect.predict_image(..., coref=True)
    image:       the same PIL image that was passed to the model
    unpaired:    also return labels in the page's dominant style that have no detected molecule
                 (as [Idt] boxes without a coref pair)
    punctuation: recover dots/hyphens the OCR dropped ('412' -> '4.12', 'E3.1' -> 'E-3.1')
    extra_candidates: more label candidates [(text, (x1, y1, x2, y2) px, source)], matched like the OCR ones (see assign_labels)
    Returns a new predictions dict with wrong pairs removed and missing [Idt] boxes added.
    """
    out = _add_missing_labels(predictions, image, ocr, max_below, x_margin, repair, unpaired,
                              extra_candidates=extra_candidates)
    if punctuation:
        rgb = np.asarray(image.convert('RGB'))
        H, W = rgb.shape[:2]
        for b in out['bboxes']:
            if b['category_id'] == IDT and b.get('text') and len(b['text']) == 1:
                x1, y1, x2, y2 = b['bbox']
                try:
                    new = restore_punctuation(b['text'][0], rgb, (x1 * W, y1 * H, x2 * W, y2 * H))
                except Exception:
                    continue
                if new != b['text'][0]:
                    b['text'] = [new]
                    b['punct_fixed'] = True
        apply_page_dot_style(out['bboxes'])
    if _rapid(ocr):
        _fix_roman_ones(out['bboxes'])
    if series and PHASE1:
        fix_series(out['bboxes'], np.asarray(image.convert('RGB')), ocr)
    return out


def _add_missing_labels(predictions, image, ocr, max_below=0.6, x_margin=0.15, repair=True, unpaired=True, punctuation=True,
                        extra_candidates=None):
    """
    predictions: output of MolDetect.predict_image(..., coref=True)
    image:       the same PIL image that was passed to the model
    unpaired:    also return labels in the page's dominant style that have no detected molecule
                 (as [Idt] boxes without a coref pair)
    Returns a new predictions dict with wrong pairs removed and missing [Idt] boxes added.
    """
    W, H = image.size
    rgb = np.asarray(image.convert('RGB'))
    bboxes = [dict(b) for b in predictions['bboxes']]
    corefs = [list(c) for c in predictions['corefs']]

    # 1. clean the model's own labels: re-read garbled/empty ones, drop junk ("HCl") and duplicates
    bboxes, corefs = clean_model_labels(bboxes, corefs, rgb, ocr, reread=repair)
    px = lambda b: (b['bbox'][0] * W, b['bbox'][1] * H, b['bbox'][2] * W, b['bbox'][3] * H)

    # 1b. truncated model readings ("A-1-") -> re-read the box
    if repair:
        for b in bboxes:
            t = ' '.join(b.get('text') or [])
            if b['category_id'] == IDT and len(t) >= 2 and t[-1] in '-.' and len(b['text']) == 1:
                new = _repair_truncated(ocr, rgb, t, px(b))
                if new != t:
                    b['text'] = [new]
                    b['source'] = 'repaired'

    mols = {i: px(b) for i, b in enumerate(bboxes) if b['category_id'] == MOL}
    idts = [px(b) for b in bboxes if b['category_id'] == IDT]
    labelled = {m for m, _ in corefs}
    todo = [i for i in mols if i not in labelled]
    if not todo:
        for t, (x1, y1, x2, y2), source in extra_candidates or ():
            bboxes.append({'category': '[Idt]', 'category_id': IDT, 'text': [t],
                           'bbox': (float(x1) / W, float(y1) / H, float(x2) / W, float(y2) / H), 'score': -1, 'source': source})
        return {'bboxes': bboxes, 'corefs': corefs}

    def inside_existing(x1, y1, x2, y2):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        return any(a <= cx <= c and b <= cy <= d for a, b, c, d in idts)

    def inside_molecule(x1, y1, x2, y2):
        # the bottom edge is allowed: the model box sometimes swallows the caption
        cx, cy, lh = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1)
        return any(a <= cx <= c and b <= cy <= d - lh for a, b, c, d in mols.values())

    # 2. label-like OCR tokens that are not inside a molecule or an existing [Idt]
    words = page_words = _page_words(ocr, rgb)      # (`words` is reused as a loop variable below: the strips)

    def in_text(x1, y1, x2, y2):
        """part of a sentence or reagent line: '23' under 'general procedure', '(i)' before '[18F]Bu4N'"""
        lh = max(y2 - y1, 1)
        for a, b, c, d, t in words:
            if (a, b, c, d) == (x1, y1, x2, y2):
                continue
            same_line = min(y2, d) - max(y1, b) > 0.5 * min(lh, max(d - b, 1))
            if same_line and max(a - x2, x1 - c) < 0.8 * lh and len(re.findall(r'[A-Za-z]', t)) >= 3:
                return True
            stacked = min(x2, c) - max(x1, a) > 0
            if stacked and max(b - y2, y1 - d) < 0.8 * lh and re.search(r'[a-z]{3,}', t):
                return True
        return False

    heights = [d - b for a, b, c, d, t in words if len(t) >= 3]
    med_h = float(np.median(heights)) if PHASE2 and len(heights) >= 3 else None

    def too_small(y1, y2, t):
        """smaller than SMALL_LABEL_REL x the page text and not a Roman numeral: subscripts and atom indices, not a caption"""
        if med_h is None or (y2 - y1) >= SMALL_LABEL_REL * med_h:
            return False
        core = normalize(t).strip('()-')
        return not (len(core) >= 2 and ROMAN_RE.match(core))

    cands, weak = [], []
    for x1, y1, x2, y2, t in words:
        if inside_existing(x1, y1, x2, y2) or inside_molecule(x1, y1, x2, y2) or in_text(x1, y1, x2, y2) or too_small(y1, y2, t):
            continue
        if _engine_junk(ocr, t):
            continue
        if is_label(t):
            cands.append((fix_text(normalize(t)), (x1, y1, x2, y2)))
        else:
            fixed, is_weak = _fix_paren(normalize(t)) if t.strip().startswith('(') else (t, False)
            if is_weak and is_label(fixed):          # '(CS)' -> '(C5)': kept only if the page uses that style
                weak.append((fixed, (x1, y1, x2, y2)))

    # page label style: if most labels on the page look like '(c9)', a bare '5' or '(C5)' read from 'CS' is judged by it
    sigs = Counter(signature(' '.join(b['text'])) for b in bboxes
                   if b['category_id'] == IDT and b.get('text') and is_label(' '.join(b['text'])))
    sigs.update(signature(t) for t, _ in cands)
    dominant, n_dom = sigs.most_common(1)[0] if sigs else (None, 0)
    if n_dom < 3 or n_dom < 0.5 * sum(sigs.values()):
        dominant = None
    series_prefixes = Counter(m.group(1).upper() for b in bboxes if b['category_id'] == IDT and b.get('text')
                              for m in [re.match(r'^([A-Za-z]{1,3})[.\s]?[0-9A-Za-z?|]{1,4}$', _series_clean(' '.join(b['text'])))] if m)

    def trusted_alnum(t):
        """'BD11' on a page whose model labels are BD1, BD2, BD9 ...: same prefix as at least two labels of the page"""
        u = normalize(t).upper()                      # (also 'BDI1': the OCR turned a digit into a letter, the series repair fixes it later)
        return signature(t) == dominant or any(n >= 2 and u.startswith(pre) for pre, n in series_prefixes.items())

    if PHASE2:
        cands = [c for c in cands if not SHORT_ALNUM_RE.match(normalize(c[0])) or trusted_alnum(c[0])]
    if dominant is not None:
        cands += [c for c in weak if signature(c[0]) == dominant]
        if dominant != '9':                           # bare numbers are structure text on such pages
            cands = [c for c in cands if signature(c[0]) != '9']
    # labels found by another pass (e.g. the model's own [Idt] boxes whose molecule is not among the boxes to label):
    # matched like the OCR tokens, but keep their source
    source_of = {}
    for t, box, source in extra_candidates or ():
        cand = (t, tuple(float(v) for v in box))
        if not any(_iou(cand[1], b) > 0.5 for _, b in cands):
            cands.append(cand)
            source_of[cand] = source
    used_c = set()

    def attach(mol, cand, source='fallback'):
        t, (x1, y1, x2, y2) = cand
        source = source_of.get(cand, source)
        bboxes.append({'category': '[Idt]', 'category_id': IDT, 'text': [t],
                       'bbox': (float(x1) / W, float(y1) / H, float(x2) / W, float(y2) / H),
                       'score': -1, 'source': source})
        if mol is not None:
            corefs.append([mol, len(bboxes) - 1])
        idts.append((x1, y1, x2, y2))

    def assign(molecules, cost_fn):
        """one-to-one, cheapest pair first; returns molecules that are still unlabelled"""
        pairs = []
        for i in molecules:
            for j, (t, box) in enumerate(cands):
                if j in used_c:
                    continue
                c = cost_fn(mols[i], box, t)
                if c is not None:
                    pairs.append((c, i, j))
        done = set()
        for c, i, j in sorted(pairs):
            if i in done or j in used_c:
                continue
            done.add(i)
            used_c.add(j)
            attach(i, cands[j])
        return [i for i in molecules if i not in done]

    def below(mol, box, t):
        """caption below the molecule, horizontally aligned"""
        mx1, my1, mx2, my2 = mol
        x1, y1, x2, y2 = box
        mw, mh = max(mx2 - mx1, 1), max(my2 - my1, 1)
        cx, cy, lh = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1)
        if not (mx1 - x_margin * mw <= cx <= mx2 + x_margin * mw):
            return None
        if not (my2 - 1.2 * lh <= cy <= my2 + max_below * mh):
            return None
        return abs(cy - my2) / mh + 0.5 * abs(cx - (mx1 + mx2) / 2) / mw

    todo = assign(todo, below)

    # 3. small captions are missed by page-wide OCR: re-read a 3x upscaled strip under each remaining molecule
    strips = []
    for i in todo:
        mx1, my1, mx2, my2 = mols[i]
        mw, mh = max(mx2 - mx1, 1), max(my2 - my1, 1)
        strips.append((mx1 - x_margin * mw, my2 - 0.12 * mh, mx2 + x_margin * mw, my2 + 0.3 * mh))
    strip_words = [_crop_words(ocr, rgb, strip, scale=STRIP_SCALE, kind='strip') for strip in strips]
    for words in strip_words:
        for x1, y1, x2, y2, t in words:
            if not is_label(t) or inside_existing(x1, y1, x2, y2) or too_small(y1, y2, t) or _engine_junk(ocr, t):
                continue
            if PHASE2 and SHORT_ALNUM_RE.match(normalize(t)) and not trusted_alnum(t):
                continue
            if dominant not in (None, '9') and signature(t) == '9':
                continue
            if any(abs(x1 - a) < 0.5 * (x2 - x1) and abs(y1 - b) < 0.5 * (y2 - y1) for _, (a, b, _, _) in cands):
                continue                                  # already known from the page pass
            cands.append((normalize(t), (x1, y1, x2, y2)))
    todo = assign(todo, below)

    # 3b. drug names and codes: the only text on its line, directly under a still unlabelled molecule and centred on it
    if NAMES and todo:
        def name_text(t):
            t = ' '.join(t.split())
            if t.lower() in NAME_STOPWORDS:
                return None
            return t if NAME_WORD_RE.match(t) or NAME_CODE_RE.match(t) else None

        named = []
        for i in todo:
            mx1, my1, mx2, my2 = mols[i]
            mw, mh, mcx = max(mx2 - mx1, 1), max(my2 - my1, 1), (mx1 + mx2) / 2
            best = None
            for x1, y1, x2, y2, t in page_words:
                nt = name_text(t)
                lh = max(y2 - y1, 1)
                if nt is None or inside_existing(x1, y1, x2, y2) or inside_molecule(x1, y1, x2, y2):
                    continue
                if abs((x1 + x2) / 2 - mcx) > NAME_CENTRE * mw or not (my2 - NAME_DROP_ABOVE * lh <= y1 <= my2 + NAME_MAX_BELOW * mh):
                    continue
                alone = all(min(y2, d) - max(y1, b) < 0.4 * min(lh, max(d - b, 1)) or max(a - x2, x1 - c) > 3 * lh
                            for a, b, c, d, u in page_words if (a, b, c, d) != (x1, y1, x2, y2))
                # a caption that goes on below ('Proposed' / 'biomimetic intermediate'): the next line starts in lower case under it
                goes_on = any(u[:1].islower() and y2 - 0.2 * lh <= b <= y2 + 1.5 * lh and min(x2, c) - max(x1, a) > 0.3 * (x2 - x1)
                              for a, b, c, d, u in page_words if (a, b, c, d) != (x1, y1, x2, y2))
                if alone and not goes_on and (best is None or y1 < best[1]):
                    best = (nt, y1, (x1, y1, x2, y2))
            if best:
                named.append((i, best))
        for i, (nt, _, box) in named:
            attach(i, (nt, box), source='fallback-name')
        todo = [i for i in todo if i not in {i_ for i_, _ in named}]

    # 4. last resort: a strong token (XXIX, (Ia)) right beside the molecule, e.g. in a corner of the page
    def beside(mol, box, t):
        if not is_strong(t):
            return None
        mx1, my1, mx2, my2 = mol
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dx = max(mx1 - cx, 0, cx - mx2)
        dy = max(my1 - cy, 0, cy - my2)
        size = max(mx2 - mx1, my2 - my1, 1)
        if (dx == 0 and dy == 0) or max(dx, dy) > 0.35 * size:
            return None                                   # inside the molecule or too far away
        return (dx * dx + dy * dy) ** 0.5 / size

    assign(todo, beside)

    # 5. labels in the page's own style whose molecule the model did not detect (dense grids):
    #    keep them as unpaired [Idt] boxes - the label is still found, only the molecule link is missing
    if unpaired and dominant is not None:
        for j, c in enumerate(cands):
            if j not in used_c and is_strong(c[0]) and signature(c[0]) == dominant \
                    and not inside_existing(*c[1]):
                used_c.add(j)
                attach(None, c, source='fallback-unpaired')
    # label-like tokens that were not attached to any molecule: alternatives a user may want to see (assign_labels: `candidates`)
    unused = [{'text': t, 'bbox': (float(x1) / W, float(y1) / H, float(x2) / W, float(y2) / H), 'source': source_of.get((t, (x1, y1, x2, y2)), 'fallback')}
              for j_, (t, (x1, y1, x2, y2)) in enumerate(cands) if j_ not in used_c]
    return {'bboxes': bboxes, 'corefs': corefs, 'unused_labels': unused}


# ── labels of molecule boxes found by another tool ────────────────────────────────────────────────────────────────

def _center_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def _label_record(b, W, H):
    text = ' '.join(b.get('text') or []).strip()
    rec = {'text': text, 'bbox': [round(float(v), 4) for v in b['bbox']], 'source': b.get('source') or 'model'}
    if b.get('punct_fixed'):
        rec['punct_fixed'] = True
    if b.get('series_fixed'):
        rec['series_fixed'] = True
    return rec


def assign_labels(predictions, image, ocr, mol_boxes=None, max_candidate_gap=0.5, **kwargs):
    """
    The compound label of every molecule of an image.

    predictions: MolDetect(coref=True).predict_image(image, coref=True, ocr=True) of the SAME image.
    mol_boxes:   molecule boxes found by another tool (DECIMER segments, RxnScribe components), normalized (x1, y1, x2, y2);
                 None -> the model's own [Mol] boxes.
    Returns (molecules, all_labels):
      molecules:  one dict per molecule box, in the order of mol_boxes (or of the model's [Mol] boxes):
                  {'bbox': [...], 'label': {text, bbox, source[, punct_fixed]} or None, 'candidates': [label, ...]}
                  `candidates` are the other labels that sit next to this molecule (closest to it, within
                  max_candidate_gap x its size), best first.
      all_labels: every label found on the image.
    Model labels paired with one of the model's molecules keep that pairing when the molecule matches a box of mol_boxes
    (centre inside, or IoU >= 0.3); all other labels are matched by geometry, like the OCR fallback.
    """
    W, H = image.size
    rgb = np.asarray(image.convert('RGB'))
    if mol_boxes is None:
        out = add_missing_labels(predictions, image, ocr, **kwargs)
    else:
        bboxes = [dict(b) for b in predictions.get('bboxes') or []]
        corefs = [list(c) for c in predictions.get('corefs') or []]
        bboxes, corefs = clean_model_labels(bboxes, corefs, rgb, ocr, reread=kwargs.get('repair', True))
        ext = [tuple(float(v) for v in box) for box in mol_boxes]
        new = [{'category': '[Mol]', 'category_id': MOL, 'bbox': box} for box in ext]
        new_corefs, extra, taken = [], [], set()
        mol_of = {t: m for m, t in corefs}
        for i, b in enumerate(bboxes):
            if b['category_id'] != IDT or not (b.get('text') and ' '.join(b['text']).strip()):
                continue
            target = None
            if i in mol_of:
                mb = bboxes[mol_of[i]]['bbox']
                scores = [(_iou(mb, e), k) for k, e in enumerate(ext) if _iou(mb, e) >= 0.3 or _center_in(mb, e) or _center_in(e, mb)]
                if scores:
                    target = max(scores)[1]
            if target is not None and target not in taken:
                taken.add(target)
                new.append(dict(b))
                new_corefs.append([target, len(new) - 1])
            else:
                x1, y1, x2, y2 = b['bbox']
                extra.append((' '.join(b['text']).strip(), (x1 * W, y1 * H, x2 * W, y2 * H), b.get('source') or 'model'))
        out = add_missing_labels({'bboxes': new, 'corefs': new_corefs}, image, ocr,
                                 **{**kwargs, 'repair': False}, extra_candidates=extra)

    boxes = out['bboxes']
    mol_idx = [i for i, b in enumerate(boxes) if b['category_id'] == MOL]
    labels = [i for i, b in enumerate(boxes) if b['category_id'] == IDT and ' '.join(b.get('text') or []).strip()]
    paired = {}
    for m, t in out['corefs']:
        if t in labels:
            paired.setdefault(m, []).append(t)
    molecules = {m: {'bbox': [round(float(v), 4) for v in boxes[m]['bbox']], 'label': None, 'candidates': []} for m in mol_idx}
    rank = lambda t: (-_quality(' '.join(boxes[t]['text']).strip()), t)
    used = set()
    for m, ts in paired.items():
        if m not in molecules:
            continue
        ts = sorted(ts, key=rank)
        molecules[m]['label'] = _label_record(boxes[ts[0]], W, H)
        molecules[m]['candidates'] += [_label_record(boxes[t], W, H) for t in ts[1:]]
        used.update(ts)
    pool = [_label_record(boxes[t], W, H) for t in labels if t not in used]
    pool += [{'text': c['text'], 'bbox': [round(float(v), 4) for v in c['bbox']], 'source': c['source']} for c in out.get('unused_labels') or ()]
    for rec in pool:                                   # unassigned labels: a candidate of the molecule they sit next to
        if not mol_idx:
            break
        lb = rec['bbox']
        gap, m = min((_gap(lb, boxes[m]['bbox']), m) for m in mol_idx)
        mb = boxes[m]['bbox']
        if gap <= max_candidate_gap * max(mb[2] - mb[0], mb[3] - mb[1]):
            molecules[m]['candidates'].append(rec)
    found = [_label_record(boxes[t], W, H) for t in labels]
    return [molecules[m] for m in mol_idx], found + [r for r in pool if r not in found]
