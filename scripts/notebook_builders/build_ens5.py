"""Builds the Kaggle CPU notebook: fixed UC-Boruta (p95) on the 2 new fine-tuned feature sets + 5-set ensemble.
Usage: python scripts/build_ens5.py   (run from F:\\Arup_research)
"""
import json, os, ast

u = open("scripts/uc_fix.py", encoding="utf-8").read()
head = u[:u.index("t0 = time.time()")]

def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

head = rep(head, "FEAT, V2, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)", '''import glob
def find(name):
    return sorted(glob.glob(f"/kaggle/input/**/{name}.npz", recursive=True))[0]
FPATH = {s: find(s) for s in ["ft_convnext_t", "dinov2_b", "convnext_b", "raddino", "ft_convnext_s", "ft_convnext_t512"]}
OLD_SEL = json.load(open(glob.glob("/kaggle/input/**/uc_p95_selected.json", recursive=True)[0]))
OUT = "/kaggle/working/ens5"; os.makedirs(OUT, exist_ok=True)
print(FPATH)''')
head = rep(head, 'SETS = ["ft_convnext_t", "dinov2_b", "convnext_b"]\nVARIANTS = {"UC-p95": 95, "UC-p80": 80, "UC-p50": 50}',
           'NEW_SETS = ["ft_convnext_s", "ft_convnext_t512"]')
head = rep(head, 'np.load(os.path.join(FEAT, f"{fs}.npz"), allow_pickle=True)', 'np.load(FPATH[fs], allow_pickle=True)')

tail = open("scripts/ens5_tail.py", encoding="utf-8").read()
s = head + "\n" + tail
ast.parse(s)
open("scripts/ens5_kaggle.py", "w", encoding="utf-8").write(s)

md = ("# UC-Boruta on the new fine-tuned features + 5-set ensemble (CPU only)\n"
      "Part 1: fixed UC-Boruta (p95) on ConvNeXt-Small and ConvNeXt-Tiny-512 cross-fitted features. "
      "Part 2: single heads and equal/validation-weighted logit ensembles over 5 feature sets, same 30 splits and head. "
      "Nothing is fitted on the test part.")
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [md], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [s], "id": "c01", "outputs": [], "execution_count": None}]}
os.makedirs("kaggle_push_ens5", exist_ok=True)
json.dump(nb, open("kaggle_push_ens5/fracatlas-ens5.ipynb", "w", encoding="utf-8"), indent=1)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-ens5", "title": "FracAtlas Ens5", "code_file": "fracatlas-ens5.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-uc-selected",
                               "tarikasubhashhedaoo/fracatlas-ft-big-features"],
           "competition_sources": [], "kernel_sources": []}, open("kaggle_push_ens5/kernel-metadata.json", "w"))
print("built kaggle_push_ens5")
