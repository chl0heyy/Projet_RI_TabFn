"""Calcule les études (erreurs vs taille des ensembles) pour UN modèle et les ajoute à etudes_resultats.csv.

    python lancer_etudes.py XGBClassifier split cv+
    python lancer_etudes.py TabICLClassifier split

Un modèle par process : sur Mac, XGBoost et TabICL ne peuvent pas tourner dans le même kernel.
Reprend là où ça s'est arrêté (les couples jeu / modèle / méthode déjà dans le CSV sont sautés).
"""
import os
import sys
import warnings

import pandas as pd

from chargement import liste_tabarena, charge
from etudes import etudes

warnings.filterwarnings("ignore")
ICI = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(ICI, "etudes_resultats.csv")
SCORES, ALPHAS = ["lac", "aps"], [0.1]
SAUTER = {("TabICLClassifier", "seismic-bumps"), ("TabICLClassifier", "Bioresponse")}   # trop lourds (comme run_tt_modeles)


def device():
    import torch                      # importé seulement pour TabICL : torch + XGBoost dans le même process plante sur Mac
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cree_modele(nom):
    if nom == "XGBClassifier":
        from xgboost import XGBClassifier
        gpu = os.environ.get("XGB_GPU") == "1"     # labo : XGB_GPU=1
        return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=-1,
                             device="cuda" if gpu else "cpu", random_state=0, tree_method="hist")
    if nom == "TabICLClassifier":
        from tabicl import TabICLClassifier
        return TabICLClassifier(device=device())
    raise ValueError(f"modèle inconnu : {nom}")


def main(nom_modele, methodes):
    modele = cree_modele(nom_modele)
    tabarena = liste_tabarena()
    fait = set()
    if os.path.exists(CSV):
        fait = set(map(tuple, pd.read_csv(CSV)[["dataset", "modele", "methode"]].drop_duplicates().values))
    noms = list(tabarena["name"])
    for i, nom in enumerate(noms, 1):
        if (nom_modele, nom) in SAUTER:
            continue
        X = y = None
        for meth in methodes:
            if (nom, nom_modele, meth) in fait:
                continue
            try:
                if X is None:
                    X, y = charge(nom, tabarena)
                r = etudes(nom, X, y, modele, meth, score=SCORES, alpha=ALPHAS)
            except Exception as e:
                print(f"ÉCHEC {nom} / {nom_modele} / {meth} -> {str(e)[:150]}", flush=True)
                continue
            r.to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
            print(f"[{i}/{len(noms)}] {nom} / {nom_modele} / {meth} : ok", flush=True)
        if nom_modele == "TabICLClassifier":
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["split"])
