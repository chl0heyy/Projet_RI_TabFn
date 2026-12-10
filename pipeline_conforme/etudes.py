"""Études demandées par Novello : lien entre erreurs du modèle et taille des ensembles conformes.

Même principe que pipeline.py (dont on réutilise les fonctions sans les modifier) :
le modèle tourne une seule fois (calcule_probas), puis les scores / alphas sont du post-traitement.

etudes(...) renvoie une ligne par (score, alpha, groupe de taille) :
  taille : "0", "1", "2", "3+"  (nombre de classes dans l'ensemble conforme)
  n, part : nombre et part des points de test dans ce groupe
  accuracy : le modèle a-t-il bien classé (classe la plus probable = vraie classe) ?
  couverture : la vraie classe est-elle dans l'ensemble ?
  top2_accuracy : la vraie classe est-elle parmi les 2 plus probables ? (NaN si < 3 classes, sinon sans intérêt)
"""
import numpy as np
import pandas as pd

from pipeline import SCORES, prepare, calcule_probas, ensembles_conformes

GROUPES = ["0", "1", "2", "3+"]


def etudes(nom, X, y, modele, methode, graine=90, score=("lac", "aps"), alpha=0.1, lam=0.01, k_reg=1,
           n_plis=10, doublons=True):
    scores = [score] if isinstance(score, str) else list(score)
    alphas = [alpha] if np.isscalar(alpha) else list(alpha)
    if set(scores) - set(SCORES):
        raise ValueError(f"score inconnu : {set(scores) - set(SCORES)}")

    X_tr, y_tr, X_cal, y_cal, X_te, y_te, X_D, y_D, infos = prepare(X, y, graine, doublons=doublons)
    K = infos["n_classes"]
    pr = calcule_probas(modele, methode, X_tr, y_tr, X_cal, y_cal, X_te, X_D, y_D, K, n_plis)

    P = np.tensordot(pr["poids"], pr["P_test"], 1)               # proba moyenne sur les modèles
    ok = P.argmax(1) == y_te
    top2 = (np.argsort(-P, axis=1)[:, :2] == y_te[:, None]).any(1) if K >= 3 else np.full(len(y_te), np.nan)

    lignes = []
    for s in scores:
        for a in alphas:
            ens = ensembles_conformes(pr, s, a, lam, k_reg)
            taille = ens.sum(1)
            couvert = ens[np.arange(len(y_te)), y_te]
            groupe = np.where(taille >= 3, "3+", taille.astype(str))
            for g in GROUPES:
                m = groupe == g
                lignes.append(dict(
                    dataset=nom, modele=type(modele).__name__, methode=methode, score=s, alpha=a, graine=graine,
                    taille=g, n=int(m.sum()), part=m.mean(),
                    accuracy=ok[m].mean() if m.any() else np.nan,
                    couverture=couvert[m].mean() if m.any() else np.nan,
                    top2_accuracy=np.nanmean(top2[m]) if m.any() and K >= 3 else np.nan,
                    n_test=len(y_te), n_classes=K))
    return pd.DataFrame(lignes)
