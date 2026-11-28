"""Paired, class-stratified bootstrap metrics used in the manuscript."""

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

N_BOOT = 5000


def draws(labels, seed):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    chosen = np.column_stack((rng.choice(pos, (N_BOOT, len(pos))), rng.choice(neg, (N_BOOT, len(neg)))))
    # Trial zero uses the original observations once each.
    weights = np.ones((N_BOOT + 1, len(labels)), dtype=np.int16)
    for trial, sample in enumerate(chosen, start=1):
        weights[trial] = np.bincount(sample, minlength=len(labels))
    return weights


def metrics(labels, scores, calls, weights):
    # Collapse tied scores before computing AP and AUROC.
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    sorted_y = labels[order]
    tp = weights @ (labels * calls)
    fp = weights @ ((1-labels) * calls)
    positives = weights @ labels
    negatives = weights.sum(axis=1) - positives
    fn, tn = positives - tp, negatives - fp
    sen, spe = tp / positives, tn / negatives
    numerator = (tp * tn - fp * fn).astype(float)
    denominator = np.sqrt((tp + fp).astype(float) * positives * negatives * (tn + fn))
    mcc = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    rankings = []
    for batch_start in range(0, len(weights), 256):
        w = weights[batch_start:batch_start+256, order]
        pos_per_score = np.add.reduceat(w * sorted_y, starts, axis=1)
        neg_per_score = np.add.reduceat(w * (1-sorted_y), starts, axis=1)
        cum_tp, cum_fp = pos_per_score.cumsum(axis=1), neg_per_score.cumsum(axis=1)
        total_pos, total_neg = cum_tp[:, -1], cum_fp[:, -1]
        precision = np.divide(cum_tp, cum_tp+cum_fp, out=np.zeros_like(cum_tp, dtype=float),
                              where=(cum_tp+cum_fp) > 0)
        ap = (precision * pos_per_score).sum(axis=1) / total_pos
        auc = (pos_per_score * (total_neg[:, None] - cum_fp + .5*neg_per_score)).sum(axis=1)
        rankings.append(np.column_stack((auc / (total_pos*total_neg), ap)))
    auroc, ap = np.concatenate(rankings).T
    for i in (0, 1):
        assert np.isclose(average_precision_score(labels, scores, sample_weight=weights[i]), ap[i], atol=1e-12)
        assert np.isclose(roc_auc_score(labels, scores, sample_weight=weights[i]), auroc[i], atol=1e-12)
        assert np.isclose(matthews_corrcoef(labels, calls, sample_weight=weights[i]), mcc[i], atol=1e-12)
    return dict(mcc=mcc, auroc=auroc, ap=ap, sensitivity=sen, specificity=spe,
                bacc=(sen+spe)/2, accuracy=(tp+tn)/(positives+negatives),
                tp=tp, fn=fn, tn=tn, fp=fp)


def interval(samples):
    return np.quantile(samples[1:], [.025, .975]).tolist()


def point_table(datasets, split, group, labels):
    rows = []
    for model, metrics_by_name in datasets.items():
        row = dict(split=split, identity=group, model=model, n=len(labels), positive_n=int(labels.sum()))
        for name, values in metrics_by_name.items():
            row[name] = int(values[0]) if name in ("tp", "fn", "tn", "fp") else float(values[0])
            if name not in ("tp", "fn", "tn", "fp"):
                row[f"{name}_lo95"], row[f"{name}_hi95"] = interval(values)
        rows.append(row)
    return rows
