"""Cross-Validated Modeling, Baseline Comparison, and Submission Utilities.

Implements deterministic pure-Python models (RidgeRegressor,
GradientBoostedTreesRegressor, LogisticBinaryClassifier, WeightedBlendEnsemble)
with optional NumPy linear algebra acceleration and an optional LightGBMAdapter.

Provides an end-to-end ablation evaluator (Tabular Baseline vs. Audio-Only vs.
Full Multimodal Engineered Ensemble) under strict speaker/student GroupKFold,
computing R-squared (DrivenData primary leaderboard metric), RMSE, MAE,
Pearson r, Spearman rho, out-of-fold permutation feature importance, and
baseline residual correlations for MIT scientific write-ups.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .tabular_features import LeakageSafeFeatureEngineer, StrictGroupKFold

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

try:
    import lightgbm as _lgb  # type: ignore
except ImportError:  # pragma: no cover
    _lgb = None


# ---------------------------------------------------------------------------
# Metrics (R^2 is the primary DrivenData / MIT leaderboard metric)
# ---------------------------------------------------------------------------

def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must have equal non-zero length")
    mean_y = sum(y_true) / n
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must have equal non-zero length")
    return math.sqrt(sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n)


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must have equal non-zero length")
    return sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / n


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    denom = dx * dy
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def _average_ranks(vals: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_r(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    return pearson_r(_average_ranks(x), _average_ranks(y))


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure Python."""
    pos = [s for y, s in zip(y_true, y_score) if y >= 1]
    neg = [s for y, s in zip(y_true, y_score) if y <= 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    return {
        "r2": round(r2_score(y_true, y_pred), 6),
        "rmse": round(rmse(y_true, y_pred), 6),
        "mae": round(mae(y_true, y_pred), 6),
        "pearson_r": round(pearson_r(y_true, y_pred), 6),
        "spearman_r": round(spearman_r(y_true, y_pred), 6),
    }


# ---------------------------------------------------------------------------
# Pure-Python (+ Optional NumPy / LightGBM) Models
# ---------------------------------------------------------------------------

def _solve_linear_pure(a: List[List[float]], b: List[float]) -> List[float]:
    """Gauss-Jordan elimination with partial pivoting for dense SPD systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            mat[col][col] += 1e-6
            pivot = col
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        inv_diag = 1.0 / diag
        for j in range(col, n + 1):
            mat[col][j] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            row_col = mat[col]
            row_r = mat[r]
            for j in range(col, n + 1):
                row_r[j] -= factor * row_col[j]
    return [mat[i][n] for i in range(n)]


class RidgeRegressor:
    """L2-regularized closed-form linear regression with unpenalized intercept."""

    def __init__(self, alpha: float = 15.0, use_numpy: Optional[bool] = None):
        self.alpha = float(alpha)
        self.use_numpy = use_numpy
        self.weights_: List[float] = []
        self.intercept_: float = 0.0
        self.x_mean_: List[float] = []

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> "RidgeRegressor":
        n = len(x)
        if n == 0:
            raise ValueError("Cannot fit RidgeRegressor on empty dataset")
        p = len(x[0])
        use_np = (_np is not None) if self.use_numpy is None else bool(self.use_numpy and _np is not None)

        if use_np:
            assert _np is not None
            xa = _np.asarray(x, dtype=_np.float64)
            ya = _np.asarray(y, dtype=_np.float64)
            xm = _np.mean(xa, axis=0)
            ym = float(_np.mean(ya))
            xc = xa - xm
            yc = ya - ym
            gram = xc.T @ xc + self.alpha * _np.eye(p, dtype=_np.float64)
            rhs = xc.T @ yc
            w = _np.linalg.solve(gram, rhs)
            self.weights_ = [float(v) for v in w]
            self.x_mean_ = [float(v) for v in xm]
            self.intercept_ = ym
            return self

        xm_list = [sum(row[j] for row in x) / n for j in range(p)]
        ym_val = sum(y) / n
        xc_rows = [[row[j] - xm_list[j] for j in range(p)] for row in x]
        yc_vals = [yv - ym_val for yv in y]

        gram_mat = [[0.0] * p for _ in range(p)]
        rhs_vec = [0.0] * p
        for i in range(n):
            ri = xc_rows[i]
            yi = yc_vals[i]
            for j in range(p):
                rij = ri[j]
                rhs_vec[j] += rij * yi
                row_g = gram_mat[j]
                for k in range(j, p):
                    row_g[k] += rij * ri[k]
        for j in range(p):
            gram_mat[j][j] += self.alpha
            for k in range(j + 1, p):
                gram_mat[k][j] = gram_mat[j][k]

        self.weights_ = _solve_linear_pure(gram_mat, rhs_vec)
        self.x_mean_ = xm_list
        self.intercept_ = ym_val
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> List[float]:
        preds: List[float] = []
        w = self.weights_
        xm = self.x_mean_
        b = self.intercept_
        for row in x:
            val = b + sum((row[j] - xm[j]) * w[j] for j in range(len(w)))
            preds.append(val)
        return preds

    @property
    def feature_importances_(self) -> List[float]:
        total = sum(abs(w) for w in self.weights_)
        if total <= 1e-12:
            return [0.0] * len(self.weights_)
        return [abs(w) / total for w in self.weights_]


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


class GradientBoostedTreesRegressor:
    """Pure-Python L2-regularized Gradient Boosted Regression Trees (depth 1-2).

    Uses quantile candidate split thresholds, row subsampling, L2 leaf shrinkage,
    and tracks exact gain-based feature importances without external dependencies.
    """

    def __init__(
        self,
        n_estimators: int = 75,
        learning_rate: float = 0.06,
        max_depth: int = 2,
        l2_reg: float = 3.0,
        min_samples_leaf: int = 5,
        n_bins: int = 10,
        subsample: float = 0.85,
        random_state: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.l2_reg = float(l2_reg)
        self.min_samples_leaf = int(min_samples_leaf)
        self.n_bins = int(n_bins)
        self.subsample = float(subsample)
        self.random_state = int(random_state)
        self.init_pred_: float = 0.0
        self.trees_: List[_TreeNode] = []
        self.feature_gains_: List[float] = []
        self.n_features_: int = 0

    def _build_thresholds(self, cols: List[List[float]]) -> List[List[float]]:
        thresholds: List[List[float]] = []
        for col in cols:
            uniq = sorted(set(col))
            if len(uniq) <= 1:
                thresholds.append([])
                continue
            if len(uniq) <= self.n_bins + 1:
                mids = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
                thresholds.append(mids)
            else:
                mids = []
                for b in range(1, self.n_bins + 1):
                    idx = int(round(b * (len(uniq) - 1) / (self.n_bins + 1)))
                    mids.append(uniq[idx])
                thresholds.append(sorted(set(mids)))
        return thresholds

    def _fit_node(
        self,
        cols: List[List[float]],
        residuals: List[float],
        indices: List[int],
        thresholds: List[List[float]],
        depth: int,
    ) -> _TreeNode:
        n_node = len(indices)
        sum_r = sum(residuals[i] for i in indices)
        leaf_val = sum_r / (n_node + self.l2_reg)

        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf:
            return _TreeNode(is_leaf=True, value=leaf_val)

        parent_score = (sum_r * sum_r) / (n_node + self.l2_reg)
        best_gain = 1e-9
        best_feat = -1
        best_thresh = 0.0

        for f_idx in range(self.n_features_):
            col = cols[f_idx]
            cand_thresh = thresholds[f_idx]
            if not cand_thresh:
                continue
            for thresh in cand_thresh:
                l_sum = 0.0
                l_cnt = 0
                for idx in indices:
                    if col[idx] <= thresh:
                        l_sum += residuals[idx]
                        l_cnt += 1
                r_cnt = n_node - l_cnt
                if l_cnt < self.min_samples_leaf or r_cnt < self.min_samples_leaf:
                    continue
                r_sum = sum_r - l_sum
                gain = (
                    (l_sum * l_sum) / (l_cnt + self.l2_reg)
                    + (r_sum * r_sum) / (r_cnt + self.l2_reg)
                    - parent_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f_idx
                    best_thresh = thresh

        if best_feat < 0:
            return _TreeNode(is_leaf=True, value=leaf_val)

        self.feature_gains_[best_feat] += best_gain
        col_best = cols[best_feat]
        left_idx = [i for i in indices if col_best[i] <= best_thresh]
        right_idx = [i for i in indices if col_best[i] > best_thresh]

        left_node = self._fit_node(cols, residuals, left_idx, thresholds, depth + 1)
        right_node = self._fit_node(cols, residuals, right_idx, thresholds, depth + 1)
        return _TreeNode(
            is_leaf=False,
            value=leaf_val,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=left_node,
            right=right_node,
        )

    @staticmethod
    def _predict_node(node: _TreeNode, row: Sequence[float]) -> float:
        cur = node
        while not cur.is_leaf:
            if row[cur.feature_idx] <= cur.threshold:
                assert cur.left is not None
                cur = cur.left
            else:
                assert cur.right is not None
                cur = cur.right
        return cur.value

    def fit(
        self,
        x: Sequence[Sequence[float]],
        y: Sequence[float],
    ) -> "GradientBoostedTreesRegressor":
        n = len(x)
        if n == 0:
            raise ValueError("Cannot fit GradientBoostedTreesRegressor on empty dataset")
        self.n_features_ = len(x[0])
        self.init_pred_ = sum(y) / n
        self.trees_ = []
        self.feature_gains_ = [0.0] * self.n_features_

        cols = [[x[i][f] for i in range(n)] for f in range(self.n_features_)]
        thresholds = self._build_thresholds(cols)

        preds = [self.init_pred_] * n
        rng = random.Random(self.random_state)
        all_idx = list(range(n))
        sub_n = max(min(n, 2 * self.min_samples_leaf), int(round(n * self.subsample)))

        for _ in range(self.n_estimators):
            residuals = [y[i] - preds[i] for i in range(n)]
            if sub_n < n:
                sample_idx = rng.sample(all_idx, sub_n)
            else:
                sample_idx = all_idx
            tree = self._fit_node(cols, residuals, sample_idx, thresholds, depth=0)
            self.trees_.append(tree)
            lr = self.learning_rate
            for i in range(n):
                preds[i] += lr * self._predict_node(tree, x[i])
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> List[float]:
        out: List[float] = []
        lr = self.learning_rate
        base = self.init_pred_
        for row in x:
            val = base
            for tree in self.trees_:
                val += lr * self._predict_node(tree, row)
            out.append(val)
        return out

    @property
    def feature_importances_(self) -> List[float]:
        total = sum(self.feature_gains_)
        if total <= 1e-12:
            return [0.0] * self.n_features_
        return [g / total for g in self.feature_gains_]


class LogisticBinaryClassifier:
    """Pure-Python L2-regularized Logistic Regression for reading-risk screening."""

    def __init__(self, l2_reg: float = 1.0, lr: float = 0.15, max_iter: int = 300):
        self.l2_reg = float(l2_reg)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.weights_: List[float] = []
        self.bias_: float = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            ez = math.exp(-min(z, 40.0))
            return 1.0 / (1.0 + ez)
        ez = math.exp(max(z, -40.0))
        return ez / (1.0 + ez)

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticBinaryClassifier":
        n = len(x)
        if n == 0:
            raise ValueError("Cannot fit LogisticBinaryClassifier on empty dataset")
        p = len(x[0])
        w = [0.0] * p
        b = 0.0
        inv_n = 1.0 / n
        for _ in range(self.max_iter):
            gw = [0.0] * p
            gb = 0.0
            for i in range(n):
                row = x[i]
                z = b + sum(w[j] * row[j] for j in range(p))
                err = self._sigmoid(z) - float(y[i])
                gb += err
                for j in range(p):
                    gw[j] += err * row[j]
            b -= self.lr * (gb * inv_n)
            for j in range(p):
                w[j] -= self.lr * (gw[j] * inv_n + self.l2_reg * inv_n * w[j])
        self.weights_ = w
        self.bias_ = b
        return self

    def predict_proba(self, x: Sequence[Sequence[float]]) -> List[float]:
        p = len(self.weights_)
        return [
            self._sigmoid(self.bias_ + sum(self.weights_[j] * row[j] for j in range(p)))
            for row in x
        ]

    def predict(self, x: Sequence[Sequence[float]], threshold: float = 0.5) -> List[int]:
        return [1 if prob >= threshold else 0 for prob in self.predict_proba(x)]


class LightGBMAdapter:
    """Optional LightGBM wrapper with deterministic pure-Python fallback."""

    is_available: bool = _lgb is not None

    def __init__(self, random_state: int = 42, **kwargs: Any):
        self.random_state = random_state
        self.kwargs = kwargs
        self._model: Any = None
        self.used_backend_: str = "lightgbm" if _lgb is not None else "pure_python_gbt"

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> "LightGBMAdapter":
        if _lgb is not None:
            params = {
                "n_estimators": 120,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 8,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "reg_lambda": 3.0,
                "random_state": self.random_state,
                "verbose": -1,
            }
            params.update(self.kwargs)
            self._model = _lgb.LGBMRegressor(**params)
            self._model.fit(x, y)
            self.used_backend_ = "lightgbm"
        else:
            self._model = GradientBoostedTreesRegressor(
                n_estimators=int(self.kwargs.get("n_estimators", 75)),
                learning_rate=float(self.kwargs.get("learning_rate", 0.06)),
                max_depth=2,
                l2_reg=float(self.kwargs.get("reg_lambda", 3.0)),
                random_state=self.random_state,
            )
            self._model.fit(x, y)
            self.used_backend_ = "pure_python_gbt"
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> List[float]:
        preds = self._model.predict(x)
        return [float(v) for v in preds]

    @property
    def feature_importances_(self) -> List[float]:
        raw = [float(v) for v in self._model.feature_importances_]
        total = sum(raw)
        if total <= 1e-12:
            return [0.0] * len(raw)
        return [v / total for v in raw]


class WeightedBlendEnsemble:
    """Simplex-optimized convex blend of regression models minimizing OOF MSE."""

    def __init__(self, step: float = 0.05):
        self.step = step
        self.weights_: List[float] = []

    def fit_weights(
        self,
        pred_lists: Sequence[Sequence[float]],
        y_true: Sequence[float],
    ) -> List[float]:
        m = len(pred_lists)
        if m == 0:
            raise ValueError("pred_lists cannot be empty")
        if m == 1:
            self.weights_ = [1.0]
            return self.weights_

        steps = max(2, int(round(1.0 / self.step)))
        best_r2 = -1e18
        best_w = [1.0 / m] * m

        if m == 2:
            for k in range(steps + 1):
                w0 = k / steps
                w1 = 1.0 - w0
                blend = [w0 * a + w1 * b for a, b in zip(pred_lists[0], pred_lists[1])]
                score = r2_score(y_true, blend)
                if score > best_r2:
                    best_r2 = score
                    best_w = [round(w0, 4), round(w1, 4)]
        else:
            # General simplex coordinate search for 3+ models
            w = [1.0 / m] * m
            best_w = w[:]
            blend = [
                sum(w[j] * pred_lists[j][i] for j in range(m))
                for i in range(len(y_true))
            ]
            best_r2 = r2_score(y_true, blend)
            for _ in range(3):
                for j in range(m):
                    for k in range(m):
                        if j == k:
                            continue
                        cand = best_w[:]
                        if cand[k] >= self.step:
                            cand[j] += self.step
                            cand[k] -= self.step
                            blend_c = [
                                sum(cand[idx] * pred_lists[idx][i] for idx in range(m))
                                for i in range(len(y_true))
                            ]
                            sc = r2_score(y_true, blend_c)
                            if sc > best_r2:
                                best_r2 = sc
                                best_w = [round(v, 4) for v in cand]

        self.weights_ = best_w
        return best_w

    def blend(self, pred_lists: Sequence[Sequence[float]]) -> List[float]:
        if len(pred_lists) != len(self.weights_):
            raise ValueError("Number of prediction lists does not match fitted weights")
        n = len(pred_lists[0])
        return [
            sum(self.weights_[j] * pred_lists[j][i] for j in range(len(self.weights_)))
            for i in range(n)
        ]


# ---------------------------------------------------------------------------
# Cross-Validated Ablation Pipeline (Baseline vs Audio-Only vs Full Ensemble)
# ---------------------------------------------------------------------------

@dataclass
class ModeCVResult:
    mode: str
    metrics: Dict[str, float]
    fold_r2: List[float]
    oof_predictions: List[float]
    ridge_r2: float
    gbt_r2: float
    blend_weights: Dict[str, float]
    feature_names: List[str]
    gain_importance: List[Tuple[str, float]] = field(default_factory=list)
    test_predictions: Optional[List[float]] = None


@dataclass
class EvaluationReport:
    n_students: int
    n_splits: int
    backend_tree_engine: str
    baseline: ModeCVResult
    audio_only: ModeCVResult
    full_multimodal: ModeCVResult
    delta_r2_over_baseline: float
    delta_rmse_over_baseline: float
    permutation_importance: List[Dict[str, float]]
    residual_correlations: List[Dict[str, Any]]
    student_ids: List[str]
    y_true: List[float]
    test_student_ids: List[str] = field(default_factory=list)
    test_predictions: List[float] = field(default_factory=list)


def _run_cv_for_mode(
    train_rows: Sequence[Dict[str, Any]],
    y_true: Sequence[float],
    splits: Sequence[Tuple[List[int], List[int]]],
    mode: str,
    ridge_alpha: float = 20.0,
    gbt_estimators: int = 75,
    test_rows: Optional[Sequence[Dict[str, Any]]] = None,
    compute_permutation: bool = False,
    random_state: int = 42,
) -> Tuple[ModeCVResult, List[Dict[str, Any]]]:
    n = len(train_rows)
    oof_ridge = [0.0] * n
    oof_gbt = [0.0] * n
    fold_assignments = [0] * n

    test_ridge_accum = [0.0] * len(test_rows) if test_rows else []
    test_gbt_accum = [0.0] * len(test_rows) if test_rows else []

    gain_accum: Dict[str, float] = {}
    perm_accum: Dict[str, List[float]] = {}
    last_feature_names: List[str] = []

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        tr_rows = [train_rows[i] for i in tr_idx]
        va_rows = [train_rows[i] for i in va_idx]
        y_tr = [y_true[i] for i in tr_idx]
        y_va = [y_true[i] for i in va_idx]

        eng = LeakageSafeFeatureEngineer(mode=mode)
        x_tr = eng.fit_transform(tr_rows, standardize=True)
        x_va = eng.transform(va_rows, standardize=True)
        last_feature_names = eng.feature_names_

        ridge = RidgeRegressor(alpha=ridge_alpha)
        ridge.fit(x_tr, y_tr)
        p_ridge = ridge.predict(x_va)

        tree_model = LightGBMAdapter(
            random_state=random_state + fold_id,
            n_estimators=gbt_estimators,
            learning_rate=0.06,
            reg_lambda=3.0,
        )
        tree_model.fit(x_tr, y_tr)
        p_gbt = tree_model.predict(x_va)

        for local_i, global_i in enumerate(va_idx):
            oof_ridge[global_i] = p_ridge[local_i]
            oof_gbt[global_i] = p_gbt[local_i]
            fold_assignments[global_i] = fold_id

        # Accumulate combined model feature importance
        r_imp = ridge.feature_importances_
        g_imp = tree_model.feature_importances_
        for j, fname in enumerate(eng.feature_names_):
            gain_accum[fname] = gain_accum.get(fname, 0.0) + 0.5 * (r_imp[j] + g_imp[j])

        # Out-of-fold permutation importance (evaluated strictly on val fold)
        if compute_permutation:
            base_blend_va = [0.5 * a + 0.5 * b for a, b in zip(p_ridge, p_gbt)]
            base_r2_va = r2_score(y_va, base_blend_va)
            rng_p = random.Random(random_state + 1000 + fold_id)
            n_va = len(x_va)
            for j, fname in enumerate(eng.feature_names_):
                col_vals = [x_va[i][j] for i in range(n_va)]
                shuffled = col_vals[:]
                rng_p.shuffle(shuffled)
                x_va_perm = [row[:] for row in x_va]
                for i in range(n_va):
                    x_va_perm[i][j] = shuffled[i]
                pr_p = ridge.predict(x_va_perm)
                pg_p = tree_model.predict(x_va_perm)
                pb_p = [0.5 * a + 0.5 * b for a, b in zip(pr_p, pg_p)]
                drop = base_r2_va - r2_score(y_va, pb_p)
                perm_accum.setdefault(fname, []).append(drop)

        if test_rows:
            x_te = eng.transform(test_rows, standardize=True)
            tr_p = ridge.predict(x_te)
            tg_p = tree_model.predict(x_te)
            for i in range(len(test_rows)):
                test_ridge_accum[i] += tr_p[i] / len(splits)
                test_gbt_accum[i] += tg_p[i] / len(splits)

    # Nested leave-one-fold-out blend weight optimization (zero blend leakage!)
    oof_blend = [0.0] * n
    fold_r2_scores: List[float] = []
    for fold_id, (_, va_idx) in enumerate(splits):
        other_idx = [i for i in range(n) if fold_assignments[i] != fold_id]
        blender_inner = WeightedBlendEnsemble(step=0.05)
        blender_inner.fit_weights(
            [[oof_ridge[i] for i in other_idx], [oof_gbt[i] for i in other_idx]],
            [y_true[i] for i in other_idx],
        )
        va_blend = blender_inner.blend(
            [[oof_ridge[i] for i in va_idx], [oof_gbt[i] for i in va_idx]]
        )
        for local_i, global_i in enumerate(va_idx):
            oof_blend[global_i] = va_blend[local_i]
        fold_r2_scores.append(round(r2_score([y_true[i] for i in va_idx], va_blend), 6))

    # Fit final blend weights on full OOF strictly for test-set ensembling
    final_blender = WeightedBlendEnsemble(step=0.05)
    final_w = final_blender.fit_weights([oof_ridge, oof_gbt], y_true)
    test_preds = (
        final_blender.blend([test_ridge_accum, test_gbt_accum])
        if test_rows
        else None
    )

    n_splits = len(splits)
    gain_sorted = sorted(
        [(k, round(v / n_splits, 6)) for k, v in gain_accum.items()],
        key=lambda kv: kv[1],
        reverse=True,
    )

    perm_summary: List[Dict[str, Any]] = []
    if compute_permutation:
        for fname, drops in perm_accum.items():
            mean_drop = sum(drops) / len(drops)
            std_drop = math.sqrt(
                sum((d - mean_drop) ** 2 for d in drops) / max(len(drops), 1)
            )
            perm_summary.append(
                {
                    "feature": fname,
                    "mean_r2_drop": round(mean_drop, 6),
                    "std_r2_drop": round(std_drop, 6),
                }
            )
        perm_summary.sort(key=lambda d: d["mean_r2_drop"], reverse=True)

    result = ModeCVResult(
        mode=mode,
        metrics=compute_regression_metrics(y_true, oof_blend),
        fold_r2=fold_r2_scores,
        oof_predictions=oof_blend,
        ridge_r2=round(r2_score(y_true, oof_ridge), 6),
        gbt_r2=round(r2_score(y_true, oof_gbt), 6),
        blend_weights={"ridge": final_w[0], "gbt": final_w[1]},
        feature_names=last_feature_names,
        gain_importance=gain_sorted,
        test_predictions=test_preds,
    )
    return result, perm_summary


def evaluate_baseline_vs_engineered(
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Optional[Sequence[Dict[str, Any]]] = None,
    n_splits: int = 5,
    ridge_alpha: float = 20.0,
    gbt_estimators: int = 75,
    random_state: int = 42,
) -> EvaluationReport:
    """Run strict GroupKFold ablation: Tabular Baseline vs Audio-Only vs Full Ensemble."""
    if not train_rows:
        raise ValueError("train_rows cannot be empty")
    y_true = [float(r["target_score"]) for r in train_rows]
    groups = [str(r.get("group_id", r["student_id"])) for r in train_rows]
    student_ids = [str(r["student_id"]) for r in train_rows]

    splitter = StrictGroupKFold(n_splits=n_splits)
    splits = splitter.split(groups=groups, y=y_true)

    baseline_res, _ = _run_cv_for_mode(
        train_rows,
        y_true,
        splits,
        mode="baseline",
        ridge_alpha=max(2.0, ridge_alpha * 0.25),
        gbt_estimators=gbt_estimators,
        test_rows=None,
        compute_permutation=False,
        random_state=random_state,
    )
    audio_res, _ = _run_cv_for_mode(
        train_rows,
        y_true,
        splits,
        mode="audio_only",
        ridge_alpha=ridge_alpha,
        gbt_estimators=gbt_estimators,
        test_rows=None,
        compute_permutation=False,
        random_state=random_state + 100,
    )
    full_res, perm_importance = _run_cv_for_mode(
        train_rows,
        y_true,
        splits,
        mode="full",
        ridge_alpha=ridge_alpha,
        gbt_estimators=gbt_estimators,
        test_rows=test_rows,
        compute_permutation=True,
        random_state=random_state + 200,
    )

    # Residual correlation analysis: which speech features predict what the
    # traditional screening baseline missed? (y_true - y_hat_baseline)
    residuals = [yt - yb for yt, yb in zip(y_true, baseline_res.oof_predictions)]
    eng_full = LeakageSafeFeatureEngineer(mode="full")
    x_full_raw = eng_full.fit_transform(train_rows, standardize=False)
    residual_corrs: List[Dict[str, Any]] = []
    for j, fname in enumerate(eng_full.feature_names_):
        if not (
            fname.startswith("ac_")
            or fname.startswith("task_")
            or fname.startswith("contrast_")
            or fname.startswith("inter_")
            or fname.startswith("cohort_z_ac_")
        ):
            continue
        col_vals = [x_full_raw[i][j] for i in range(len(train_rows))]
        pr = pearson_r(col_vals, residuals)
        sr = spearman_r(col_vals, residuals)
        residual_corrs.append(
            {
                "feature": fname,
                "pearson_r_with_baseline_residual": round(pr, 6),
                "spearman_r_with_baseline_residual": round(sr, 6),
                "abs_pearson_r": round(abs(pr), 6),
            }
        )
    residual_corrs.sort(key=lambda d: d["abs_pearson_r"], reverse=True)

    delta_r2 = round(full_res.metrics["r2"] - baseline_res.metrics["r2"], 6)
    delta_rmse = round(baseline_res.metrics["rmse"] - full_res.metrics["rmse"], 6)

    return EvaluationReport(
        n_students=len(train_rows),
        n_splits=n_splits,
        backend_tree_engine="lightgbm" if LightGBMAdapter.is_available else "pure_python_gbt",
        baseline=baseline_res,
        audio_only=audio_res,
        full_multimodal=full_res,
        delta_r2_over_baseline=delta_r2,
        delta_rmse_over_baseline=delta_rmse,
        permutation_importance=perm_importance,
        residual_correlations=residual_corrs,
        student_ids=student_ids,
        y_true=y_true,
        test_student_ids=[str(r["student_id"]) for r in test_rows] if test_rows else [],
        test_predictions=full_res.test_predictions or [],
    )


# ---------------------------------------------------------------------------
# Submission CSV Writer & Validator
# ---------------------------------------------------------------------------

def write_submission_csv(
    output_path: str | Path,
    student_ids: Sequence[str],
    predictions: Sequence[float],
    id_col: str = "student_id",
    target_col: str = "predicted_reading_score",
) -> Path:
    if len(student_ids) != len(predictions):
        raise ValueError("student_ids and predictions must have the same length")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([id_col, target_col])
        for sid, pred in zip(student_ids, predictions):
            if not math.isfinite(pred):
                raise ValueError(f"Non-finite prediction for {sid}: {pred}")
            writer.writerow([str(sid), f"{float(pred):.6f}"])
    return out


def validate_submission_csv(
    csv_path: str | Path,
    expected_ids: Optional[Sequence[str]] = None,
    id_col: str = "student_id",
    target_col: str = "predicted_reading_score",
    min_val: float = 0.0,
    max_val: float = 250.0,
) -> Dict[str, Any]:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Submission CSV not found: {path}")

    ids: List[str] = []
    preds: List[float] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != [id_col, target_col]:
            raise ValueError(
                f"Invalid header {reader.fieldnames}; expected {[id_col, target_col]}"
            )
        for row_num, row in enumerate(reader, start=2):
            sid = (row.get(id_col) or "").strip()
            raw_val = (row.get(target_col) or "").strip()
            if not sid:
                raise ValueError(f"Empty {id_col} at line {row_num}")
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite prediction at line {row_num}: {raw_val}")
            if not (min_val <= val <= max_val):
                raise ValueError(
                    f"Prediction out of bounds [{min_val}, {max_val}] at line {row_num}: {val}"
                )
            ids.append(sid)
            preds.append(val)

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate student_ids detected in submission CSV")
    if expected_ids is not None and ids != [str(x) for x in expected_ids]:
        raise ValueError("Submission student_ids do not exactly match expected ID order")

    return {
        "valid": True,
        "rows": len(ids),
        "pred_min": round(min(preds), 4) if preds else 0.0,
        "pred_max": round(max(preds), 4) if preds else 0.0,
        "pred_mean": round(sum(preds) / len(preds), 4) if preds else 0.0,
    }
