"""CART classification implemented with NumPy."""
from dataclasses import dataclass

from copy import deepcopy

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted


@dataclass
class _Node:
    counts: np.ndarray
    impurity: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def weight(self):
        return self.counts.sum()

    @property
    def leaf(self):
        return self.left is None


def _gini(counts):
    probabilities = counts / counts.sum(axis=-1, keepdims=True)
    return np.maximum(0.0, 1 - np.square(probabilities).sum(axis=-1))


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Binary-split classification tree with weighted Gini and optional pruning."""

    def __init__(
        self, *, max_depth=None, min_samples_leaf=1, min_samples_split=2,
        class_weight=None, ccp_alpha=0.0, random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    @staticmethod
    def _matrix(X):
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise ValueError("X must be a two-dimensional matrix of finite numbers.")
        return matrix

    @staticmethod
    def _best_split(X, y, weights, n_classes, min_leaf, feature_order):
        best_risk = np.inf
        best = None
        n_rows = len(y)
        total = np.bincount(y, weights=weights, minlength=n_classes)
        for feature in feature_order:
            column = X[:, feature]
            if column.min() == column.max():
                continue
            order = np.argsort(column, kind="stable")
            values = column[order]
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= min_leaf) & (cuts <= n_rows - min_leaf)]
            if not len(cuts):
                continue
            sorted_labels = y[order]
            sorted_weights = weights[order]
            cumulative = np.empty((len(cuts), n_classes))
            for label in range(n_classes):
                mass = np.where(sorted_labels == label, sorted_weights, 0.0)
                cumulative[:, label] = mass.cumsum()[cuts - 1]
            right = np.maximum(0.0, total - cumulative)
            left_weight = cumulative.sum(axis=1)
            right_weight = right.sum(axis=1)
            valid = (left_weight > 0) & (right_weight > 0)
            risk = np.full(len(cuts), np.inf)
            risk[valid] = (
                left_weight[valid] * _gini(cumulative[valid])
                + right_weight[valid] * _gini(right[valid])
            )
            index = risk.argmin()
            if risk[index] < best_risk:
                cut = cuts[index]
                low, high = values[cut - 1], values[cut]
                threshold = low / 2 + high / 2
                if threshold >= high:
                    threshold = low
                best_risk = risk[index]
                best = int(feature), threshold
        return best, best_risk

    def fit(self, X, y):
        matrix = self._matrix(X)
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(matrix) or not len(labels):
            raise ValueError("y must contain one label for each row of X.")
        for name, value, minimum in (
            ("min_samples_leaf", self.min_samples_leaf, 1),
            ("min_samples_split", self.min_samples_split, 2),
        ):
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None.")
        if not np.isfinite(self.ccp_alpha) or self.ccp_alpha < 0:
            raise ValueError("ccp_alpha must be finite and nonnegative.")

        classes, encoded, frequencies = np.unique(labels, return_inverse=True, return_counts=True)
        if self.class_weight == "balanced":
            class_weights = len(labels) / (len(classes) * frequencies)
        elif self.class_weight is None:
            class_weights = np.ones(len(classes))
        elif isinstance(self.class_weight, dict):
            class_weights = np.array([self.class_weight.get(label, 1.0) for label in classes], dtype=float)
        else:
            raise ValueError("class_weight must be None, 'balanced', or a dictionary.")
        if not np.isfinite(class_weights).all() or (class_weights <= 0).any():
            raise ValueError("Class weights must be finite and positive.")

        self.classes_ = classes
        self.n_features_in_ = matrix.shape[1]
        self._input_columns = list(X.columns) if hasattr(X, "columns") else None
        self._feature_names = self._input_columns or [f"x{i}" for i in range(self.n_features_in_)]
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._grow(matrix, encoded, class_weights[encoded], rng)
        if self.ccp_alpha > 0:
            self._pruning_path(self.root_, stop_alpha=self.ccp_alpha)
        return self

    def _grow(self, X, y, weights, rng):
        n_classes = len(self.classes_)
        counts = np.bincount(y, weights=weights, minlength=n_classes)
        root = _Node(counts, float(_gini(counts)))
        pending = [(root, np.arange(len(y)), 0)]
        minimum = max(self.min_samples_split, 2 * self.min_samples_leaf)

        while pending:
            node, rows, depth = pending.pop()
            if (node.impurity <= 1e-14 or len(rows) < minimum
                    or (self.max_depth is not None and depth >= self.max_depth)):
                continue
            features = rng.permutation(self.n_features_in_)
            split, risk = self._best_split(
                X[rows], y[rows], weights[rows], n_classes, self.min_samples_leaf, features,
            )
            if split is None or risk > node.weight * node.impurity + 1e-12:
                continue
            feature, threshold = split
            left_mask = X[rows, feature] <= threshold
            left_rows, right_rows = rows[left_mask], rows[~left_mask]
            node.feature, node.threshold = feature, threshold
            children = []
            for child_rows in (left_rows, right_rows):
                mass = np.bincount(y[child_rows], weights=weights[child_rows], minlength=n_classes)
                child = _Node(mass, float(_gini(mass)))
                children.append(child)
                pending.append((child, child_rows, depth + 1))
            node.left, node.right = children
        return root

    def predict_proba(self, X):
        check_is_fitted(self, "root_")
        matrix = self._matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features from the training data.")
        if self._input_columns is not None and hasattr(X, "columns") and list(X.columns) != self._input_columns:
            raise ValueError("X columns must match the feature order used in fit.")
        result = np.empty((len(matrix), len(self.classes_)))
        pending = [(self.root_, np.arange(len(matrix)))]
        while pending:
            node, rows = pending.pop()
            if not len(rows):
                continue
            if node.leaf:
                result[rows] = node.counts / node.weight
            else:
                left = matrix[rows, node.feature] <= node.threshold
                pending.append((node.left, rows[left]))
                pending.append((node.right, rows[~left]))
        return result

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def tune(self, X, y, param_grid, *, cv=5, groups=None, scoring="f1_macro"):
        """Cross-validate on development data, then refit on X and y."""
        if isinstance(cv, int):
            splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
            cv = splitter(n_splits=cv, shuffle=True, random_state=self.random_state)
        search = GridSearchCV(self, param_grid, cv=cv, scoring=scoring, refit=False, error_score="raise")
        search.fit(X, y, groups=groups)
        self.set_params(**search.best_params_)
        self.fit(X, y)
        self.best_params_ = search.best_params_
        self.best_score_ = search.best_score_
        return self

    def save(self, path):
        check_is_fitted(self, "root_")
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        """Load a joblib model from a trusted file."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("The file does not contain a DecisionTree.")
        return model

    def evaluate(self, X, y):
        y = np.asarray(y)
        probabilities = self.predict_proba(X)
        predictions = self.classes_[probabilities.argmax(axis=1)]
        labels = self.classes_
        if not np.isin(y, labels).all():
            raise ValueError("y contains a label absent from the training data.")
        matrix = confusion_matrix(y, predictions, labels=labels)
        binary = len(labels) == 2
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, predictions, labels=labels, average="binary" if binary else "macro",
            pos_label=labels[-1] if binary else 1, zero_division=0,
        )
        tp = matrix.diagonal()
        fp = matrix.sum(axis=0) - tp
        fn = matrix.sum(axis=1) - tp
        tn = matrix.sum() - tp - fp - fn
        p, r, f, support = precision_recall_fscore_support(
            y, predictions, labels=labels, zero_division=0,
        )
        by_class = {
            label: dict(tp=int(t), fp=int(b), fn=int(c), tn=int(d),
                        precision=float(e), recall=float(h), f1=float(i), support=int(j))
            for label, t, b, c, d, e, h, i, j in zip(labels, tp, fp, fn, tn, p, r, f, support)
        }
        auc = None
        if len(labels) >= 2 and len(np.unique(y)) == len(labels):
            auc = roc_auc_score(y == labels[-1], probabilities[:, -1]) if binary else roc_auc_score(
                y, probabilities, labels=labels, multi_class="ovr", average="macro",
            )
        result = dict(accuracy=accuracy_score(y, predictions), precision=precision, recall=recall,
                      f1=f1, roc_auc=auc, labels=labels.tolist(), confusion_matrix=matrix,
                      per_class=by_class)
        if binary:
            result.update(tp=int(tp[-1]), fp=int(fp[-1]), fn=int(fn[-1]), tn=int(tn[-1]))
        return result

    def get_depth(self):
        return max(depth for _, depth in self._walk())

    def get_n_leaves(self):
        return sum(node.leaf for node, _ in self._walk())

    def _walk(self):
        check_is_fitted(self, "root_")
        pending = [(self.root_, 0)]
        while pending:
            node, depth = pending.pop()
            yield node, depth
            if not node.leaf:
                pending.extend([(node.right, depth + 1), (node.left, depth + 1)])

    def get_rules(self, max_depth=None):
        check_is_fitted(self, "root_")
        lines = []

        def render(node, depth):
            indent = "    " * depth
            if node.leaf:
                label = self.classes_.tolist()[node.counts.argmax()]
                lines.append(f"{indent}return {label!r}")
            elif max_depth is not None and depth >= max_depth:
                lines.append(f"{indent}...")
            else:
                lines.append(f"{indent}if {self._feature_names[node.feature]} <= {node.threshold:.6g}:")
                render(node.left, depth + 1)
                lines.append(f"{indent}else:")
                render(node.right, depth + 1)

        render(self.root_, 0)
        return "\n".join(lines)

    def plot_tree(self, max_depth=3, *, ax=None):
        import matplotlib.pyplot as plt

        check_is_fitted(self, "root_")
        if ax is None:
            _, ax = plt.subplots(figsize=(13, 6))
        ax.set_axis_off()

        def render(node, depth, left, right, parent=None):
            x = (left + right) / 2
            point = (x, 1 - (depth + 1) / (max_depth + 2))
            if parent is not None:
                ax.plot([parent[0], x], [parent[1], point[1]], color="0.5", zorder=0)
            prediction = self.classes_[node.counts.argmax()]
            if node.leaf:
                text = str(prediction)
            elif depth == max_depth:
                text = f"{prediction}\n…"
            else:
                text = f"{self._feature_names[node.feature]} ≤ {node.threshold:.4g}"
                render(node.left, depth + 1, left, x, point)
                render(node.right, depth + 1, x, right, point)
            ax.text(*point, text, ha="center", va="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "0.6", "boxstyle": "round"})

        if not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer.")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        render(self.root_, 0, 0, 1)
        return ax

    def cost_complexity_path(self, X=None, y=None):
        """Return pruning steps for the fitted tree, or grow a fresh tree from X and y."""
        if X is None and y is None:
            check_is_fitted(self, "root_")
            return self._pruning_path(deepcopy(self.root_))
        if X is None or y is None:
            raise ValueError("Pass both X and y to grow a fresh tree.")
        model = self.__class__(**{**self.get_params(), "ccp_alpha": 0.0}).fit(X, y)
        return self._pruning_path(model.root_)

    @staticmethod
    def _pruning_path(root, stop_alpha=np.inf):
        alphas, impurities = [0.0], []
        weight = root.weight
        while True:
            candidates = []

            def subtree(node):
                risk = node.weight * node.impurity / weight
                if node.leaf:
                    return risk, 1
                left_risk, left_leaves = subtree(node.left)
                right_risk, right_leaves = subtree(node.right)
                leaf_risk, leaves = left_risk + right_risk, left_leaves + right_leaves
                candidates.append((max(0.0, (risk - leaf_risk) / (leaves - 1)), node))
                return leaf_risk, leaves

            risk, _ = subtree(root)
            impurities.append(risk)
            if not candidates:
                break
            alpha, node = min(candidates, key=lambda item: item[0])
            if alpha > stop_alpha:
                break
            node.left = node.right = None
            alphas.append(max(alphas[-1], alpha))
        return {"ccp_alphas": np.asarray(alphas), "impurities": np.asarray(impurities)}
