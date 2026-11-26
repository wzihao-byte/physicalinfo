"""Subject-held-out, physical-unit ridge readout with nested preprocessing."""
import numpy as np
import torch

ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


def template(y, label, phase, train, conditional):
    """Fit class or class/phase means, with class fallback for sparse phase bins."""
    classes = int(label.max()) + 1
    class_count = np.bincount(label[train], minlength=classes)
    if np.any(class_count == 0):
        raise ValueError("All actions must be represented in the training subjects.")
    class_sum = np.zeros((classes, y.shape[1]))
    np.add.at(class_sum, label[train], y[train])
    by_class = class_sum / class_count[:, None]
    base = by_class[label]
    if conditional == "C":
        return base
    stride = int(phase.max()) + 1
    code = label * stride + phase
    count = np.bincount(code[train], minlength=classes * stride)
    sums = np.zeros((len(count), y.shape[1]))
    np.add.at(sums, code[train], y[train])
    supported = count[code] >= 20
    base[supported] = sums[code[supported]] / count[code[supported], None]
    return base


def ridge_predictions(x, residual, train, test, device, alpha_ids=None):
    """Fit and evaluate all alphas, or one selected alpha per target column."""
    a, b = x[train], x[test]
    center = a.mean(0)
    sd = a.std(0, unbiased=False)
    keep = sd > torch.maximum(sd.median() * 0.01, sd.new_tensor(1e-8))
    a = ((a[:, keep] - center[keep]) / sd[keep]).contiguous()
    b = (b[:, keep] - center[keep]) / sd[keep]
    y = torch.as_tensor(residual[train], dtype=x.dtype, device=device)
    intercept = y.mean(0)
    if not a.shape[1]:
        count = len(ALPHAS) if alpha_ids is None else 1
        return intercept.expand(count, len(test), -1)
    gram = a.T @ a / len(train)
    cross = a.T @ (y - intercept) / len(train)
    regularization = x.new_tensor(ALPHAS)
    eye = torch.eye(a.shape[1], dtype=x.dtype, device=device)
    systems = gram + regularization[:, None, None] * eye
    weights = torch.linalg.solve(systems, cross.expand(len(ALPHAS), -1, -1))
    if alpha_ids is not None:
        cols = torch.arange(y.shape[1], device=device)
        weights = weights[alpha_ids, :, cols].T[None]
    return b @ weights + intercept


class FoldReadout:
    def __init__(self, prep, y, fold, templates, device):
        self.subject = prep["subject"]
        self.test = np.flatnonzero((self.subject - 1) % 5 == fold)
        self.train = np.flatnonzero((self.subject - 1) % 5 != fold)
        self.y = y
        self.device = device
        inner = prep["inner"][fold, self.subject]
        self.splits = [(self.train[inner[self.train] != k], self.train[inner[self.train] == k])
                       for k in range(4)]
        self.residuals = {}
        for name in templates:
            self.residuals[name] = [
                y - template(y, prep["label"], prep["phase_bin"], train, name)
                for train, _ in [*self.splits, (self.train, self.test)]
            ]

    def evaluate(self, features):
        x = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=self.device)
        cols = self.y.shape[1]
        errors = x.new_zeros((len(ALPHAS), cols * len(self.residuals)))
        grouped = [np.concatenate(rs, axis=1) for rs in zip(*self.residuals.values())]
        for (train, valid), residual in zip(self.splits, grouped):
            prediction = ridge_predictions(x, residual, train, valid, self.device)
            target = torch.as_tensor(residual[valid], dtype=x.dtype, device=self.device)
            errors += ((target - prediction) ** 2).sum(1)
        best = errors.argmin(0)
        residual = grouped[-1]
        prediction = ridge_predictions(x, residual, self.train, self.test, self.device, best)[0]
        error = residual[self.test] - prediction.cpu().numpy()
        best = best.cpu().numpy().reshape(-1, cols)
        output = {}
        for kind, (name, selected) in enumerate(zip(self.residuals, best)):
            sl = slice(kind * cols, (kind + 1) * cols)
            output[name] = {"alpha": np.asarray(ALPHAS)[selected].tolist(),
                            "subjects": self._subject_errors(residual[self.test, sl], error[:, sl])}
        return output

    def _subject_errors(self, base, error):
        rows = {}
        for subject in np.unique(self.subject[self.test]):
            mask = self.subject[self.test] == subject
            rows[str(subject)] = {"n": int(mask.sum()),
                                  "base_sse": (base[mask] ** 2).sum(0).tolist(),
                                  "sse": (error[mask] ** 2).sum(0).tolist()}
        return rows


def aggregate(rows):
    n = sum(row["n"] for row in rows)
    base = np.sum([row["base_sse"] for row in rows], axis=0)
    err = np.sum([row["sse"] for row in rows], axis=0)
    return {"rmse": np.sqrt(err / n).tolist(),
            "baseline_rmse": np.sqrt(base / n).tolist(),
            "r2_conditional": (1 - err / base).tolist()}
