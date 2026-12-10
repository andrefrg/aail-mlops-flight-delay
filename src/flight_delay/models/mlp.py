"""Train a small multilayer perceptron with PyTorch and serve with NumPy."""

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_sizes=(64, 32),
        epochs=10,
        batch_size=1024,
        learning_rate=0.001,
        class_weight=None,
        random_state=42,
    ):
        self.hidden_sizes = hidden_sizes
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        from threadpoolctl import threadpool_limits
        from torch import nn

        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        labels = np.asarray(y, dtype=str)
        classes, targets = np.unique(labels, return_inverse=True)
        targets = torch.from_numpy(targets.astype(np.int64, copy=False))
        class_weights = compute_class_weight(self.class_weight, classes=classes, y=labels)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
        input_sizes = [X.shape[1], *self.hidden_sizes]
        output_sizes = [*self.hidden_sizes, len(classes)]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            linear_layers = [nn.Linear(i, o) for i, o in zip(input_sizes, output_sizes)]
        layers = []
        for layer in linear_layers[:-1]:
            layers.extend([layer, nn.ReLU()])
        model = nn.Sequential(*layers, linear_layers[-1])
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        generator = np.random.default_rng(self.random_state)
        X = X.astype(np.float32, copy=False)
        with threadpool_limits(limits=2):
            self._pretrain(X, layers)
            for _ in range(self.epochs):
                permutation = generator.permutation(len(labels))
                for start in range(0, len(labels), self.batch_size):
                    indices = permutation[start : start + self.batch_size]
                    batch = X[indices]
                    if issparse(batch):
                        batch = batch.toarray()
                    optimizer.zero_grad()
                    loss = loss_fn(model(torch.from_numpy(batch)), targets[indices])
                    loss.backward()
                    optimizer.step()
        self.weights_ = [layer.weight.detach().numpy().T.copy() for layer in linear_layers]
        self.biases_ = [layer.bias.detach().numpy().copy() for layer in linear_layers]
        self.classes_ = classes
        self.n_iter_ = self.epochs
        return self

    def _pretrain(self, X, layers):
        """The base MLP starts supervised training from its initial weights."""

    def predict(self, X):
        check_is_fitted(self, "weights_")
        X = X.astype(np.float32, copy=False)
        predictions = np.empty(X.shape[0], dtype=np.intp)
        for start in range(0, X.shape[0], self.batch_size):
            stop = start + self.batch_size
            # Keep the one-hot matrix sparse through the first multiplication.
            output = X[start:stop]
            for weights, bias in zip(self.weights_[:-1], self.biases_[:-1]):
                output = np.maximum(output @ weights + bias, 0.0)
            scores = output @ self.weights_[-1] + self.biases_[-1]
            predictions[start:stop] = scores.argmax(axis=1)
        return self.classes_[predictions]


class RegularizedTorchMLPClassifier(TorchMLPClassifier):
    """CPU DNN with a separate temporal stopping set and NumPy-only inference.

    ``training.fit`` splits raw flights before fitting preprocessing and supplies
    validation_data here. No random split of encoded rows or outer-fold peeking.
    Only arrays and plain Python metadata survive serialization.
    """

    def __init__(
        self,
        hidden_sizes=(256, 128, 64),
        epochs=60,
        batch_size=512,
        learning_rate=0.001,
        class_weight="balanced",
        random_state=42,
        dropout=0.25,
        weight_decay=0.0001,
        patience=8,
        min_delta=0.001,
        validation_fraction=0.15,
        validation_gap_days=7,
    ):
        super().__init__(
            hidden_sizes, epochs, batch_size, learning_rate, class_weight, random_state
        )
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction
        self.validation_gap_days = validation_gap_days

    def fit(self, X, y, *, validation_data=None):
        import torch
        from threadpoolctl import threadpool_limits
        from torch import nn

        if validation_data is None:
            raise ValueError("Regularized DNN requires temporal validation_data; use training.fit")
        if (
            self.epochs < 1
            or self.batch_size < 1
            or self.patience < 1
            or not self.hidden_sizes
            or any(width < 1 for width in self.hidden_sizes)
            or not 0 <= self.dropout < 1
            or not np.isfinite(self.dropout)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or not np.isfinite(self.weight_decay)
            or self.weight_decay < 0
            or not np.isfinite(self.min_delta)
            or self.min_delta < 0
        ):
            raise ValueError("Invalid DNN dimensions, regularization or stopping parameters")
        X = X.astype(np.float32, copy=False)
        X_valid, y_valid = validation_data
        X_valid = X_valid.astype(np.float32, copy=False)
        labels = np.asarray(y, dtype=str)
        classes, targets = np.unique(labels, return_inverse=True)
        valid_labels = np.asarray(y_valid, dtype=str)
        if len(labels) != X.shape[0] or len(valid_labels) != X_valid.shape[0]:
            raise ValueError("DNN inputs and labels have different lengths")
        if not len(labels) or not len(valid_labels) or X.shape[1] != X_valid.shape[1]:
            raise ValueError("DNN requires nonempty compatible training and stopping sets")
        if set(classes) != {"on_time", "moderate_delay", "severe_delay"}:
            raise ValueError("Inner DNN training must contain all three flight classes")
        if not set(valid_labels).issubset(classes):
            raise ValueError("Stopping labels contain a class absent from inner training")
        valid_targets = np.searchsorted(classes, valid_labels)
        # Weights come only from the inner training labels. Square-root balancing
        # softens the relative penalty for rare classes without using future labels.
        weight_mode = "balanced" if self.class_weight == "sqrt_balanced" else self.class_weight
        weights = compute_class_weight(weight_mode, classes=classes, y=labels)
        if self.class_weight == "sqrt_balanced":
            weights = np.sqrt(weights)
        self.classes_ = classes
        self.class_weights_ = weights.copy()
        self.history_ = []
        self.best_validation_macro_f1_ = -np.inf
        self.early_stopping_metric_ = "macro_f1"
        self.inner_train_rows_ = len(labels)
        self.stopping_rows_ = len(valid_labels)
        best_state, stale, progress_score = None, 0, -np.inf
        targets_tensor = torch.from_numpy(targets.astype(np.int64, copy=False))
        valid_targets_tensor = torch.from_numpy(valid_targets.astype(np.int64, copy=False))

        # fork_rng covers dropout as well as initialization and preserves caller RNG.
        with torch.random.fork_rng(devices=[]), threadpool_limits(limits=2):
            torch.random.default_generator.manual_seed(self.random_state)
            widths = [X.shape[1], *self.hidden_sizes, len(classes)]
            linear_layers = [nn.Linear(a, b) for a, b in zip(widths, widths[1:])]
            layers = []
            for layer in linear_layers[:-1]:
                layers.extend([layer, nn.ReLU(), nn.Dropout(self.dropout)])
            model = nn.Sequential(*layers, linear_layers[-1])
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
            generator = np.random.default_rng(self.random_state)
            for epoch in range(1, self.epochs + 1):
                model.train()
                order = generator.permutation(len(labels))
                train_loss, train_weight = 0.0, 0.0
                for start in range(0, len(order), self.batch_size):
                    indices = order[start : start + self.batch_size]
                    batch = X[indices]
                    inputs = torch.from_numpy(batch.toarray() if issparse(batch) else batch)
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(inputs), targets_tensor[indices])
                    if not torch.isfinite(loss):
                        raise ValueError("DNN training produced a nonfinite loss")
                    loss.backward()
                    optimizer.step()
                    mass = float(weights[targets[indices]].sum())
                    train_loss += float(loss.detach()) * mass
                    train_weight += mass

                model.eval()  # Dropout must be disabled when choosing the checkpoint.
                matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
                valid_loss, valid_weight = 0.0, 0.0
                with torch.no_grad():
                    for start in range(0, len(valid_targets), self.batch_size):
                        stop = start + self.batch_size
                        batch = X_valid[start:stop]
                        inputs = torch.from_numpy(batch.toarray() if issparse(batch) else batch)
                        scores = model(inputs)
                        loss = loss_fn(scores, valid_targets_tensor[start:stop])
                        mass = float(weights[valid_targets[start:stop]].sum())
                        valid_loss += float(loss) * mass
                        valid_weight += mass
                        predicted = scores.argmax(dim=1).numpy()
                        counts = np.bincount(
                            valid_targets[start:stop] * len(classes) + predicted,
                            minlength=len(classes) ** 2,
                        )
                        matrix += counts.reshape(len(classes), len(classes))
                denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
                f1 = np.divide(
                    2 * matrix.diagonal(),
                    denominator,
                    out=np.zeros(len(classes)),
                    where=denominator != 0,
                )
                score = float(f1.mean())
                if not np.isfinite(valid_loss):
                    raise ValueError("DNN stopping loss is nonfinite")
                self.history_.append(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss / train_weight,
                        "stopping_loss": valid_loss / valid_weight,
                        "stopping_macro_f1": score,
                    }
                )
                # Always retain the best checkpoint, even if a small improvement
                # is insufficient to reset the patience counter.
                if score > self.best_validation_macro_f1_:
                    self.best_validation_macro_f1_ = score
                    self.best_epoch_ = epoch
                    best_state = {
                        key: value.detach().clone() for key, value in model.state_dict().items()
                    }
                if score > progress_score + self.min_delta:
                    progress_score = score
                    stale = 0
                else:
                    stale += 1
                if stale >= self.patience:
                    break
            self.n_iter_ = epoch
            self.stopped_early_ = epoch < self.epochs
            model.load_state_dict(best_state)
            model.eval()
            self.weights_ = [layer.weight.detach().numpy().T.copy() for layer in linear_layers]
            self.biases_ = [layer.bias.detach().numpy().copy() for layer in linear_layers]
        return self


class TorchAutoencoderClassifier(TorchMLPClassifier):
    """Pretrain the encoder on the fold's inputs, then fine-tune its classifier."""

    def __init__(
        self,
        hidden_sizes=(256, 128, 64, 32),
        epochs=10,
        batch_size=512,
        learning_rate=0.001,
        class_weight=None,
        random_state=42,
        pretrain_epochs=5,
        numeric_features=0,
    ):
        super().__init__(
            hidden_sizes, epochs, batch_size, learning_rate, class_weight, random_state
        )
        self.pretrain_epochs = pretrain_epochs
        self.numeric_features = numeric_features

    def _pretrain(self, X, layers):
        import torch
        from torch import nn
        from torch.nn import functional as F

        categorical_width = X.shape[1] - self.numeric_features
        if self.pretrain_epochs < 1 or not 0 < categorical_width < X.shape[1]:
            raise ValueError("AE requires positive pretraining epochs and mixed encoded inputs")

        encoder = nn.Sequential(*layers)
        decoder_layers = []
        width = self.hidden_sizes[-1]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            for next_width in reversed(self.hidden_sizes[:-1]):
                decoder_layers.extend([nn.Linear(width, next_width), nn.ReLU()])
                width = next_width
            decoder_layers.append(nn.Linear(width, X.shape[1]))
        decoder = nn.Sequential(*decoder_layers)
        optimizer = torch.optim.Adam(
            [*encoder.parameters(), *decoder.parameters()], lr=self.learning_rate
        )
        generator = np.random.default_rng(self.random_state)
        for _ in range(self.pretrain_epochs):
            order = generator.permutation(X.shape[0])
            for start in range(0, len(order), self.batch_size):
                batch = X[order[start : start + self.batch_size]]
                inputs = torch.from_numpy(batch.toarray() if issparse(batch) else batch)
                reconstructed = decoder(encoder(inputs))
                categorical = inputs[:, :categorical_width]
                logits = reconstructed[:, :categorical_width]
                # Balance active and inactive one-hot entries in the reconstruction loss.
                active = categorical.sum()
                positive_loss = (F.softplus(-logits) * categorical).sum() / active.clamp_min(1)
                negative_loss = (F.softplus(logits) * (1 - categorical)).sum()
                negative_loss = negative_loss / (categorical.numel() - active).clamp_min(1)
                numeric_loss = F.mse_loss(
                    reconstructed[:, categorical_width:], inputs[:, categorical_width:]
                )
                loss = (positive_loss + negative_loss) / 2 + numeric_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
