import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MzansiProductionPipeline:
    def __init__(self):
        self.pipeline = None

    def build_and_serialize(self, X_train, model_path="mzansi_pipeline.joblib"):
        """Bundle scaling, PCA, and K-Means into a serializable pipeline."""
        if isinstance(X_train, pd.DataFrame):
            feature_columns = list(X_train.columns)
            X = X_train
        else:
            X = np.asarray(X_train)
            if X.ndim != 2:
                raise ValueError("X_train must be a two-dimensional array or DataFrame.")
            feature_columns = [f"feature_{index}" for index in range(X.shape[1])]
            X = pd.DataFrame(X, columns=feature_columns)

        if X.empty or X.shape[1] == 0:
            raise ValueError("X_train must contain at least one row and one feature.")
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError("All training features must be numeric.")

        n_components = min(2, X.shape[0], X.shape[1])
        n_clusters = min(3, X.shape[0])
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=42)),
                ("kmeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
            ]
        )
        self.pipeline.fit(X)
        self.pipeline.feature_columns_ = feature_columns
        joblib.dump(self.pipeline, model_path)
        return self.pipeline

    def load_and_predict_stream(
        self, record_json, model_path="mzansi_pipeline.joblib"
    ):
        """Validate and score one JSON-like production record."""
        if not isinstance(record_json, dict):
            raise TypeError("record_json must be a dictionary representing one record.")

        pipeline = joblib.load(model_path)
        feature_columns = getattr(
            pipeline,
            "feature_columns_",
            list(pipeline.named_steps["scaler"].feature_names_in_)
            if hasattr(pipeline.named_steps["scaler"], "feature_names_in_")
            else None,
        )
        if not feature_columns:
            feature_columns = [f"feature_{index}" for index in range(
                pipeline.named_steps["scaler"].n_features_in_
            )]

        missing = [column for column in feature_columns if column not in record_json]
        extra = [column for column in record_json if column not in feature_columns]
        if missing or extra:
            raise ValueError(
                f"Input schema mismatch; missing columns: {missing}; unexpected columns: {extra}."
            )

        record = pd.DataFrame(
            [[record_json[column] for column in feature_columns]],
            columns=feature_columns,
        )
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in record.dtypes):
            raise ValueError("All input features must be numeric.")
        if record.isna().any().any():
            raise ValueError("Input features must not contain missing values.")

        self.pipeline = pipeline
        cluster_label = int(pipeline.predict(record)[0])
        scaled_record = pipeline.named_steps["scaler"].transform(record)
        projected_record = pipeline.named_steps["pca"].transform(scaled_record)
        centers = pipeline.named_steps["kmeans"].cluster_centers_
        confidence_score = float(
            cdist(projected_record, centers, metric="euclidean")[0, cluster_label]
        )
        return {
            "cluster_label": cluster_label,
            "confidence_score": confidence_score,
        }


class SemiSupervisedBootstrapper:
    def __init__(self, X_labeled, y_labeled, X_unlabeled):
        self.X_labeled = X_labeled
        self.y_labeled = y_labeled
        self.X_unlabeled = X_unlabeled

    def generate_pseudo_labels(self, confidence_threshold=0.90):
        """Return unlabeled samples assigned to a confident GMM component."""
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        X_unlabeled = self.X_unlabeled
        n_samples = len(X_unlabeled)
        if n_samples < 3:
            raise ValueError("At least three unlabeled samples are required for a 3-component GMM.")
        if isinstance(X_unlabeled, pd.DataFrame):
            if X_unlabeled.empty or X_unlabeled.isna().any().any():
                raise ValueError("Unlabeled features must be non-empty and contain no missing values.")
            values = X_unlabeled
        else:
            values = np.asarray(X_unlabeled)
            if values.ndim != 2 or not np.isfinite(values).all():
                raise ValueError("Unlabeled features must be a finite two-dimensional array.")

        gmm = GaussianMixture(n_components=3, random_state=42)
        gmm.fit(values)
        probabilities = gmm.predict_proba(values)
        max_probability = probabilities.max(axis=1)
        selected = max_probability > confidence_threshold
        pseudo_labels = gmm.predict(values)[selected]

        if isinstance(X_unlabeled, pd.DataFrame):
            X_pseudo = X_unlabeled.loc[selected].copy()
        else:
            X_pseudo = values[selected]
        return X_pseudo, pseudo_labels

    def train_downstream_classifier(self, X_pseudo, y_pseudo):
        """Train a Random Forest using true and high-confidence pseudo-labels."""
        if isinstance(self.X_labeled, pd.DataFrame) and isinstance(X_pseudo, pd.DataFrame):
            X_combined = pd.concat([self.X_labeled, X_pseudo], ignore_index=True)
        else:
            X_combined = np.concatenate(
                [np.asarray(self.X_labeled), np.asarray(X_pseudo)], axis=0
            )
        y_combined = np.concatenate(
            [np.asarray(self.y_labeled).ravel(), np.asarray(y_pseudo).ravel()]
        )
        if len(X_combined) != len(y_combined):
            raise ValueError("Feature and label counts must match.")

        classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        classifier.fit(X_combined, y_combined)
        return classifier


def main():
    data = pd.read_csv("mzansi_customers.csv")
    feature_columns = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    X = data[feature_columns]

    production_pipeline = MzansiProductionPipeline()
    production_pipeline.build_and_serialize(X)

    sample_record = X.iloc[0].to_dict()
    prediction = production_pipeline.load_and_predict_stream(sample_record)
    print(f"Saved mzansi_pipeline.joblib; sample stream prediction: {prediction}")


if __name__ == "__main__":
    main()
