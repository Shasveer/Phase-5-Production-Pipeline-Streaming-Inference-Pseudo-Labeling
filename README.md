# Phase-5-Production-Pipeline-Streaming-Inference-Pseudo-Labeling

Run `python mzansi_production_pipeline.py` from the repository root to fit and
serialize the customer clustering pipeline as `mzansi_pipeline.joblib`. The
streaming API accepts one dictionary whose numeric keys match the model's
training features; it validates the schema and returns the predicted cluster
and Euclidean distance to that cluster's centroid.

`SemiSupervisedBootstrapper` can be used with numeric labeled and unlabeled
feature sets to produce confidence-filtered GMM pseudo-labels and train the
downstream Random Forest classifier.