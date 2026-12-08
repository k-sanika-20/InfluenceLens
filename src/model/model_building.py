# src/model/model_building.py
#
# Trains the sentiment classifier:
#   1. Fits TF-IDF features on the preprocessed comments.
#   2. Runs an Optuna hyperparameter search over LightGBM, using stratified
#      k-fold cross-validation with ADASYN oversampling applied inside each
#      training fold (never on the held-out fold, to avoid leaking synthetic
#      samples into validation). Each trial is logged to MLflow.
#   3. Refits the best configuration on the full training set (again with
#      ADASYN) and saves the final vectorizer + model.

import numpy as np
import pandas as pd
import os
import pickle
import yaml
import logging
import lightgbm as lgb
import mlflow
import optuna
from imblearn.over_sampling import ADASYN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

# logging configuration
logger = logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_building_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

# Optuna logs its own progress at INFO level; keep it out of the way unless
# something's actually wrong.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        df.fillna('', inplace=True)  # Fill any NaN values
        logger.debug('Data loaded and NaNs filled from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise


def apply_tfidf(train_data: pd.DataFrame, max_features: int, ngram_range: tuple) -> tuple:
    """Fit TF-IDF on the full training set and save the vectorizer."""
    try:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)

        X_train = train_data['clean_comment'].values
        y_train = train_data['category'].values

        X_train_tfidf = vectorizer.fit_transform(X_train)

        logger.debug(f"TF-IDF transformation complete. Train shape: {X_train_tfidf.shape}")

        with open(os.path.join(get_root_directory(), 'tfidf_vectorizer.pkl'), 'wb') as f:
            pickle.dump(vectorizer, f)

        logger.debug('TF-IDF applied and vectorizer saved')
        return X_train_tfidf, y_train
    except Exception as e:
        logger.error('Error during TF-IDF transformation: %s', e)
        raise


def apply_adasyn(X, y, random_state: int = 42):
    """Oversample the minority classes with ADASYN."""
    try:
        adasyn = ADASYN(random_state=random_state)
        X_res, y_res = adasyn.fit_resample(X, y)
        logger.debug(
            'ADASYN resampling complete: %s -> %s samples', X.shape[0], X_res.shape[0]
        )
        return X_res, y_res
    except Exception as e:
        logger.error('Error during ADASYN resampling: %s', e)
        raise


def make_lgbm(trial_params: dict) -> lgb.LGBMClassifier:
    """Build a LightGBM classifier from a dict of hyperparameters."""
    return lgb.LGBMClassifier(
        objective='multiclass',
        num_class=3,
        metric="multi_logloss",
        is_unbalance=True,
        class_weight="balanced",
        reg_alpha=0.1,
        reg_lambda=0.1,
        verbosity=-1,
        **trial_params,
    )


def run_optuna_study(X_train_tfidf, y_train, n_trials: int, n_splits: int = 3, random_state: int = 42):
    """
    Search LightGBM hyperparameters with Optuna, using stratified k-fold CV.
    ADASYN is applied inside each fold's training split only (not on the
    held-out fold) to avoid leaking synthetic samples into validation.
    Every trial is logged to MLflow as its own run.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # Pre-compute the CV split indices once; re-used by every trial.
    splits = list(skf.split(X_train_tfidf, y_train))

    def objective(trial: optuna.Trial) -> float:
        trial_params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 5, 30),
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        }

        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            X_fold_train, X_fold_val = X_train_tfidf[train_idx], X_train_tfidf[val_idx]
            y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]

            X_fold_res, y_fold_res = apply_adasyn(X_fold_train, y_fold_train, random_state=random_state)

            model = make_lgbm(trial_params)
            model.fit(X_fold_res, y_fold_res)

            y_pred = model.predict(X_fold_val)
            fold_scores.append(f1_score(y_fold_val, y_pred, average='macro'))

        mean_macro_f1 = float(np.mean(fold_scores))

        with mlflow.start_run(run_name=f"optuna-trial-{trial.number}", nested=True):
            mlflow.log_params(trial_params)
            mlflow.log_metric('cv_macro_f1', mean_macro_f1)
            for i, score in enumerate(fold_scores):
                mlflow.log_metric(f'fold_{i}_macro_f1', score)

        return mean_macro_f1

    study = optuna.create_study(direction='maximize', study_name='lgbm-tfidf-tuning')
    study.optimize(objective, n_trials=n_trials)

    logger.debug('Optuna study complete: %d trials, best macro-F1 %.4f', n_trials, study.best_value)
    return study


def save_model(model, file_path: str) -> None:
    """Save the trained model to a file."""
    try:
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
        logger.debug('Model saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the model: %s', e)
        raise


def update_params_file(params_path: str, best_params: dict) -> None:
    """Persist the winning hyperparameters back into params.yaml for reproducibility."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        params['model_building'].update(best_params)
        with open(params_path, 'w') as file:
            yaml.safe_dump(params, file, sort_keys=False)
        logger.debug('params.yaml updated with best hyperparameters: %s', best_params)
    except Exception as e:
        logger.error('Error updating params.yaml: %s', e)
        raise


def get_root_directory() -> str:
    """Get the root directory (two levels up from this script's location)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, '../../'))


def main():
    try:
        root_dir = get_root_directory()

        params = load_params(os.path.join(root_dir, 'params.yaml'))
        max_features = params['model_building']['max_features']
        ngram_range = tuple(params['model_building']['ngram_range'])
        n_trials = params['model_building'].get('optuna_trials', 15)

        mlflow_tracking_uri = os.environ.get('MLFLOW_TRACKING_URI', f"file:{os.path.join(root_dir, 'mlruns')}")
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment('lgbm-optuna-tuning')

        # Load the preprocessed training data from the interim directory
        train_data = load_data(os.path.join(root_dir, 'data/interim/train_processed.csv'))

        # Fit TF-IDF once on the full training set (also saves the vectorizer)
        X_train_tfidf, y_train = apply_tfidf(train_data, max_features, ngram_range)

        with mlflow.start_run(run_name='optuna-search'):
            mlflow.log_params({
                'max_features': max_features,
                'ngram_range': str(ngram_range),
                'n_trials': n_trials,
            })

            study = run_optuna_study(X_train_tfidf, y_train, n_trials=n_trials)

            mlflow.log_metric('best_cv_macro_f1', study.best_value)
            mlflow.log_params({f'best_{k}': v for k, v in study.best_params.items()})

        # Persist the winning hyperparameters for reproducibility
        update_params_file(os.path.join(root_dir, 'params.yaml'), study.best_params)

        # Refit on the FULL training set with the best hyperparameters + ADASYN
        X_train_res, y_train_res = apply_adasyn(X_train_tfidf, y_train)
        best_model = make_lgbm(study.best_params)
        best_model.fit(X_train_res, y_train_res)

        save_model(best_model, os.path.join(root_dir, 'lgbm_model.pkl'))

        logger.debug(
            'Model building complete. Best CV macro-F1: %.4f, params: %s',
            study.best_value, study.best_params
        )

    except Exception as e:
        logger.error('Failed to complete the feature engineering and model building process: %s', e)
        print(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
