import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def load_data():
    """Loading the training and test datasets."""

    train_df = pd.read_csv("dataset/Cap_Training_Data_2025.csv")
    test_df = pd.read_csv("dataset/Cap_Test_Data_2025.csv")

    return train_df, test_df

train_df, test_df = load_data()


def prepare_data(train_df, test_df):
    """Preparing features, target, and IDs for model training."""

    # Keep IDs for final predictions
    id_train = train_df["ID"].copy()
    id_test = test_df["ID"].copy()

    # Separate features and target
    X = train_df.drop(columns=["ID", "Price"])
    y = train_df["Price"]

    X_test = test_df.drop(columns=["ID"])

    # Remove body_type due to extremely high missingness
    X = X.drop(columns=["body_type"])
    X_test = X_test.drop(columns=["body_type"])

    return X, y, X_test, id_train, id_test


def split_data(X, y):
    """Split the training data into training and validation sets."""

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    return X_train, X_valid, y_train, y_valid


def build_preprocessor(X_train):
    """Build the preprocessing pipeline for numerical and categorical features."""

    numerical_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


def train_models(X_train_processed, y_train):
    """Train all models for performance comparison."""

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        ),

        "Linear Regression": LinearRegression()
    }

    for model in models.values():
        model.fit(
            X_train_processed,
            y_train
        )

    return models


def preprocess_data(preprocessor, X_train, X_valid, X_test):
    """Fit the preprocessor on training data and transform all datasets."""

    X_train_processed = preprocessor.fit_transform(X_train)
    X_valid_processed = preprocessor.transform(X_valid)
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, X_valid_processed, X_test_processed


def evaluate_model(model, X_valid_processed, y_valid):
    """Evaluate the model on the validation dataset."""

    predictions = model.predict(X_valid_processed)

    mae = mean_absolute_error(y_valid, predictions)
    rmse = np.sqrt(mean_squared_error(y_valid, predictions))
    r2 = r2_score(y_valid, predictions)

    print("Random Forest Evaluation")
    print("------------------------")
    print(f"MAE  : {mae:,.2f}")
    print(f"RMSE : {rmse:,.2f}")
    print(f"R²   : {r2:.4f}")

    return mae, rmse, r2


def evaluate_all_models(models, X_valid_processed, y_valid):
    """Evaluate all models and return their performance metrics."""

    results = []

    for model_name, model in models.items():

        predictions = model.predict(
            X_valid_processed
        )

        mae = mean_absolute_error(
            y_valid,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_valid,
                predictions
            )
        )

        r2 = r2_score(
            y_valid,
            predictions
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    return pd.DataFrame(results)


def cross_validate_model(model, X_train_processed, y_train):
    """Perform 5-fold cross-validation using R²."""

    cv_scores = cross_val_score(
        model,
        X_train_processed,
        y_train,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    print("\nCross-Validation Results")
    print("-----------------------")
    print("R² Scores:", cv_scores)
    print(f"Mean R² : {cv_scores.mean():.4f}")
    print(f"Std R²  : {cv_scores.std():.4f}")

    return cv_scores


def build_model_pipeline(preprocessor):
    """Create the complete preprocessing and Random Forest pipeline."""

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return model_pipeline


def save_model(model_pipeline):
    """Save the trained model pipeline."""

    joblib.dump(
        model_pipeline,
        "models/car_price_model.pkl"
    )

    print("\nModel pipeline saved successfully.")


def save_model_metrics(mae, rmse, r2, cv_scores):
    """Save model evaluation and cross-validation metrics."""

    model_metrics = pd.DataFrame({
        "Model": [
            "Random Forest"
        ],
        "MAE": [
            mae
        ],
        "RMSE": [
            rmse
        ],
        "R2": [
            r2
        ]
    })

    model_metrics.to_csv(
        "model_metrics.csv",
        index=False
    )

    cv_results = pd.DataFrame({
        "Fold": [
            "Fold 1",
            "Fold 2",
            "Fold 3",
            "Fold 4",
            "Fold 5"
        ],
        "R2 Score": cv_scores
    })

    cv_results.to_csv(
        "cv_results.csv",
        index=False
    )

    print("\nModel metrics saved successfully.")
    print("Cross-validation results saved successfully.")


def main():
    # Load data
    train_df, test_df = load_data()

    # Prepare data
    X, y, X_test, id_train, id_test = prepare_data(
        train_df,
        test_df
    )

    # Train-validation split
    X_train, X_valid, y_train, y_valid = split_data(
        X,
        y
    )

    # Build preprocessor for evaluation
    preprocessor = build_preprocessor(X_train)

    # Preprocess training and validation data
    X_train_processed, X_valid_processed, X_test_processed = preprocess_data(
        preprocessor,
        X_train,
        X_valid,
        X_test
    )

    # Train all models for evaluation
    models = train_models(
        X_train_processed,
        y_train
    )

    # Evaluate all models
    model_metrics = evaluate_all_models(
        models,
        X_valid_processed,
        y_valid
    )

    # Cross-validation using Random Forest
    cv_scores = cross_validate_model(
        models["Random Forest"],
        X_train_processed,
        y_train
    )

    # Save model comparison metrics
    model_metrics.to_csv(
        "model_metrics.csv",
        index=False
    )

    # Save cross-validation results
    cv_results = pd.DataFrame({
        "Fold": [
            "Fold 1",
            "Fold 2",
            "Fold 3",
            "Fold 4",
            "Fold 5"
        ],
        "R2 Score": cv_scores
    })

    cv_results.to_csv(
        "cv_results.csv",
        index=False
    )

    # Build final preprocessing + model pipeline
    final_preprocessor = build_preprocessor(X)

    final_pipeline = build_model_pipeline(
        final_preprocessor
    )

    # Train final pipeline on complete training data
    final_pipeline.fit(
        X,
        y
    )

    # Save final pipeline
    save_model(
        final_pipeline
    )


if __name__ == "__main__":
    main()