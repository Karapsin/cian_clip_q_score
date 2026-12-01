"""Price models using the paper's listing controls and selected photo scores."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import build_design_matrices, dmatrices
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

SEED = 108
LOSS_SHAP_PERMUTATIONS = 128
PRICE_SCALE = {"long_rent": 1e3, "sale_secondary": 1e6}
PRICE_UNITS = {"long_rent": "thousand rubles", "sale_secondary": "million rubles"}

CATEGORICAL_FEATURES = [
    "roomsCount_grouped", "bathrooms_cat", "material", "ageNA", "toDemolish",
    "link_num_categ", "apartment", "repairType", "floorNumberCapped", "ceilingHeightCapped", "district",
]
NUMERICAL_FEATURES = ["totalArea", "age", "distance_center", "distance_metro", "distance_nice", "distance_ugly"]
LISTING_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
PHOTO_FEATURES = ("clip_polarity_adj",)

FEATURE_LABELS = {
    "roomsCount_grouped": "Rooms", "bathrooms_cat": "Bathrooms", "material": "Material",
    "ageNA": "Missing year built", "toDemolish": "Scheduled demolition",
    "link_num_categ": "Photo count", "apartment": "Apartment status", "repairType": "State of repair",
    "floorNumberCapped": "Floor number", "ceilingHeightCapped": "Ceiling height", "district": "District",
    "totalArea": "Total area", "age": "Building age", "distance_center": "Distance to center",
    "distance_metro": "Distance to metro", "distance_nice": "Distance to green area or water",
    "distance_ugly": "Distance to industrial zone",
    "clip_polarity_adj": "Adjusted interior Q-score",
    "exterior_polarity_adj": "Adjusted exterior Q-score",
    "plan_polarity_adj": "Adjusted floor-plan Q-score",
    "mean_p_unfinished": "Mean unfinished probability",
}

UNIT_TERMS = (
    "I(totalArea / 10) + I(totalArea ** 2 / 100) + C(roomsCount_grouped) + C(bathrooms_cat)"
    " + C(floorNumberCapped) + C(repairType) + C(link_num_categ)"
)
BUILDING_TERMS = "C(material) + I(age / 10) + I(age ** 2 / 100) + C(ageNA) + C(ceilingHeightCapped)"
GEO_TERMS = "distance_center + distance_metro + distance_nice + distance_ugly"
LISTING_TERMS = " + ".join([UNIT_TERMS, BUILDING_TERMS, GEO_TERMS, "C(district)"])

# Randomized-search selections saved in hedonic_analysis.ipynb, cells 86, 87, 89, and 90.
BOOST_SETTINGS = {
    "long_rent": {
        "listing": dict(max_iter=1100, learning_rate=0.016054385683402672, max_depth=9,
                        min_samples_leaf=17, l2_regularization=0.9151434157189245, max_features=0.5354574314579672),
        "clip": dict(max_iter=950, learning_rate=0.018156218061225138, max_depth=7,
                     min_samples_leaf=16, l2_regularization=0.05807641153320586, max_features=0.3617962026323815),
    },
    "sale_secondary": {
        "listing": dict(max_iter=1350, learning_rate=0.041186272759856535, max_depth=11,
                        min_samples_leaf=16, l2_regularization=0.4707699863845225, max_features=0.3623196725604967),
        "clip": dict(max_iter=1100, learning_rate=0.033424695464408294, max_depth=11,
                     min_samples_leaf=22, l2_regularization=0.8069301642299439, max_features=0.35739414119192897),
    },
}


def remove_unused_categories(frame: pd.DataFrame) -> pd.DataFrame:
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("category").cat.remove_unused_categories()
    return frame


def price_split(listings: pd.DataFrame, market: str, photo_features=PHOTO_FEATURES) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = listings.loc[listings["deal_type"].eq(market) & listings["link_num"].gt(0)]
    frame = frame.dropna(subset=[*LISTING_FEATURES, *photo_features, "price_last", "price_first"])
    frame = frame.loc[frame["price_last"].gt(0) & frame["price_last"].lt(frame["price_last"].quantile(0.99))]
    frame = remove_unused_categories(frame.copy())
    frame["log_price"] = np.log(frame["price_last"] / PRICE_SCALE[market])
    return train_test_split(frame, test_size=0.2, random_state=SEED, stratify=frame["district"])


def boost_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    features = frame[columns].copy()
    for column in columns:
        if column in CATEGORICAL_FEATURES:
            features[column] = frame[column].astype("category").cat.codes
    return features


def fit_price_specification(train: pd.DataFrame, market: str, photo_features=()):
    formula = " + ".join([LISTING_TERMS, *photo_features])
    target, design = dmatrices(
        "log_price ~ " + formula, data=train, return_type="dataframe", NA_action="raise",
    )
    ols = sm.OLS(target, design).fit(cov_type="HC3")
    columns = [*LISTING_FEATURES, *photo_features]
    settings = BOOST_SETTINGS[market]["clip" if photo_features else "listing"]
    hgb = HistGradientBoostingRegressor(
        random_state=SEED, early_stopping=True, categorical_features="from_dtype",
        scoring="neg_mean_squared_error", **settings,
    )
    hgb.fit(boost_features(train, columns).to_numpy(), train["log_price"])
    return {"ols": ols, "design_info": design.design_info, "hgb": hgb, "features": columns}


def fit_price_models(listings: pd.DataFrame, market: str, specifications=(1, 2), *, photo_features=PHOTO_FEATURES):
    train, test = price_split(listings, market, photo_features)
    feature_sets = {1: (), 2: photo_features}
    models = {number: fit_price_specification(train, market, feature_sets[number]) for number in specifications}
    return train, test, models


def model_performance(observed: pd.Series, predicted, predictors: int) -> dict:
    r2 = r2_score(observed, predicted)
    n = len(observed)
    return {
        "N": n,
        "Adjusted R²": 1 - (1 - r2) * (n - 1) / (n - predictors - 1),
        "RMSE": root_mean_squared_error(observed, predicted),
    }


def ols_features(design_info, data: pd.DataFrame) -> pd.DataFrame:
    return build_design_matrices([design_info], data, return_type="dataframe", NA_action="raise")[0]


def squares_only(values):
    return np.hstack([values, values ** 2])


def polynomial_feature_names(_transformer, input_features):
    return [f"{name}_{power}" for power in (1, 2) for name in input_features]


def loss_shapley_values(
    predict: Callable[[pd.DataFrame], np.ndarray],
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    *,
    loss_fn: Callable[[np.ndarray, np.ndarray], float] = mean_squared_error,
) -> pd.Series:
    """Approximate Shapley values for v(S) = -loss_fn(y_test, predictions).

    Players are the original feature columns. Missing numeric and categorical
    features are replaced with their training median and mode, respectively;
    positive values indicate lower held-out loss.
    """
    reference = test[columns].copy()
    for column in columns:
        if column in CATEGORICAL_FEATURES:
            reference[column] = train[column].mode().iloc[0]
        else:
            reference[column] = train[column].median()

    target = test["log_price"].to_numpy()

    def utility(data: pd.DataFrame) -> float:
        predictions = np.asarray(predict(data)).reshape(-1)
        if predictions.shape != target.shape:
            raise ValueError("Prediction count must match the held-out target count.")
        loss = float(loss_fn(target, predictions))
        if not np.isfinite(loss):
            raise ValueError("The loss function must return a finite scalar.")
        return -loss

    contributions = pd.Series(0.0, index=columns)
    rng = np.random.default_rng(SEED)
    for _ in range(LOSS_SHAP_PERMUTATIONS):
        coalition = reference.copy()
        previous_value = utility(coalition)
        for column in rng.permutation(columns):
            coalition[column] = test[column]
            updated_value = utility(coalition)
            contributions[column] += updated_value - previous_value
            previous_value = updated_value
    return contributions / LOSS_SHAP_PERMUTATIONS


def linear_loss_shapley(
    train: pd.DataFrame,
    test: pd.DataFrame,
    photo_features=PHOTO_FEATURES,
    *,
    loss_fn: Callable[[np.ndarray, np.ndarray], float] = mean_squared_error,
) -> pd.Series:
    columns = [*LISTING_FEATURES, *photo_features]
    polynomial = ["totalArea", "age"]
    linear = [name for name in [*NUMERICAL_FEATURES, *photo_features] if name not in polynomial]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("poly", FunctionTransformer(squares_only, feature_names_out=polynomial_feature_names), polynomial),
        ("linear", "passthrough", linear),
    ])
    train_design = preprocessor.fit_transform(boost_features(train, columns))
    model = LinearRegression().fit(train_design, train["log_price"])

    def predict(data: pd.DataFrame) -> np.ndarray:
        design = preprocessor.transform(boost_features(data, columns))
        return model.predict(design)

    return loss_shapley_values(predict, train, test, columns, loss_fn=loss_fn)


def boosting_loss_shapley(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    *,
    loss_fn: Callable[[np.ndarray, np.ndarray], float] = mean_squared_error,
) -> pd.Series:
    def predict(data: pd.DataFrame) -> np.ndarray:
        return model.predict(boost_features(data, columns).to_numpy())

    return loss_shapley_values(predict, train, test, columns, loss_fn=loss_fn)
