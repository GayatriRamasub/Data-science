"""Kaggle House Prices: complete machine-learning workflow.

Requires: Python 3.10+, numpy, pandas, scipy, scikit-learn >= 1.2, openpyxl.
Run: python Kaggle_House_Prices_Complete_Workflow.py --train train.csv --test test.csv --output results
Mac/Colab: use --workers 4 (or another appropriate number). Restart the same command
with the same inputs and output folder to resume completed grid-search decisions.
Use --prepare-only to inspect the missing-value, mapping, imputation and classification reports.

"""
# Required Python libraries and basic settings (no model is fitted here).
import os
# Prevent nested BLAS thread oversubscription when running multiple processes.
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_mutual_info_score, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import linear_kernel, rbf_kernel
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

TARGET = "SalePrice"
ID = "Id"
SEED = 42

# =============================================================================
# PHASE 1 — MISSING-VALUE IDENTIFICATION AND COLUMN TYPES
# =============================================================================
# PHASE 1: Record missing values, classify each column type, and export category codes.
# PHASE 1 METHODOLOGY: RECORD NULLS AND IDENTIFY THE THREE COLUMN TYPES
# 1. Traverse every column and record every missing cell, its Excel row and column.
#    Excel row = pandas index + 2 because the first row contains column headers.
#    Export the individual missing cells plus counts by row and by column.
# 2. Refer to the dataset's data dictionary. Excluding Id and SalePrice, categorize:
#    (a) genuine numerical values (integer-valued or real-valued);
#    (b) text-based categories, e.g. Street, MSZoning and CentralAir;
#    (c) categories already represented by numbers, e.g. MSSubClass.
#    A number stored in a column does not automatically make it a numerical feature.
# 3. For each categorical column, collect all observed distinct categories and
#    assign numerical codes. Save the mapping in an Excel file and export an
#    encoded copy, retaining nulls. Do not assign a category to a missing value.
#    This audit copy is for inspection; the original category labels are retained
#    for Gower comparisons and fold-fitted model encoding.
def inspect_data(raw, folder, numeric_categories):
    features = [c for c in raw.columns if c not in [ID, TARGET]]
    text_categories = set(raw[features].select_dtypes(exclude="number").columns)
    numeric_categories = set(numeric_categories) & set(features)
    categorical = text_categories | numeric_categories
    # Step 1A: Record missing cells and counts.
    records = [{"Row Number": int(row)+2, "Column Name": col}
               for col in raw.columns for row in raw.index[raw[col].isna()]]
    pd.DataFrame(records, columns=["Row Number", "Column Name"]).to_excel(folder/"Missing_Values.xlsx", index=False)
    pd.DataFrame({"Column Name":raw.columns, "Missing Count":raw.isna().sum().values}).to_excel(folder/"Missing_Count_By_Column.xlsx", index=False)
    pd.DataFrame({"Excel Row":raw.index+2, "Missing Count":raw.isna().sum(axis=1).values}).to_excel(folder/"Missing_Count_By_Row.xlsx", index=False)
    # Step 1B: Identify column types and record distinct categorical values.
    types, mappings = [], []
    encoded = raw.copy()
    for col in features:
        observed = raw[col].dropna()
        if col in text_categories:
            kind = "Text categorical"
        elif col in numeric_categories:
            kind = "Numerically represented categorical"
        elif len(observed) and np.all(observed.to_numpy(dtype=float) % 1 == 0):
            kind = "Numerical (integer-valued)"
        else:
            kind = "Numerical (real-valued)"
        types.append({"Column Name":col, "Type":kind, "Distinct Count":observed.nunique(), "Missing Count":int(raw[col].isna().sum())})
        if col in categorical:
            codes = {value:i for i,value in enumerate(observed.unique())}
            for value, code in codes.items():
                mappings.append({"Column Name":col,"Categorical Value":value,"Numerical Equivalent":code})
            encoded[col] = raw[col].map(codes)  # Leave missing cells null.
    pd.DataFrame(types).to_excel(folder/"Column_Types.xlsx",index=False)
    pd.DataFrame(mappings,columns=["Column Name","Categorical Value","Numerical Equivalent"]).to_excel(folder/"Categorical_Mapping.xlsx",index=False)
    encoded.to_excel(folder/"Encoded_Train.xlsx",index=False)
    print(f"Missing values: {len(records)}; independent features: {len(features)}; categorical: {len(categorical)}",flush=True)
    # These integer codes are an audit representation, not an ordered numeric distance.
    # The model uses fold-fitted one-hot encoding to avoid artificial category order.
    return features,categorical

# =============================================================================
# PHASE 2 — KNN IMPUTATION (GOWER DISTANCE)
# =============================================================================
# METHODOLOGY: REPLACE THE MISSING VALUES USING THE NEAREST REFERENCE ROW
# 1. Locate each row containing a missing cell and identify its observed features.
# 2. Exclude Id and SalePrice; neither is used in the distance calculation.
# 3. Traverse the original reference rows. A donor must have a non-null value in
#    the particular missing column and at least one comparable observed feature.
#    Other columns in that donor may be null. Skip comparisons missing on either side.
# 4. Numerical distance = absolute difference divided by the reference-column range.
#    A categorical match contributes 0; a mismatch contributes 1, irrespective
#    of the category's assigned numerical code. Constant numerical features are skipped.
# 5. Average the comparable distances to get the combined Gower distance.
#    Select the eligible row with the smallest distance (one neighbor, k=1).
# 6. Copy that donor's observed value. Record the source row, distance, comparable
#    feature count and replacement. Repeat for every missing cell; use original
#    observed donors rather than treating earlier estimates as observations.
#    No comparable donor means the missing value remains unresolved for review.
def gower_impute(reference, query, categorical, audit=None):
    result = query.copy()
    prepared = {}
    for col in reference.columns:
        if col in categorical:
            v = reference[col].to_numpy(dtype=object)
            valid = reference[col].notna().to_numpy()
            width = None
        else:
            v = pd.to_numeric(reference[col]).to_numpy(dtype=float)
            valid = np.isfinite(v)
            width = np.ptp(v[valid]) if valid.any() else 0.0
        prepared[col] = (v, valid, width)

    for row in query.index[query.isna().any(axis=1)]:
        total = np.zeros(len(reference), dtype=float)
        count = np.zeros(len(reference), dtype=int)
        for col, (v, valid, width) in prepared.items():
            value = query.at[row, col]
            if pd.isna(value):
                continue
            if width is None:
                diff = (v[valid] != value).astype(float)
            elif width > 0:
                diff = np.abs(v[valid] - float(value)) / width
            else:
                continue
            total[valid] += diff
            count[valid] += 1

        distance = np.full(len(reference), np.inf)
        np.divide(total, count, out=distance, where=count > 0)
        for col in query.columns[query.loc[row].isna()]:
            _, valid, _ = prepared[col]
            eligible = np.where(valid, distance, np.inf)
            best = int(eligible.argmin())
            if np.isfinite(eligible[best]):
                result.at[row, col] = reference.iloc[best][col]
                if audit is not None:
                    audit.append({"Excel Row": int(row)+2, "Column Name": col,
                                  "Reference Excel Row": int(reference.index[best])+2,
                                  "Distance": float(eligible[best]), "Comparable Count": int(count[best]),
                                  "Replacement Value": reference.iloc[best][col]})

    # Any unresolved cells stay missing here; the model pipeline uses
    # training-fitted median / most-frequent fallback if needed.
    return result

# PHASE 2: Impute with Gower distance (one closest original donor per missing cell).
# PHASE 2 METHODOLOGY: RUN THE KNN IMPUTATION ON THE DEVELOPMENT DATA
# Use the missing-value and column-type information from phase 1. Apply the
# nearest-neighbor procedure above to every missing independent value. Export
# the imputed dataset and one report listing the donor selected for each cell.
# Check that originally observed values have not changed and report unresolved
# cells separately. Stop before column screening if any remain unresolved.
def impute_training(raw,features,categorical,folder):
    audit=[]
    result=raw.copy()
    result[features]=gower_impute(raw[features],raw[features],categorical,audit)
    pd.DataFrame(audit,columns=["Excel Row","Column Name","Reference Excel Row","Distance","Comparable Count","Replacement Value"]).to_excel(folder/"KNN_Imputation_Report.xlsx",index=False)
    unresolved=[{"Excel Row":int(row)+2,"Column Name":col,"Reason":"No eligible reference"} for col in features for row in result.index[result[col].isna()]]
    pd.DataFrame(unresolved,columns=["Excel Row","Column Name","Reason"]).to_excel(folder/"Unresolved_Missing_Values.xlsx",index=False)
    result.to_excel(folder/"KNN_Imputed_Dataset.xlsx",index=False)
    assert (raw.notna() & raw.eq(result)).to_numpy().sum()==raw.notna().to_numpy().sum()
    print(f"KNN replacements: {len(audit)}; unresolved: {len(unresolved)}",flush=True)
    if unresolved:
        raise ValueError("Unresolved training missing values; inspect the report and obtain valid data before association screening.")
    return result

# =============================================================================
# PHASE 3 — RELATIONSHIP, VARIANCE AND COLUMN CLASSIFICATION
# =============================================================================
# PHASE 3: Screen relationships with every other independent column and SalePrice.
# PHASE 3 METHODOLOGY: CLASSIFY EVERY INDEPENDENT COLUMN INTO FOUR SETS
# Traverse each feature except Id and SalePrice. Check its relationship with
# every other independent feature and separately with the dependent feature.
# Use Pearson, Spearman, Kendall, Cramer's V, correlation ratio and adjusted
# mutual information as applicable to the two variable types. A score of 0.30
# or above is the chosen experiment threshold, not proof of predictive importance.
# Also check numerical variance or the categorical distinct count (one category
# means constant). Record all comparisons and the category in one Excel sheet.
#
# SET 1: Both relationships detected + nonconstant -> Important (keep fixed).
# SET 2: Only one relationship detected + nonconstant -> Doubtful (experiment).
# SET 3: Neither detected + nonconstant -> Doubtful (experiment).
# SET 4: Constant numerical or categorical feature -> Unnecessary (remove).
# Lack of a detected relationship alone is not sufficient for removal.
# Important is a provisional screening label, not a scientific guarantee.
# Do not discard doubtful columns until the model-specific grid comparison.
def classify_columns(df,features,categorical,folder):
    target=TARGET
    # Example screening thresholds, not universal rules.
    thresholds = {
        "Pearson": 0.30, "Spearman": 0.30, "Kendall": 0.30,
        "Cramer's V": 0.30, "Correlation ratio": 0.30,
        "Adjusted mutual information": 0.30
    }

    if df[features + [target]].isna().any().any():
        raise ValueError("Resolve remaining missing values first.")
    if df[target].nunique() < 2:
        raise ValueError("The dependent variable must vary.")

    # 2. Prepare the distinct counts and the numerical bins for AMI.
    distinct = df[features + [target]].nunique()
    binned = {}
    for col in features + [target]:
        if col in categorical:
            binned[col] = df[col]
        elif distinct[col] > 1:
            binned[col] = pd.qcut(
                df[col], q=min(10, distinct[col]), duplicates="drop"
            ).cat.codes

    # 3. Calculate applicable relationship scores for a pair.
    def compare(col1, col2):
        if distinct[col1] <= 1 or distinct[col2] <= 1:
            return {}

        x, y = df[col1], df[col2]
        x_cat, y_cat = col1 in categorical, col2 in categorical
        scores = {}

        if not x_cat and not y_cat:
            # Linear and monotonic relationships.
            for method in ["pearson", "spearman", "kendall"]:
                scores[method.capitalize()] = abs(x.corr(y, method=method))

        elif x_cat and y_cat:
            # Association between two categorical columns.
            table = pd.crosstab(x, y)
            chi2 = chi2_contingency(table, correction=False)[0]
            denominator = table.to_numpy().sum() * (min(table.shape) - 1)
            scores["Cramer's V"] = np.sqrt(chi2 / denominator)

        else:
            # Association between a category and a numerical value.
            category, number = (x, y) if x_cat else (y, x)
            mean = number.mean()
            between = sum(
                len(group) * (group.mean() - mean) ** 2
                for _, group in number.groupby(category)
            )
            total = ((number - mean) ** 2).sum()
            scores["Correlation ratio"] = np.sqrt(np.clip(between / total, 0, 1))

        # Additional nonlinear/dependence screening, using numerical bins.
        if binned[col1].nunique() > 1 and binned[col2].nunique() > 1:
            scores["Adjusted mutual information"] = max(
                0.0, adjusted_mutual_info_score(binned[col1], binned[col2])
            )

        return scores

    # 4. Traverse the independent columns one by one.
    records = []
    cache = {}  # Reuse scores when reversing a pair.

    for col in features:
        constant = distinct[col] <= 1
        variance = None if col in categorical else df[col].var(ddof=0)
        related_columns = []
        comparison_details = []
        best_other = {method: None for method in thresholds}
        target_scores = {}

        if not constant:
            # Compare this column with every OTHER independent column.
            for other in features:
                if col == other or distinct[other] <= 1:
                    continue

                pair = tuple(sorted([col, other]))
                if pair not in cache:
                    cache[pair] = compare(col, other)
                scores = cache[pair]

                for method, score in scores.items():
                    if pd.notna(score):
                        if best_other[method] is None or score > best_other[method]:
                            best_other[method] = score

                detected = [
                    method for method, score in scores.items()
                    if pd.notna(score) and score >= thresholds[method]
                ]
                if detected:
                    related_columns.append(other)

                detail = "; ".join(
                    f"{m}={v:.3f}" for m, v in scores.items() if pd.notna(v)
                )
                comparison_details.append(f"{other}: {detail}")

            # Compare the same column with SalePrice.
            target_scores = compare(col, target)

        with_independent = bool(related_columns)
        with_dependent = any(
            pd.notna(score) and score >= thresholds[method]
            for method, score in target_scores.items()
        )

        # 5. Apply the four conditions.
        if constant:
            set_number, category = 4, "Unnecessary"
        elif with_independent and with_dependent:
            set_number, category = 1, "Important"
        elif with_independent or with_dependent:
            set_number, category = 2, "Doubtful"
        else:
            set_number, category = 3, "Doubtful"

        # 6. Record THIS column in the same list.
        record = {
            "Column Name": col,
            "Category": category,
            "Set": set_number,
            "Type": "Categorical" if col in categorical else "Numerical",
            "Variance": variance,
            "Distinct Count": distinct[col],
            "Relationship with Independent Columns":
                "N/A" if constant else "Yes" if with_independent else "No",
            "Relationship with Dependent Column":
                "N/A" if constant else "Yes" if with_dependent else "No",
            "Related Independent Columns": ", ".join(related_columns),
        }

        for method in thresholds:
            record[f"Strongest independent - {method}"] = best_other[method]
            record[f"Target - {method}"] = target_scores.get(method)

        record["Thresholds used"] = "; ".join(
            f"{m}={v}" for m, v in thresholds.items()
        )
        record["All independent comparisons"] = " | ".join(comparison_details)
        records.append(record)

    report = pd.DataFrame(records)
    report.to_excel(folder/"Column_Classification.xlsx", sheet_name="Column Classification", index=False)
    print(report["Category"].value_counts().to_dict(),flush=True)
    return report

# =============================================================================
# PHASE 4 — CANDIDATE REGRESSION ALGORITHMS AND HYPERPARAMETERS
# =============================================================================
# Define the agreed grids before model experiments; these are definitions only.
# 1.0 for max_features means all features, not exactly one feature.
# Define the candidate models because SalePrice is a continuous dependent variable.
# For each candidate, list every permitted hyperparameter value before fitting.
# Grid search will generate the Cartesian product, not randomly sample it.
MODELS = {
    "Linear Regression": (LinearRegression, {"fit_intercept": [True, False]}),
    "Ridge Regression": (Ridge, {"alpha": [0.1, 1, 10]}),
    "Lasso Regression": (Lasso, {"alpha": [0.1, 1, 10], "max_iter": [1000, 5000]}),
    "Elastic Net": (ElasticNet, {"alpha": [0.1, 1], "l1_ratio": [0.25, 0.75]}),
    "Decision Tree Regression": (
        lambda: DecisionTreeRegressor(random_state=SEED),
        {"max_depth": [3, 5], "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]},
    ),
    "Random Forest Regression": (
        lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [50, 100], "max_depth": [5, 10],
         "min_samples_split": [2, 5], "min_samples_leaf": [1, 2],
         "max_features": [0.5, 1.0]},
    ),
    "Gradient Boosting Regression": (
        lambda: GradientBoostingRegressor(random_state=SEED),
        {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1],
         "max_depth": [2, 3], "subsample": [0.8, 1.0]},
    ),
    "KNN Regression": (KNeighborsRegressor, {"n_neighbors": [3, 5], "weights": ["uniform", "distance"]}),
    "Support Vector Regression": (SVR, {"C": [1, 10], "epsilon": [0.1, 0.2], "kernel": ["linear", "rbf"]}),
}

# =============================================================================
# PHASE 5 — CROSS-VALIDATION, MODEL INPUT PREPARATION AND RMSE
# =============================================================================
# Prepare each fixed cross-validation split once.
# METHODOLOGY: KEEP CROSS-VALIDATION TRAINING AND VALIDATION SEPARATE
# Split the development data into five fixed partitions. Each iteration uses four
# partitions (80%) to fit and the remaining one (20%) to validate. Impute both
# using only the four training partitions as the donor pool. Repeat five times,
# so every row is in validation exactly once; reuse these splits for every model.
def prepare_folds(raw_X, y, categorical, splits):
    folds = []
    for fold_number, (train_index, val_index) in enumerate(splits, 1):
        train_raw = raw_X.iloc[train_index]
        validation_raw = raw_X.iloc[val_index]
        train_X = gower_impute(train_raw, train_raw, categorical)
        validation_X = gower_impute(train_raw, validation_raw, categorical)
        folds.append((train_X, y.iloc[train_index], validation_X, y.iloc[val_index]))
        print(f"Prepared CV fold {fold_number}/{len(splits)}", flush=True)
    return folds

# Model-specific preprocessing, fit only on each training fold.
# METHODOLOGY: PREPARE EACH MODEL INPUT
# Scale numerical features and one-hot encode categories so arbitrary category
# codes do not imply ordinal spacing. Fit these transformations on training only.
# For any unresolved model-input cells, a training-fitted median/mode is the fallback.
# SVR additionally scales the target for fitting and reverses that scale for predictions.
def create_model(algorithm, params, columns, categorical):
    factory, _ = MODELS[algorithm]
    model = factory()
    model.set_params(**params)
    numerical = [c for c in columns if c not in categorical]
    cats = [c for c in columns if c in categorical]
    transforms = []
    if numerical:
        transforms.append(("numeric", Pipeline([
            ("missing", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numerical))
    if cats:
        transforms.append(("categorical", Pipeline([
            ("missing", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cats))
    if algorithm == "Support Vector Regression":
        # Standardize prices for the SVR fit; predictions convert back to dollars.
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return Pipeline([("preprocess", ColumnTransformer(transforms)), ("model", model)])

# RMSE measures prediction error in dollars. Lower values mean better predictions.
# Compute errors using actual versus predicted prices; calculate RMSE for each split.
def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))

# PHASE 5 PREPARATION: USE THE SAME FIVE FOLDS FOR ALL ALGORITHMS
# Fit the numerical and categorical transformations independently in each
# training fold, then transform its validation fold. Map encoded columns back
# to the original feature so removal drops every one-hot component of that feature.
# Reuse these fold matrices to make the exhaustive comparisons faster.
def prepare_encoded_folds(raw,features,y,cats):
    folds=prepare_folds(raw[features],y,cats,list(KFold(n_splits=5,shuffle=True,random_state=42).split(raw)))
    encoded=[]
    for tr,ty,va,vy in folds:
        num=[c for c in features if c not in cats]
        cat=[c for c in features if c in cats]
        transforms=[
          ('numeric',Pipeline([('missing',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),num),
          ('categorical',Pipeline([('missing',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat) ]
        ct=ColumnTransformer([t for t in transforms if t[2]])
        tx=ct.fit_transform(tr);vx=ct.transform(va)
        # Map encoded columns to original columns.
        feature_ix={c:[i] for i,c in enumerate(num)}
        i=len(num)
        if cat:
            one=ct.named_transformers_['categorical'].named_steps['encode']
            for c,levels in zip(cat,one.categories_):
                feature_ix[c]=list(range(i,i+len(levels)));i+=len(levels)
        assert i==tx.shape[1]
        encoded.append((tx,ty.to_numpy(),vx,vy.to_numpy(),feature_ix,num+cat))
    return encoded

# =============================================================================
# PHASE 6 — GRID SEARCH AND SEQUENTIAL DOUBTFUL-COLUMN SELECTION
# =============================================================================
# PHASE 6: Cross-validation and grid search. Each worker receives the same prepared folds.
FOLDS=None
def init_worker(folds):
    global FOLDS
    FOLDS=folds

# For one algorithm, one feature set, one fold and a grid parameter combination:
# Fit on 80% of the development data, predicting both that training portion and
# the 20% validation portion. Record RMSE separately. Repeat for all five folds.
# The equivalent precomputed SVR kernels and warm-started ensemble tree counts
# are execution optimizations; no grid combinations are skipped.
def task(name,cols,fi,group):
    tx,ty,vx,vy,mapping,order=FOLDS[fi]
    ix=[i for c in order if c in cols for i in mapping[c]]
    X=np.ascontiguousarray(tx[:,ix]);V=np.ascontiguousarray(vx[:,ix]);out=[]
    if name=='Support Vector Regression':
        scaler=StandardScaler();ys=scaler.fit_transform(ty.reshape(-1,1)).ravel()
        # Precomputed kernel is mathematically identical to the original kernel.
        kind=group[0][1]['kernel']; gamma=1/(X.shape[1]*X.var()) if X.var()>0 else 1.
        if kind=='linear': K=linear_kernel(X); KV=linear_kernel(V,X)
        else: K=rbf_kernel(X,gamma=gamma); KV=rbf_kernel(V,X,gamma=gamma)
        for idx,params in group:
            m=SVR(C=params['C'],epsilon=params['epsilon'],kernel='precomputed',cache_size=256)
            m.fit(K,ys);a=scaler.inverse_transform(m.predict(K).reshape(-1,1)).ravel();b=scaler.inverse_transform(m.predict(KV).reshape(-1,1)).ravel();out.append((idx,fi,rmse(ty,a),rmse(vy,b)))
    elif name in ["Random Forest Regression", "Gradient Boosting Regression"]:
        m=None
        for idx,params in sorted(group,key=lambda x:x[1]['n_estimators']):
            if m is None:
                m=MODELS[name][0]();m.set_params(**params,warm_start=True)
                if name=="Random Forest Regression":m.set_params(n_jobs=1)
            else:m.set_params(n_estimators=params['n_estimators'])
            m.fit(X,ty);out.append((idx,fi,rmse(ty,m.predict(X)),rmse(vy,m.predict(V))))
    else:
        for idx,params in group:
            m=MODELS[name][0]();m.set_params(**params);m.fit(X,ty);out.append((idx,fi,rmse(ty,m.predict(X)),rmse(vy,m.predict(V))))
    return out

# Generate all hyperparameter combinations. For each combination average the
# five training RMSEs and five validation RMSEs independently. The gap is
# recorded as validation RMSE minus training RMSE later. A small gap alone
# does not prove a model is good; the lowest validation RMSE is our selection rule.
def evaluate(name,cols,pool):
    configs=list(ParameterGrid(MODELS[name][1]));groups={}
    for i,p in enumerate(configs):
        key=tuple((k,v) for k,v in p.items() if k!='n_estimators') if name in ['Random Forest Regression','Gradient Boosting Regression'] else (i,)
        groups.setdefault(key,[]).append((i,p))
    # Interleave fold tasks so each model has parallel work.
    futs=[pool.submit(task,name,tuple(cols),fi,g) for g in groups.values() for fi in range(5)]
    tr=np.empty((len(configs),5));va=np.empty_like(tr)
    for f in as_completed(futs):
        for i,fi,a,b in f.result():tr[i,fi]=a;va[i,fi]=b
    return [(p,float(tr[i].mean()),float(va[i].mean())) for i,p in enumerate(configs)]


# PHASE 6 METHODOLOGY: WITH AND WITHOUT EACH DOUBTFUL COLUMN (GRID SEARCH)
# 1. Start a new algorithm with all Important and Doubtful columns; exclude
#    Unnecessary columns. Never include Id or SalePrice as input features.
# 2. Pick the first doubtful column. Remove it temporarily (WITHOUT version).
#    For every hyperparameter combination, use 5-fold CV and record the algorithm,
#    column, version, combination, average training RMSE, average validation RMSE
#    and their difference. Do not stop early based on the difference.
# 3. Add the same column back (WITH version) and repeat the identical full grid.
# 4. Find the lowest average validation RMSE from each version. Keep the
#    column if the WITH version improves it; otherwise remove the column.
#    If there is an exact tie, remove it. The training RMSE and gap remain in
#    the report for diagnosis, but do not outrank validation RMSE.
# 5. Repeat for the next doubtful column using the current feature set.
#    Record each keep/remove decision and the remaining count.
# 6. Finalize the feature set and best grid combination for this algorithm.
#    Start every other algorithm independently from the original Important +
#    Doubtful lists. Different algorithms can retain different columns.
# 7. Store every combination and decision in CSV as the run progresses;
#    the final Excel workbook consolidates them. Reuse exact prior feature-set
#    results instead of repeating identical fits. Resume from saved decisions.
def run_algorithm(name,pool,out,features,important,doubtful):
    start=time.time();safe=name.replace(' ','_');ep=out/(safe+'_experiments.csv');dp=out/(safe+'_decisions.csv');current=[c for c in features if c in set(important+doubtful)];cache={};removed=[];ncomb=len(list(ParameterGrid(MODELS[name][1])))
    if not dp.exists():
        pd.DataFrame(columns=DECISION_HEADERS).to_csv(dp,index=False)
        pd.DataFrame(columns=EXPERIMENT_HEADERS).to_csv(ep,index=False)
    dec=pd.read_csv(dp);exp=pd.read_csv(ep)
    # Reconstruct cache for all completed steps from existing logs.
    for i,row in dec.iterrows():
        col=row['Column'];assert col==doubtful[i];without=[c for c in current if c!=col]
        for version,cols in [('Without',without),('With',current)]:
            rows=exp[(exp['Doubtful column']==col)&(exp.Version==version)].sort_values('Combination');assert len(rows)==ncomb
            cache[tuple(cols)]=[(json.loads(t['Hyperparameters']),float(t['Avg training RMSE']),float(t['Avg validation RMSE'])) for _,t in rows.iterrows()]
        if row.Decision=='Remove':current=without;removed.append(col)
        assert len(current)==row['Remaining features']
    # Drop any trailing records from interrupted, uncommitted columns (backup is retained).
    valid=exp[exp['Doubtful column'].isin(dec.Column)]
    if len(valid)!=len(exp):
        import shutil
        shutil.copy2(ep,ep.with_suffix('.before_resume.csv'));valid.to_csv(ep,index=False)
    with ep.open('a',newline='') as ef,dp.open('a',newline='') as df:
        ew=csv.writer(ef);dw=csv.writer(df)
        def grid(cols,col,version):
            k=tuple(cols);reuse=k in cache
            if not reuse:cache[k]=evaluate(name,cols,pool)
            for j,(params,tr,va) in enumerate(cache[k],1):ew.writerow([name,col,version,j,json.dumps(params),len(cols),tr,va,va-tr,'Yes' if reuse else 'No'])
            ef.flush();os.fsync(ef.fileno());return min(cache[k],key=lambda a:a[2])
        for i,col in enumerate(doubtful[len(dec):],len(dec)+1):
            without=[c for c in current if c!=col]
            if not without:
                raise ValueError("Cannot remove the only remaining feature; revise initial screening for this dataset.")
            a=grid(without,col,'Without');b=grid(current,col,'With')
            if b[2]<a[2]:decision='Keep';best=b
            else:decision='Remove';current=without;removed.append(col);best=a
            dw.writerow([name,col,json.dumps(a[0]),a[1],a[2],a[2]-a[1],json.dumps(b[0]),b[1],b[2],b[2]-b[1],decision,len(current)]);df.flush();os.fsync(df.fileno())
            print(f'{name}: {i}/{len(doubtful)} {col} {decision}, best {best[2]:.2f}, elapsed {time.time()-start:.1f}s',flush=True)
        best=grid(current,'(Final feature set)','Final')
    d={'Algorithm':name,'Final feature count':len(current),'Doubtful columns removed':len(removed),'Removed columns':', '.join(removed),'Final columns':', '.join(current),'Best hyperparameters':json.dumps(best[0]),'Avg training RMSE':best[1],'Avg validation RMSE':best[2],'Difference (val - train)':best[2]-best[1]};final_path=out/(safe+'_final.json')
    temporary=final_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(d,indent=2))
    temporary.replace(final_path)
    print('COMPLETE',d,flush=True)


EXPERIMENT_HEADERS=["Algorithm","Doubtful column","Version","Combination","Hyperparameters","Feature count","Avg training RMSE","Avg validation RMSE","Difference (val - train)","Reused identical fit"]
DECISION_HEADERS=["Algorithm","Column","Best without params","Without train RMSE","Without validation RMSE","Without difference","Best with params","With train RMSE","With validation RMSE","With difference","Decision","Remaining features"]

# =============================================================================
# PHASE 7 — COMPLETE WORKFLOW, FINAL MODEL SELECTION AND TESTING
# =============================================================================
# Main entry point: executes the complete workflow in chronological order.
# FINAL MODEL SELECTION AND TESTING METHODOLOGY
# Run phases 1-6 on the labeled development data only. Compare the final
# validation RMSE of all nine candidate algorithms and select the lowest.
# Refit the winning model and its selected hyperparameters on 100% of the
# development data using its final feature list. Only then read test.csv:
# use training-derived donors/transforms, predict SalePrice and export the CSV.
# Do not restart the competition on the test data. Kaggle does not include
# actual test SalePrice, so no test RMSE or accuracy can be stated locally.
# The complete-development screening is a limitation: the CV scores guide model
# selection, but an outer held-out evaluation is required for an unbiased estimate.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,default=Path('train.csv'))
    parser.add_argument('--test',type=Path,default=Path('test.csv'))
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--workers',type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument('--numeric-categories',nargs='*',default=['MSSubClass'],help='Use the data dictionary to identify numeric category codes.')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();folder=args.output;folder.mkdir(parents=True,exist_ok=True)
    if args.workers<1:raise ValueError('workers must be positive')
    # Step 1: Read the labeled development dataset and validate required columns.
    raw=pd.read_csv(args.train)
    if not {ID,TARGET}.issubset(raw.columns) or raw[ID].isna().any() or not raw[ID].is_unique or raw[TARGET].isna().any():
        raise ValueError('Training dataset needs unique observed Id values and observed SalePrice.')
    if not pd.api.types.is_numeric_dtype(raw[TARGET]) or raw[TARGET].nunique()<2 or not np.isfinite(raw[TARGET]).all():
        raise ValueError('SalePrice must be a varying, finite numerical target.')
    if len(raw)<10:raise ValueError('At least 10 training rows are required for this workflow.')
    manifest={'train_sha256':hashlib.sha256(args.train.read_bytes()).hexdigest(),'numeric_categories':sorted(args.numeric_categories),'seed':SEED,'folds':5,'grid':{k:v[1] for k,v in MODELS.items()},'workflow_version':1}
    checkpoint=folder/'Run_Manifest.json'
    if checkpoint.exists() and json.loads(checkpoint.read_text())!=manifest:
        raise ValueError('Input or settings changed. Use a new output folder to avoid mixing experiments.')
    checkpoint.write_text(json.dumps(manifest,indent=2))
    # Step 2: Record missing values, classify types, and export category codes.
    features,cats=inspect_data(raw,folder,args.numeric_categories)
    # Step 3: Replace missing independent values using the nearest donor.
    imputed=impute_training(raw,features,cats,folder)
    # Step 4: Classify Important, Doubtful and Unnecessary columns.
    report=classify_columns(imputed,features,cats,folder)
    if args.prepare_only:return
    important=report.loc[report.Category=='Important','Column Name'].tolist()
    doubtful=report.loc[report.Category=='Doubtful','Column Name'].tolist()
    if not important and not doubtful:raise ValueError('No varying independent features.')
    # Step 5: Prepare identical five-fold cross-validation splits.
    y=raw[TARGET]
    folds=prepare_encoded_folds(raw,features,y,cats)
    # Step 6: Grid search WITH and WITHOUT doubtful columns for each algorithm.
    # Each independently starts with important + doubtful columns; checkpoints are per algorithm.
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(folds,)) as pool:
        for name in MODELS:
            if not (folder/(name.replace(' ','_')+'_final.json')).exists():
                run_algorithm(name,pool,folder,features,important,doubtful)
    # Step 7: Pick the winning model by lowest average validation RMSE.
    results=[json.loads((folder/(name.replace(' ','_')+'_final.json')).read_text()) for name in MODELS]
    summary=pd.DataFrame(results).sort_values('Avg validation RMSE').reset_index(drop=True)
    winner=min(results,key=lambda d:d['Avg validation RMSE'])
    summary['Selected model']=np.where(summary.Algorithm==winner['Algorithm'],'YES','NO')
    summary.to_csv(folder/'Model_Comparison.csv',index=False)
    columns=winner['Final columns'].split(', ');params=json.loads(winner['Best hyperparameters']);algorithm=winner['Algorithm']
    print('WINNER',algorithm,winner['Avg validation RMSE'],flush=True)
    # Step 8: Refit the winner, then use the test dataset only once.
    # Fit once on 100% of the training data; apply only this model to the test file.
    model=create_model(algorithm,params,columns,cats);model.fit(imputed[columns],y)
    test_info=[{'Item':'Selected model','Result':algorithm},{'Item':'Validation RMSE','Result':winner['Avg validation RMSE']}]
    if args.test.exists():
        test=pd.read_csv(args.test)
        if ID not in test or test[ID].isna().any() or not test[ID].is_unique or set(test[ID])&set(raw[ID]):
            raise ValueError('Independent test IDs are invalid or overlap with training IDs.')
        if set(features)-set(test.columns):raise ValueError('Test dataset is missing independent columns.')
        test_X=gower_impute(raw[features],test[features],cats);predicted=model.predict(test_X[columns]);assert np.isfinite(predicted).all()
        test_info.append({'Item':'Test rows','Result':len(test)})
        # House prices must be positive for Kaggle logarithmic RMSE.
        clipped=int((predicted<1).sum());predicted=np.clip(predicted,1,None)
        pd.DataFrame({ID:test[ID],TARGET:predicted}).to_csv(folder/'Final_Test_Predictions.csv',index=False)
        test_info.append({'Item':'Predictions clipped to $1','Result':clipped})
        if TARGET in test and test[TARGET].notna().all():
            test_info.extend([{'Item':'Test RMSE','Result':rmse(test[TARGET],predicted)},{'Item':'Test MAE','Result':mean_absolute_error(test[TARGET],predicted)},{'Item':'Test R2','Result':r2_score(test[TARGET],predicted)}])
        else:test_info.append({'Item':'Status','Result':'Actual test SalePrice not available. Submit predictions to Kaggle for official score.'})
    else:test_info.append({'Item':'Status','Result':'No test file supplied.'})
    # Step 9: Export the grid-search evidence and final conclusion.
    experiments=pd.concat([pd.read_csv(folder/(n.replace(' ','_')+'_experiments.csv')) for n in MODELS],ignore_index=True)
    decisions=pd.concat([pd.read_csv(folder/(n.replace(' ','_')+'_decisions.csv')) for n in MODELS],ignore_index=True)
    with pd.ExcelWriter(folder/'Regression_Grid_Search_Results.xlsx',engine='openpyxl') as writer:
        experiments.to_excel(writer,sheet_name='All Grid Search Results',index=False)
        decisions.to_excel(writer,sheet_name='Column Decisions',index=False)
        summary.to_excel(writer,sheet_name='Final Model Comparison',index=False)
        pd.DataFrame(test_info).to_excel(writer,sheet_name='Final Test',index=False)
        pd.DataFrame({'Method':['Full development association screening; validation is for selection, not unbiased evaluation.','Same five folds; full original hyperparameter grids; lowest validation RMSE wins.','One-hot encoding and numerical scaling learned within each fold.','SVR uses equivalent precomputed kernels; ensemble 50/100 fits reuse trees.','Only the selected algorithm is refitted and tested.']}).to_excel(writer,sheet_name='Method',index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
    print('Final outputs saved in',folder,flush=True)

if __name__=='__main__':
    main()

# =============================================================================
# FINAL CONCLUSION: ACTUAL COMPUTED KAGGLE HOUSE PRICES EXPERIMENT
# =============================================================================
# Research objective: predict SalePrice (continuous) and compare feature selection
# and hyperparameter tuning independently for nine regression algorithms.
# Dataset: 1,460 labeled rows, 81 original columns (Id + 79 features + SalePrice).
# Phase 1: 7,829 missing independent cells; 44 categorical + 35 numerical features.
# Phase 2: All 7,829 missing cells imputed; zero unresolved training cells.
# Phase 3: 40 Important, 39 Doubtful, 0 Unnecessary.
# Phase 6: All 39 Doubtful columns evaluated for all nine algorithms, using
# exhaustive WITH/WITHOUT grid search and identical five-fold partitions.
# 
# Actual average RMSE in dollars (lower validation RMSE is better):
# Algorithm                      Train RMSE   Valid RMSE   Gap (val-train)  Kept
# Support Vector Regression         6863.81     26421.58          19557.77    57
# Gradient Boosting Regression     13632.21     28019.82          14387.61    76
# Random Forest Regression         13388.95     28421.68          15032.73    76
# Lasso Regression                 22384.23     31569.09           9184.86    58
# Ridge Regression                 25014.00     31922.45           6908.45    55
# Elastic Net                      26305.68     31960.43           5654.75    55
# Linear Regression                22229.27     31965.51           9736.24    55
# KNN Regression                      62.07     33473.96          33411.88    55
# Decision Tree Regression         28553.84     38634.58          10080.75    75
#
# Winner: Support Vector Regression.
# Best hyperparameters: {"C": 10, "epsilon": 0.1, "kernel": "rbf"}.
# 57 retained independent features; 22 doubtful features removed.
# Lowest average validation RMSE: $26,421.58.
# The training-validation gap is $19,557.77; the gap
# suggests substantial overfitting risk despite SVR's superior validation result.
# The reported RMSE is on the original dollar scale, not Kaggle's official log score.
# The choice is conditional on the candidate grids, screening and validation splits.
# Results came from the completed original grid-search runs. This consolidated
# script has been verified on the actual preprocessing data and a small end-to-end
# test; the entire original Kaggle experiment was not rerun in this single file.
#
# Removed columns:
# Street, LotShape, LandContour, LandSlope, Condition2, BldgType, HouseStyle,
# RoofStyle, ExterCond, BsmtCond, BsmtFinSF2, Heating, CentralAir,
# LowQualFinSF, BsmtHalfBath, 3SsnPorch, ScreenPorch, PoolArea, Fence,
# MiscVal, MoSold, YrSold
# Retained columns:
# MSSubClass, MSZoning, LotFrontage, LotArea, Alley, Utilities, LotConfig,
# Neighborhood, Condition1, OverallQual, OverallCond, YearBuilt,
# YearRemodAdd, RoofMatl, Exterior1st, Exterior2nd, MasVnrType, MasVnrArea,
# ExterQual, Foundation, BsmtQual, BsmtExposure, BsmtFinType1, BsmtFinSF1,
# BsmtFinType2, BsmtUnfSF, TotalBsmtSF, HeatingQC, Electrical, 1stFlrSF,
# 2ndFlrSF, GrLivArea, BsmtFullBath, FullBath, HalfBath, BedroomAbvGr,
# KitchenAbvGr, KitchenQual, TotRmsAbvGrd, Functional, Fireplaces,
# FireplaceQu, GarageType, GarageYrBlt, GarageFinish, GarageCars, GarageArea,
# GarageQual, GarageCond, PavedDrive, WoodDeckSF, OpenPorchSF, EnclosedPorch,
# PoolQC, MiscFeature, SaleType, SaleCondition
#
# Phase 7: Winner refitted on all 1,460 training rows; generated 1,459
# Kaggle test SalePrice predictions, all finite and positive (zero clipped).
# Actual test prices are hidden, so an official Kaggle score is not available.

# Additional experiment notes (moved from the opening documentation):
# Experimental design: original user-agreed Gower nearest-neighbor imputation,
# association screening, sequential one-at-a-time feature selection and exhaustive grids.
# The preliminary association screening uses the full development set; validation
# scores are for model selection, not unbiased estimates. The test file is not read
# until ALL nine candidates finish and one winner has been selected. For unbiased
# research estimates, nest feature screening and tuning in an outer validation loop.
# Kaggle's hidden test targets are not available, so this script generates a submission
# rather than inventing test accuracy. No network calls or credentials are required.
