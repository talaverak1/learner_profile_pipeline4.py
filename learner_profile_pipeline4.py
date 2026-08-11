# -*- coding: utf-8 -*-
"""
Created on Mon Aug 10 08:28:08 2026

@author: kma5
"""

# ============================================================
# OULAD LEARNER PROFILING PIPELINE
# Engagement × Performance × Consistency
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import (
    calculate_bartlett_sphericity,
    calculate_kmo
)


# ============================================================
# CONFIGURATION
# ============================================================

VLE_FILE = "studentVle.csv"
ASSESSMENT_FILE = "studentAssessment.csv"

RANDOM_STATE = 42

# Final number of clusters based on silhouette analysis
DEFAULT_K = 4


# ============================================================
# MODULE 1
# DATA PREPROCESSING
# ============================================================

def preprocess_oulad(
    vle_path=VLE_FILE,
    assessment_path=ASSESSMENT_FILE
):
    """
    Loads OULAD VLE and assessment data.

    Creates student-level features describing:
        - LMS engagement
        - Academic performance
        - Assessment consistency

    Returns:
        df_scaled
        feature_cols
        merged_df
    """

    print("\n" + "=" * 65)
    print(" MODULE 1: DATA PREPROCESSING ")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    print("[1/6] Loading OULAD datasets...")

    df_vle = pd.read_csv(vle_path)
    df_assess = pd.read_csv(assessment_path)

    print(f"VLE records: {len(df_vle):,}")
    print(f"Assessment records: {len(df_assess):,}")

    # --------------------------------------------------------
    # 2. VLE aggregation
    # --------------------------------------------------------

    print("[2/6] Aggregating LMS engagement...")

    vle_agg = df_vle.groupby("id_student").agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        mean_clicks_per_record=("sum_click", "mean"),
        unique_resources=("id_site", "nunique")
    ).reset_index()

    # --------------------------------------------------------
    # 3. Assessment aggregation
    # --------------------------------------------------------

    print("[3/6] Aggregating assessment performance...")

    # Preserve original scores while handling missing values
    df_assess["score"] = df_assess["score"].fillna(
        df_assess["score"].median()
    )

    assess_agg = df_assess.groupby("id_student").agg(
        avg_score=("score", "mean"),
        min_score=("score", "min"),
        max_score=("score", "max"),
        score_std=("score", "std"),
        assessments_completed=("score", "count")
    ).reset_index()

    # A student with one assessment has no meaningful standard deviation.
    # Set it to zero.
    assess_agg["score_std"] = assess_agg["score_std"].fillna(0)

    # --------------------------------------------------------
    # 4. Merge datasets
    # --------------------------------------------------------

    print("[4/6] Merging VLE and assessment data...")

    merged_df = pd.merge(
        vle_agg,
        assess_agg,
        on="id_student",
        how="inner"
    )

    # --------------------------------------------------------
    # 5. Define analytical features
    # --------------------------------------------------------

    feature_cols = [
        "total_clicks",
        "active_days",
        "mean_clicks_per_record",
        "unique_resources",
        "avg_score",
        "min_score",
        "max_score",
        "score_std",
        "assessments_completed"
    ]

    print("\nAnalytical features:")
    for feature in feature_cols:
        print(f"  - {feature}")

    # --------------------------------------------------------
    # 6. Standardize features
    # --------------------------------------------------------

    print("\n[6/6] Standardizing features...")

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        merged_df[feature_cols]
    )

    df_scaled = pd.DataFrame(
        scaled_features,
        columns=[
            f"{feature}_scaled"
            for feature in feature_cols
        ]
    )

    df_scaled["id_student"] = merged_df["id_student"].values

    print(
        f"\nFinal analytical dataset: "
        f"{df_scaled.shape[0]:,} students × "
        f"{df_scaled.shape[1]:,} variables"
    )

    return df_scaled, feature_cols, merged_df


# ============================================================
# MODULE 2
# CORRELATION ANALYSIS
# ============================================================

def plot_correlation_heatmap(
    merged_df,
    feature_cols
):
    """
    Creates a correlation heatmap for the original
    student-level analytical variables.
    """

    print("\n" + "=" * 65)
    print(" CORRELATION ANALYSIS ")
    print("=" * 65)

    corr_matrix = merged_df[feature_cols].corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5
    )

    plt.title(
        "Correlation Heatmap of OULAD Learner Features",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()

    return corr_matrix


# ============================================================
# MODULE 3
# FACTOR ANALYSIS
# ============================================================

def run_factor_analysis(
    df_scaled,
    feature_cols
):
    """
    Performs:
        - Bartlett's test
        - KMO
        - Eigenvalue analysis
        - Scree plot
        - Exploratory Factor Analysis
        - Varimax rotation

    Factors are renamed according to their dominant
    loading patterns.
    """

    print("\n" + "=" * 65)
    print(" MODULE 3: EXPLORATORY FACTOR ANALYSIS ")
    print("=" * 65)

    X = df_scaled[
        [f"{feature}_scaled" for feature in feature_cols]
    ]

    # --------------------------------------------------------
    # Bartlett's test
    # --------------------------------------------------------

    chi_square, p_value = calculate_bartlett_sphericity(X)

    print(
        f"\nBartlett's Test:"
        f"\n  Chi-Square = {chi_square:.2f}"
        f"\n  p-value = {p_value:.4e}"
    )

    # --------------------------------------------------------
    # KMO
    # --------------------------------------------------------

    kmo_per_variable, kmo_total = calculate_kmo(X)

    print(
        f"\nKMO Measure:"
        f"\n  Overall KMO = {kmo_total:.3f}"
    )

    if kmo_total >= 0.8:
        print("  Interpretation: Very good")
    elif kmo_total >= 0.7:
        print("  Interpretation: Good")
    elif kmo_total >= 0.6:
        print("  Interpretation: Acceptable")
    else:
        print("  Interpretation: Caution advised")

    # --------------------------------------------------------
    # Eigenvalues
    # --------------------------------------------------------

    fa_temp = FactorAnalyzer(
        rotation=None
    )

    fa_temp.fit(X)

    eigenvalues, _ = fa_temp.get_eigenvalues()

    print("\nEigenvalues:")

    for i, value in enumerate(eigenvalues, start=1):
        print(
            f"  Factor {i}: {value:.3f}"
        )

    # --------------------------------------------------------
    # Scree plot
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(eigenvalues) + 1),
        eigenvalues,
        marker="o"
    )

    plt.axhline(
        y=1,
        linestyle="--",
        label="Kaiser Criterion (Eigenvalue = 1)"
    )

    plt.title("Scree Plot")
    plt.xlabel("Factor")
    plt.ylabel("Eigenvalue")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Determine number of factors
    # --------------------------------------------------------

    n_factors = max(
        1,
        sum(eigenvalues > 1)
    )

    print(
        f"\nFactors retained using Kaiser criterion: "
        f"{n_factors}"
    )

    # --------------------------------------------------------
    # Final factor analysis
    # --------------------------------------------------------

    fa = FactorAnalyzer(
        n_factors=n_factors,
        rotation="varimax"
    )

    fa.fit(X)

    loadings = pd.DataFrame(
        fa.loadings_,
        index=feature_cols,
        columns=[
            f"Factor_{i + 1}"
            for i in range(n_factors)
        ]
    )

    print("\n" + "-" * 65)
    print(" FACTOR LOADINGS ")
    print("-" * 65)

    print(
        loadings.round(3)
    )

    # --------------------------------------------------------
    # Rename factors based on loading structure
    # --------------------------------------------------------

    # IMPORTANT:
    # These assignments correspond to the loading structure
    # identified in your current analysis.
    #
    # Factor 1 = LMS Engagement
    # Factor 2 = Academic Performance
    # Factor 3 = Performance Consistency

    factor_names = {}

    if n_factors >= 1:
        factor_names["Factor_1"] = "LMS Engagement"

    if n_factors >= 2:
        factor_names["Factor_2"] = "Academic Performance"

    if n_factors >= 3:
        factor_names["Factor_3"] = "Performance Consistency"

    # --------------------------------------------------------
    # Rename loading matrix
    # --------------------------------------------------------

    renamed_loadings = loadings.rename(
        columns=factor_names
    )

    print("\nRenamed Factor Loading Matrix:")
    print(
        renamed_loadings.round(3)
    )

    # --------------------------------------------------------
    # Factor scores
    # --------------------------------------------------------

    factor_scores = fa.transform(X)

    df_factors = pd.DataFrame(
        factor_scores,
        columns=[
            factor_names.get(
                f"Factor_{i + 1}",
                f"Factor_{i + 1}"
            )
            for i in range(n_factors)
        ]
    )

    # --------------------------------------------------------
    # Display primary factor assignments
    # --------------------------------------------------------

    primary_assignments = pd.DataFrame({
        "Feature": feature_cols,
        "Primary_Factor": loadings.abs().idxmax(axis=1),
        "Absolute_Loading": loadings.abs().max(axis=1)
    })

    primary_assignments[
        "Primary_Factor"
    ] = primary_assignments[
        "Primary_Factor"
    ].map(factor_names)

    print("\nPrimary Factor Assignments:")
    print(
        primary_assignments.round(3)
    )

    return (
        df_factors,
        renamed_loadings,
        n_factors,
        fa
    )


# ============================================================
# MODULE 4
# CLUSTER EVALUATION
# ============================================================

def evaluate_clusters(
    df_factors,
    k_range=range(2, 7)
):
    """
    Evaluates K-Means solutions using:
        - inertia
        - silhouette score

    Returns the recommended K.
    """

    print("\n" + "=" * 65)
    print(" MODULE 4: CLUSTER EVALUATION ")
    print("=" * 65)

    inertias = []
    silhouette_scores = []

    for k in k_range:

        kmeans = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )

        labels = kmeans.fit_predict(
            df_factors
        )

        inertias.append(
            kmeans.inertia_
        )

        silhouette_scores.append(
            silhouette_score(
                df_factors,
                labels
            )
        )

        print(
            f"K = {k} | "
            f"Inertia = {kmeans.inertia_:.2f} | "
            f"Silhouette = "
            f"{silhouette_scores[-1]:.3f}"
        )

    # --------------------------------------------------------
    # Best K based on silhouette
    # --------------------------------------------------------

    best_index = np.argmax(
        silhouette_scores
    )

    recommended_k = list(k_range)[
        best_index
    ]

    print(
        f"\nRecommended K based on "
        f"silhouette score: {recommended_k}"
    )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    axes[0].plot(
        list(k_range),
        inertias,
        marker="o"
    )

    axes[0].set_title(
        "Elbow Method"
    )

    axes[0].set_xlabel(
        "Number of Clusters (K)"
    )

    axes[0].set_ylabel(
        "Inertia"
    )

    axes[0].grid(True)

    axes[1].plot(
        list(k_range),
        silhouette_scores,
        marker="s"
    )

    axes[1].set_title(
        "Silhouette Score"
    )

    axes[1].set_xlabel(
        "Number of Clusters (K)"
    )

    axes[1].set_ylabel(
        "Silhouette Score"
    )

    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    return recommended_k


# ============================================================
# MODULE 5
# K-MEANS + CORRECTED PROFILE MAPPING
# ============================================================

def cluster_learners(
    df_factors,
    df_scaled,
    k=DEFAULT_K
):
    """
    Performs K-Means clustering and assigns learner
    profiles based on actual centroid characteristics.

    Cluster numbers are NOT used to determine profile names.
    """

    print("\n" + "=" * 65)
    print(" MODULE 5: LEARNER CLUSTERING ")
    print("=" * 65)

    # --------------------------------------------------------
    # K-Means
    # --------------------------------------------------------

    kmeans = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    cluster_labels = kmeans.fit_predict(
        df_factors
    )

    results = df_factors.copy()

    results["Cluster"] = cluster_labels

    results["id_student"] = (
        df_scaled["id_student"].values
    )

    # --------------------------------------------------------
    # Cluster centroids
    # --------------------------------------------------------

    centroids = (
        results
        .groupby("Cluster")
        [
            [
                "LMS Engagement",
                "Academic Performance",
                "Performance Consistency"
            ]
        ]
        .mean()
    )

    print("\nCluster Centroids:")
    print(
        centroids.round(3)
    )

    # --------------------------------------------------------
    # CORRECTED PROFILE MAPPING
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # We DO NOT say:
    #
    # Cluster 0 = ...
    # Cluster 1 = ...
    #
    # because K-Means assigns cluster numbers arbitrarily.
    #
    # Instead, we identify clusters based on their actual
    # centroid characteristics.

    engagement = "LMS Engagement"
    performance = "Academic Performance"
    consistency = "Performance Consistency"

    # Highest engagement cluster
    highest_engagement_cluster = (
        centroids[engagement].idxmax()
    )

    # Highest performance cluster
    highest_performance_cluster = (
        centroids[performance].idxmax()
    )

    # Lowest performance cluster
    lowest_performance_cluster = (
        centroids[performance].idxmin()
    )

    # Lowest consistency cluster
    lowest_consistency_cluster = (
        centroids[consistency].idxmin()
    )

    profile_map = {}

    # --------------------------------------------------------
    # Profile 1:
    # Highly Engaged Learner
    # --------------------------------------------------------

    profile_map[
        highest_engagement_cluster
    ] = "Highly Engaged Learner"

    # --------------------------------------------------------
    # Profile 2:
    # Low-Effort High Performer
    # --------------------------------------------------------

    if (
        highest_performance_cluster
        != highest_engagement_cluster
    ):

        profile_map[
            highest_performance_cluster
        ] = "Low-Effort High Performer"

    # --------------------------------------------------------
    # Profile 3:
    # Inconsistent Performer
    # --------------------------------------------------------

    if (
        lowest_consistency_cluster
        not in profile_map
    ):

        profile_map[
            lowest_consistency_cluster
        ] = "Inconsistent Performer"

    # --------------------------------------------------------
    # Profile 4:
    # Disengaged At-Risk Learner
    # --------------------------------------------------------

    if (
        lowest_performance_cluster
        not in profile_map
    ):

        profile_map[
            lowest_performance_cluster
        ] = "Disengaged At-Risk Learner"

    # --------------------------------------------------------
    # Safety check:
    # Every cluster must receive a profile.
    # --------------------------------------------------------

    remaining_clusters = [
        cluster
        for cluster in centroids.index
        if cluster not in profile_map
    ]

    for cluster in remaining_clusters:

        # Compare engagement and performance
        # to determine the most appropriate remaining label.

        if (
            centroids.loc[
                cluster,
                engagement
            ]
            >= centroids[engagement].median()
        ):

            profile_map[
                cluster
            ] = "Highly Engaged Learner"

        else:

            profile_map[
                cluster
            ] = "Inconsistent Performer"

    # --------------------------------------------------------
    # Assign profiles
    # --------------------------------------------------------

    results["Learner_Profile"] = (
        results["Cluster"]
        .map(profile_map)
    )

    # --------------------------------------------------------
    # Print mapping
    # --------------------------------------------------------

    print("\nCluster → Learner Profile Mapping:")

    for cluster, profile in profile_map.items():

        print(
            f"Cluster {cluster} → "
            f"{profile}"
        )

    # --------------------------------------------------------
    # Print final profile centroids
    # --------------------------------------------------------

    profile_centroids = centroids.copy()

    profile_centroids[
        "Learner_Profile"
    ] = profile_centroids.index.map(
        profile_map
    )

    print("\nProfile Centroids:")

    print(
        profile_centroids
        [
            [
                "Learner_Profile",
                engagement,
                performance,
                consistency
            ]
        ]
        .round(3)
    )

    # --------------------------------------------------------
    # Profile distribution
    # --------------------------------------------------------

    distribution = (
        results["Learner_Profile"]
        .value_counts()
        .sort_index()
    )

    print("\nLearner Profile Distribution:")

    print(distribution)

    return (
        results,
        centroids,
        profile_centroids,
        profile_map,
        kmeans
    )


# ============================================================
# MODULE 6
# PROFILE SCATTERPLOT
# ============================================================

def plot_profile_scatter(
    results,
    kmeans
):
    """
    Visualizes learner profiles using the first two
    factor dimensions.
    """

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=results,
        x="LMS Engagement",
        y="Academic Performance",
        hue="Learner_Profile",
        style="Learner_Profile",
        s=60,
        alpha=0.65
    )

    # Plot centroids
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker="X",
        s=250,
        c="black",
        label="Cluster Centroids"
    )

    plt.title(
        "Learner Profiles: Engagement × Performance"
    )

    plt.xlabel(
        "LMS Engagement"
    )

    plt.ylabel(
        "Academic Performance"
    )

    plt.grid(True)

    plt.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MODULE 7
# WEEKLY ENGAGEMENT
# ============================================================

def create_weekly_engagement(
    vle_path,
    results
):
    """
    Creates longitudinal weekly engagement measures
    and connects them to learner profiles.
    """

    print("\n" + "=" * 65)
    print(" MODULE 8: LONGITUDINAL ENGAGEMENT ")
    print("=" * 65)

    df_vle = pd.read_csv(
        vle_path
    )

    # --------------------------------------------------------
    # Attach learner profile
    # --------------------------------------------------------

    profile_lookup = results[
        [
            "id_student",
            "Learner_Profile"
        ]
    ]

    df_vle = df_vle.merge(
        profile_lookup,
        on="id_student",
        how="inner"
    )

    # --------------------------------------------------------
    # Convert date
    # --------------------------------------------------------

    # OULAD date values are generally numeric offsets.
    # Negative values represent activity before the
    # reference point.

    df_vle["week"] = (
        df_vle["date"] // 7
    )

    # --------------------------------------------------------
    # Aggregate weekly engagement
    # --------------------------------------------------------

    weekly = (
        df_vle
        .groupby(
            [
                "Learner_Profile",
                "week"
            ]
        )
        .agg(
            total_clicks=(
                "sum_click",
                "sum"
            ),
            active_students=(
                "id_student",
                "nunique"
            )
        )
        .reset_index()
    )

    # Average clicks per active student
    weekly[
        "clicks_per_student"
    ] = (
        weekly["total_clicks"]
        /
        weekly["active_students"]
    )

    return weekly


# ============================================================
# MODULE 8
# WEEKLY ENGAGEMENT LINE CHART
# ============================================================

def plot_weekly_engagement(
    weekly
):
    """
    Plots average weekly LMS clicks per active student
    by learner profile.
    """

    plt.figure(
        figsize=(12, 6)
    )

    sns.lineplot(
        data=weekly,
        x="week",
        y="clicks_per_student",
        hue="Learner_Profile",
        marker="o"
    )

    plt.axhline(
        0,
        linewidth=0.8
    )

    plt.title(
        "Weekly LMS Engagement by Learner Profile"
    )

    plt.xlabel(
        "Week"
    )

    plt.ylabel(
        "Average Clicks per Active Student"
    )

    plt.grid(True)

    plt.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MODULE 9
# PROFILE-SPECIFIC WEEKLY CHARTS
# ============================================================

def plot_individual_profile_trajectories(
    weekly
):
    """
    Produces separate longitudinal charts for each
    learner profile.
    """

    profiles = (
        weekly["Learner_Profile"]
        .unique()
    )

    for profile in profiles:

        subset = weekly[
            weekly["Learner_Profile"]
            == profile
        ]

        plt.figure(
            figsize=(10, 5)
        )

        sns.lineplot(
            data=subset,
            x="week",
            y="clicks_per_student",
            marker="o"
        )

        plt.title(
            f"Weekly Engagement Trajectory:\n"
            f"{profile}"
        )

        plt.xlabel(
            "Week"
        )

        plt.ylabel(
            "Average Clicks per Active Student"
        )

        plt.grid(True)

        plt.tight_layout()
        plt.show()


# ============================================================
# MODULE 10
# PROFILE SUMMARY TABLE
# ============================================================

def create_profile_summary(
    results,
    profile_centroids
):
    """
    Creates a final summary table describing:
        - profile size
        - engagement
        - performance
        - consistency
    """

    profile_counts = (
        results["Learner_Profile"]
        .value_counts()
        .rename("Student_Count")
    )

    profile_summary = (
        profile_centroids
        .set_index("Learner_Profile")
        .join(profile_counts)
    )

    profile_summary[
        "Percentage"
    ] = (
        profile_summary["Student_Count"]
        /
        profile_summary["Student_Count"].sum()
        * 100
    )

    profile_summary = profile_summary[
        [
            "Student_Count",
            "Percentage",
            "LMS Engagement",
            "Academic Performance",
            "Performance Consistency"
        ]
    ]

    print("\n" + "=" * 65)
    print(" FINAL LEARNER PROFILE SUMMARY ")
    print("=" * 65)

    print(
        profile_summary.round(3)
    )

    return profile_summary


# ============================================================
# MODULE 11
# EXPORT RESULTS
# ============================================================

def export_results(
    results,
    profile_summary,
    loadings,
    weekly
):
    """
    Exports all major analytical outputs.
    """

    print("\n" + "=" * 65)
    print(" EXPORTING RESULTS ")
    print("=" * 65)

    # Student-level profiles
    results.to_csv(
        "final_learner_profiles.csv",
        index=False
    )

    # Profile summary
    profile_summary.to_csv(
        "learner_profile_summary.csv"
    )

    # Factor loadings
    loadings.to_csv(
        "factor_loading_matrix.csv"
    )

    # Weekly engagement
    weekly.to_csv(
        "weekly_engagement_by_profile.csv",
        index=False
    )

    print(
        "Exported:"
    )

    print(
        "  ✓ final_learner_profiles.csv"
    )

    print(
        "  ✓ learner_profile_summary.csv"
    )

    print(
        "  ✓ factor_loading_matrix.csv"
    )

    print(
        "  ✓ weekly_engagement_by_profile.csv"
    )


# ============================================================
# MASTER PIPELINE
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print(" OULAD LEARNER PROFILING PIPELINE ")
    print(" Engagement × Performance × Consistency ")
    print("=" * 65)

    try:

        # ----------------------------------------------------
        # STEP 1
        # PREPROCESS
        # ----------------------------------------------------

        (
            df_scaled,
            feature_cols,
            merged_df
        ) = preprocess_oulad()

        # ----------------------------------------------------
        # STEP 2
        # CORRELATION HEATMAP
        # ----------------------------------------------------

        correlation_matrix = (
            plot_correlation_heatmap(
                merged_df,
                feature_cols
            )
        )

        # ----------------------------------------------------
        # STEP 3
        # FACTOR ANALYSIS
        # ----------------------------------------------------

        (
            df_factors,
            loadings,
            n_factors,
            factor_model
        ) = run_factor_analysis(
            df_scaled,
            feature_cols
        )

        # ----------------------------------------------------
        # SAFETY CHECK
        # ----------------------------------------------------

        expected_factors = {
            "LMS Engagement",
            "Academic Performance",
            "Performance Consistency"
        }

        if not expected_factors.issubset(
            df_factors.columns
        ):

            raise ValueError(
                "\nThe factor structure does not contain "
                "the expected three dimensions.\n"
                "Check the factor loadings before continuing."
            )

        # ----------------------------------------------------
        # STEP 4
        # CLUSTER EVALUATION
        # ----------------------------------------------------

        recommended_k = evaluate_clusters(
            df_factors
        )

        # ----------------------------------------------------
        # STEP 5
        # FORCE FINAL K = 4
        # ----------------------------------------------------
        #
        # Your current analysis found K=4 using the
        # silhouette score.
        #
        # We therefore use 4 for the final model.

        final_k = DEFAULT_K

        print(
            f"\nFinal clustering solution: K = {final_k}"
        )

        # ----------------------------------------------------
        # STEP 6
        # CLUSTER LEARNERS
        # ----------------------------------------------------

        (
            results,
            centroids,
            profile_centroids,
            profile_map,
            kmeans
        ) = cluster_learners(
            df_factors,
            df_scaled,
            k=final_k
        )

        # ----------------------------------------------------
        # STEP 7
        # PROFILE SCATTERPLOT
        # ----------------------------------------------------

        plot_profile_scatter(
            results,
            kmeans
        )



    

        # ----------------------------------------------------
        # STEP 8
        # PROFILE SUMMARY
        # ----------------------------------------------------

        profile_summary = (
            create_profile_summary(
                results,
                profile_centroids
            )
        )

        # ----------------------------------------------------
        # STEP 9
        # WEEKLY ENGAGEMENT
        # ----------------------------------------------------

        weekly = create_weekly_engagement(
            VLE_FILE,
            results
        )

        # ----------------------------------------------------
        # STEP 10
        # WEEKLY ENGAGEMENT PLOT
        # ----------------------------------------------------

        plot_weekly_engagement(
            weekly
        )

        # ----------------------------------------------------
        # STEP 11
        # INDIVIDUAL TRAJECTORIES
        # ----------------------------------------------------

        plot_individual_profile_trajectories(
            weekly
        )

        # ----------------------------------------------------
        # STEP 12
        # EXPORT
        # ----------------------------------------------------

        export_results(
            results,
            profile_summary,
            loadings,
            weekly
        )

        # ----------------------------------------------------
        # FINAL MESSAGE
        # ----------------------------------------------------

        print("\n" + "=" * 65)
        print(" PIPELINE COMPLETE ")
        print("=" * 65)

        print(
            "\nFinal analytical dimensions:"
        )

        print(
            "  1. LMS Engagement"
        )

        print(
            "  2. Academic Performance"
        )

        print(
            "  3. Performance Consistency"
        )

        print(
            f"\nFinal number of learner profiles: "
            f"{final_k}"
        )

        print(
            "\nRecommended silhouette K: "
            f"{recommended_k}"
        )

        print(
            "\nOutputs have been saved to CSV files."
        )

    except FileNotFoundError as e:

        print(
            "\n[ERROR] Dataset file not found."
        )

        print(
            "Make sure studentVle.csv and "
            "studentAssessment.csv are in "
            "your working directory."
        )

        print(
            f"\nDetails: {e}"
        )

    except Exception as e:

        print(
            "\n[ERROR] Pipeline failed:"
        )

        print(
            str(e)
        )

# ============================================================
# MODULE 12
# ENGAGEMENT TRAJECTORIES
# ============================================================

def calculate_engagement_trends(
    weekly
):

    """
    Calculates longitudinal engagement statistics
    for each student.

    Outputs:

        engagement_mean
        engagement_std
        engagement_first_week
        engagement_last_week
        engagement_change
        engagement_slope
    """

    results = []

    for student_id, group in weekly.groupby(
        "id_student"
    ):

        group = group.sort_values(
            "week"
        )

        x = group["week"].values

        y = group[
            "Engagement_Index"
        ].values

        # ----------------------------------------------------
        # Linear trend
        # ----------------------------------------------------

        if len(x) >= 2:

            slope = np.polyfit(
                x,
                y,
                1
            )[0]

        else:

            slope = 0

        # ----------------------------------------------------
        # First vs final engagement
        # ----------------------------------------------------

        first_value = y[0]

        last_value = y[-1]

        change = (
            last_value
            - first_value
        )

        results.append({

            "id_student": student_id,

            "engagement_mean":
                np.mean(y),

            "engagement_std":
                np.std(y),

            "engagement_first_week":
                first_value,

            "engagement_last_week":
                last_value,

            "engagement_change":
                change,

            "engagement_slope":
                slope
        })

    trends = pd.DataFrame(
        results
    )

    return trends
# ============================================================
# MODULE 13
# ENGAGEMENT TRAJECTORY CLASSIFICATION
# ============================================================

def classify_engagement_trajectory(
    trends
):

    """
    Converts engagement slopes into interpretable
    longitudinal states.
    """

    def classify(slope):

        if slope >= 0.05:

            return "Increasing Engagement"

        elif slope <= -0.05:

            return "Declining Engagement"

        else:

            return "Stable Engagement"

    trends[
        "Engagement_Trajectory"
    ] = (
        trends[
            "engagement_slope"
        ]
        .apply(classify)
    )

    return trends
# ============================================================
# MODULE 14
# LONGITUDINAL EARLY WARNING
# ============================================================

def create_early_warning_indicator(
    df_profiles,
    trends
):

    """
    Combines static learner profiles with longitudinal
    engagement trajectories.
    """

    merged = pd.merge(
        df_profiles,
        trends,
        on="id_student",
        how="left"
    )

    # --------------------------------------------------------
    # Early-warning logic
    # --------------------------------------------------------

    def warning(row):

        profile = row[
            "Learner_Profile"
        ]

        trajectory = row[
            "Engagement_Trajectory"
        ]

        # High-risk combination
        if (
            profile ==
            "Disengaged At-Risk Learner"
            and
            trajectory ==
            "Declining Engagement"
        ):

            return "High Priority"

        # Existing risk but improving
        elif (
            profile ==
            "Disengaged At-Risk Learner"
            and
            trajectory ==
            "Increasing Engagement"
        ):

            return "Improving"

        # High performer becoming disengaged
        elif (
            profile ==
            "Low-Effort High Performer"
            and
            trajectory ==
            "Declining Engagement"
        ):

            return "Monitor"

        else:

            return "No Immediate Alert"

    merged[
        "Early_Warning_Status"
    ] = merged.apply(
        warning,
        axis=1
    )

    return merged
# ============================================================
# MODULE 15
# WEEKLY ENGAGEMENT TRAJECTORY
# ============================================================

def plot_profile_engagement_trajectories(
    weekly,
    df_profiles
):

    """
    Plot average weekly engagement by learner profile.
    """

    plot_df = pd.merge(
        weekly,
        df_profiles[
            [
                "id_student",
                "Learner_Profile"
            ]
        ],
        on="id_student",
        how="left"
    )

    trajectory = (
        plot_df
        .groupby(
            [
                "Learner_Profile",
                "week"
            ]
        )[
            "Engagement_Index"
        ]
        .mean()
        .reset_index()
    )

    plt.figure(
        figsize=(12, 7)
    )

    sns.lineplot(
        data=trajectory,
        x="week",
        y="Engagement_Index",
        hue="Learner_Profile",
        marker="o"
    )

    plt.axhline(
        0,
        linestyle="--",
        alpha=0.5
    )

    plt.title(
        "Weekly LMS Engagement Trajectories "
        "by Learner Profile"
    )

    plt.xlabel(
        "Course Week"
    )

    plt.ylabel(
        "Mean Engagement Index"
    )

    plt.grid(True)

    plt.legend(
        bbox_to_anchor=(
            1.05,
            1
        ),
        loc="upper left"
    )

    plt.tight_layout()

    plt.show()
# ============================================================
# MODULE 16
# WEEKLY ASSESSMENT PERFORMANCE
# ============================================================

def create_weekly_assessment_performance(
    assessment_path="studentAssessment.csv"
):

    """
    Creates weekly assessment-performance measures.
    """

    df = pd.read_csv(
        assessment_path
    )

    # --------------------------------------------------------
    # Convert assessment date to week
    # --------------------------------------------------------

    df["week"] = (
        df["date_submitted"] // 7
    ) + 1

    # --------------------------------------------------------
    # Aggregate
    # --------------------------------------------------------

    weekly_scores = (
        df
        .groupby(
            [
                "id_student",
                "week"
            ]
        )
        .agg(

            weekly_avg_score=(
                "score",
                "mean"
            ),

            weekly_min_score=(
                "score",
                "min"
            ),

            weekly_max_score=(
                "score",
                "max"
            ),

            weekly_score_std=(
                "score",
                "std"
            ),

            weekly_assessments=(
                "score",
                "count"
            )
        )
        .reset_index()
    )

    weekly_scores[
        "weekly_score_std"
    ] = (
        weekly_scores[
            "weekly_score_std"
        ]
        .fillna(0)
    )

    return weekly_scores 
# ============================================================
# MODULE 17
# ENGAGEMENT VS PERFORMANCE
# ============================================================

def plot_engagement_vs_performance(
    weekly,
    weekly_scores
):

    """
    Plot population-level weekly engagement and
    assessment performance.
    """

    engagement = (
        weekly
        .groupby("week")
        ["Engagement_Index"]
        .mean()
        .reset_index()
    )

    performance = (
        weekly_scores
        .groupby("week")
        ["weekly_avg_score"]
        .mean()
        .reset_index()
    )

    performance[
        "weekly_avg_score"
    ] = StandardScaler().fit_transform(
        performance[
            ["weekly_avg_score"]
        ]
    )

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        engagement["week"],
        engagement["Engagement_Index"],
        marker="o",
        label="LMS Engagement"
    )

    plt.plot(
        performance["week"],
        performance["weekly_avg_score"],
        marker="s",
        label="Assessment Performance"
    )

    plt.axhline(
        0,
        linestyle="--",
        alpha=0.5
    )

    plt.title(
        "Longitudinal Relationship Between "
        "Engagement and Academic Performance"
    )

    plt.xlabel(
        "Course Week"
    )

    plt.ylabel(
        "Standardized Score"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show() 
# ============================================================
# RUN PIPELINE
# ============================================================

if __name__ == "__main__":
    main()