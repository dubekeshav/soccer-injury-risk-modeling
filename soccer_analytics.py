'''
STEP 1: Importing all the necessary libraries
'''
import pandas as pd
import numpy as np
import pymc as pm
import arviz as az
from lifelines import KaplanMeierFitter, CoxPHFitter, WeibullAFTFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


'''
STEP 2: Loading the data in a data function to Prepare and Explore the data
'''

def load_data(profiles_data_path, performances_data_path, injuries_data_path):
    # Loading the Transfermrkt CSV Data files
    profiles = pd.read_csv(profiles_data_path)
    performances = pd.read_csv(performances_data_path)
    injuries = pd.read_csv(injuries_data_path)
    return profiles, performances, injuries

'''
STEP 3: Data Cleaning and Merging
'''
def clean_and_merge(profiles, performances, injuries, target_season = "22/23"):
    """
    Handles date parsing, season filtering, aggregation, merging, and feature engineering in one call.
    """
    print(f"\n=== Starting clean_and_merge for season {target_season} ===")
    
    injuries['from_date'] = pd.to_datetime(
        injuries['from_date'], errors='coerce'
    )
    
    injuries['end_date'] = pd.to_datetime(
        injuries['end_date'], errors='coerce'
    )
    
    perf_season = performances[performances['season_name'] == target_season].copy()
    print(f"1. Performance records for {target_season}: {len(perf_season)}")
    
    inj_season = injuries[injuries['season_name'] == target_season].copy()
    print(f"2. Injury records for {target_season}: {len(inj_season)}")
    
    perf_agg = perf_season.groupby('player_id').agg(
        total_minutes = ("minutes_played", 'sum'),
        total_goals = ("goals", 'sum'),
        total_assists = ("assists", 'sum'),
        total_yellow_cards = ("yellow_cards", 'sum'),
        total_appearances = ("nb_on_pitch", "sum"),
        team_id = ("team_id", 'first'),
        team_name = ("team_name", 'first'),
    ).reset_index()
    print(f"3. Unique players in perf_agg: {len(perf_agg)}")
    
    inj_count = inj_season.groupby('player_id').agg(
        injury_count = ('from_date', 'count'),
        first_injury = ('from_date', 'min'),
        total_days_missed = ('days_missed', lambda x: pd.to_numeric(x, errors='coerce').sum()),
    ).reset_index()
    print(f"4. Unique players in inj_count: {len(inj_count)}")

    merged = profiles[['player_id', 'player_name', 'position', 'date_of_birth', 'height']].copy()
    print(f"5. Rows from profiles: {len(merged)}")
    
    merged = merged.merge(perf_agg, on='player_id', how='inner')
    print(f"6. After merge with perf_agg (inner join): {len(merged)}")
    
    if len(merged) == 0:
        print("   WARNING: No matches found in inner join! Checking player_ids...")
        print(f"   Profile player_ids sample: {profiles['player_id'].head()}")
        print(f"   Perf_agg player_ids sample: {perf_agg['player_id'].head()}")
        print(f"   Common player_ids: {len(set(profiles['player_id']) & set(perf_agg['player_id']))}")
    
    # The left merge ensures players with no prior injuries get NaN, which is then filled with 0.
    merged = merged.merge(inj_count, on='player_id', how='left')
    print(f"7. After merge with inj_count (left join): {len(merged)}")
    
    merged['injury_count'] = merged['injury_count'].fillna(0).astype(int)
    merged['total_days_missed'] = merged['total_days_missed'].fillna(0)
    
    merged['date_of_birth'] = pd.to_datetime(merged['date_of_birth'], errors='coerce')
    print(f"8a. NaT values after date conversion: {merged['date_of_birth'].isna().sum()}")
    
    season_start = datetime(2022, 8, 1)
    merged['age'] = ((season_start - merged['date_of_birth']).dt.days / 365.25).round(1)
    print(f"8. After date calculations: {len(merged)}")
    print(f"8b. NaT values in age column: {merged['age'].isna().sum()}")
    
    merged = merged[merged['total_minutes'] > 90].copy()
    print(f"9. After filtering total_minutes > 90: {len(merged)}")
    
    if len(merged) == 0:
        print("   WARNING: All rows filtered by minutes!")
        return merged
    
    def map_position(pos):
        if pd.isna(pos):
            return None
        pos_str = str(pos).lower()
        if 'goalkeeper' in pos_str:
            return 'Goalkeeper'
        elif 'defender' in pos_str or 'back' in pos_str:
            return 'Defence'
        elif 'midfield' in pos_str or 'midfielder' in pos_str:
            return 'Midfield'
        elif 'attack' in pos_str or 'forward' in pos_str or 'winger' in pos_str or 'striker' in pos_str:
            return 'Attack'
        return None
    
    merged['position_group'] = merged['position'].apply(map_position)
    print(f"10. Position mapping complete:")
    print(f"    {merged['position_group'].value_counts()}")
    
    print(f"11. Rows with NaN in position_group: {merged['position_group'].isna().sum()}")
    print(f"12. Rows with NaN in age: {merged['age'].isna().sum()}")
    
    merged = merged.dropna(subset=['position_group', 'age'])
    print(f"13. After dropping NaN position_group/age: {len(merged)}")

    merged['goals_per_90'] = (merged['total_goals'] / merged['total_minutes']) * 90
    merged['assists_per_90'] = (merged['total_assists'] / merged['total_minutes']) * 90
    
    print(f"=== Final result: {len(merged)} rows ===\n")
    return merged

def count_previous_injuries(injuries_df, target_season = "22/23"):
    """
    Adds a historical injury count from the four prior seasons.
    """
    seasons_order = ["18/19", "19/20", "20/21", "21/22"]
    prior = injuries_df[injuries_df['season_name'].isin(seasons_order)]
    prior_counts = prior.groupby("player_id").size().reset_index(name='previous_injuries')
    return prior_counts
    
'''
STEP 4: BAYESIAN HIERARCHICAL PERFORMANCE MODEL
'''    
def build_hierarchical_model(df):
    '''
    Builds a Bayesian hierarchical model for player performance. Models goals_per_90 with the team-level random effects and player covariates.
    '''
    # Prepare team indices
    teams = df['team_name'].unique()
    team_to_idx = {team: idx for idx, team in enumerate(teams)}
    df['team_idx'] = df['team_name'].map(team_to_idx)
    
    # Prepare position indices
    positions = df['position_group'].unique()
    position_to_idx = {pos: idx for idx, pos in enumerate(positions)}
    df['position_idx'] = df['position_group'].map(position_to_idx)
    
    # Standardize continuous covariates
    age_std = (df['age'] - df['age'].mean()) / df['age'].std()
    minutes_std = (df['total_minutes'] - df['total_minutes'].mean()) / df['total_minutes'].std()
    
    # Observed data
    observed_goals_per_90 = df['goals_per_90'].values
    
    coords = {
        'team': teams,
        'position': positions,
        'obs': np.arange(len(df))
    }
    
    with pm.Model(coords=coords) as model:
        # Hyperpriors: How much do teams vary in attacking performance?
        sd_team = pm.HalfNormal('sd_team', sigma=0.5)
        
        # Team-level random effects (attacking strength)
        team_effect = pm.Normal('team_effect', mu=0, sigma=sd_team, dims='team')
        
        # Position fixed effects
        pos_effect = pm.Normal('pos_effect', mu=0, sigma=0.5, dims='position')
        
        # Player level covariates
        beta_age = pm.Normal('beta_age', mu=0, sigma=0.5)
        beta_minutes = pm.Normal('beta_minutes', mu=0, sigma=0.5)
        
        # Global Intercept (League average scoring rate)
        intercept = pm.Normal('intercept', mu=0.3, sigma=0.5)
        
        # Expected goals_per_90 for each player
        mu = (intercept +
              team_effect[df['team_idx'].values] +
              pos_effect[df['position_idx'].values] + beta_age * age_std.values + beta_minutes * minutes_std.values)
        
        # Observation noise
        sigma = pm.HalfNormal('sigma', sigma=0.5)
        goals_obs = pm.Normal('goals_obs', mu=mu, sigma=sigma, observed=observed_goals_per_90, dims='obs')
        
        return model, df, coords
    
def sample_hierarchical_model(model, draws=1000, tune=1000, cores = 2):
    '''
    Samples from the hierarchical model using NUTS.
    '''
    with model:
        trace = pm.sample(draws=draws, tune=tune, cores=cores, random_seed=42)
    return trace

def analyze_posterior(trace, df, coords, model=None):
    '''
    Extract and visualize the posterior summaries.'''
    # Print team effect ranking
    print("=== Team Effect Posterior Summary ===")
    team_summary = az.summary(trace, var_names=['team_effect'])
    print(team_summary.head())
    
    # Plot team attacking strength with credible intervals
    az.plot_forest(trace, var_names=['team_effect'], combined=True)
    plt.title('Team Attacking Strength (Posterior 94% HDI)')
    plt.tight_layout()  
    plt.savefig('team_effects.png', dpi=150)
    plt.show()

    # Plot position effects
    az.plot_forest(trace, var_names=['pos_effect'], combined=True)
    plt.title('Position Effects on Goals per 90 (Posterior 94% HDI)')
    plt.tight_layout()
    plt.savefig('position_effects.png', dpi=150)
    plt.show()
    
    # Convergence diagnostics for key parameters
    print("\n=== Convergence Diagnostics ===")
    print(az.summary(trace, var_names=['intercept', 'beta_age', 'beta_minutes', 'sd_team', 'sigma']))

    # Posterior predictive checks
    if model is not None:
        print("\n=== Generating Posterior Predictive Samples ===")
        with model:
            pm.sample_posterior_predictive(trace, extend_inferencedata=True)
        print("Posterior predictive samples generated successfully")
    else:
        print("Model not provided, skipping posterior predictive checks")
    
    return trace

def extract_player_posteriors(trace, df):
    '''
    Extract player-level performance posterior means for use in survival model'''
    # Get posterioir means for team and position effects
    team_effect_means = trace.posterior['team_effect'].mean(dim=['chain', 'draw']).values
    pos_effect_means = trace.posterior['pos_effect'].mean(dim=['chain', 'draw']).values
    
    # Combine team + position effects as the player's Bayesian performance estimate
    df['bayesian_performance'] = (team_effect_means[df['team_idx'].values] + pos_effect_means[df['position_idx'].values])
    
    return df

'''
STEP 5: Prepare Survival Analysis Dataset
'''
def prepare_survival_data(df):
    """Transform data into survival analysis format."""
    season_length_days = 303

    df["has_injury"] = (df["injury_count"] > 0).astype(int)
    df["minutes_fraction"] = df["total_minutes"] / df["total_minutes"].max()
    df["duration"] = np.where(
        df["has_injury"] == 1,
        np.clip(df["minutes_fraction"] * season_length_days * 0.6, 1, season_length_days),
        season_length_days,
    )
    df["event"] = df["has_injury"]

    return df

'''
STEP 6: Kaplan-Meier Curves and Log-Rank Tests
'''
def plot_kaplan_meier(df):
    '''
    Plot overall and stratified Kaplan-Meier curves for injury risk.
    '''
    kmf = KaplanMeierFitter()
    
    # Fit on overall dataset to get baseline survival curve
    kmf.fit(df['duration'], event_observed = df['event'], label='All Players')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot overall survival on the left panel
    kmf.plot_survival_function(ax=axes[0])
    axes[0].set_title('Overall injury-free survival')
    axes[0].set_xlabel('Days into Season')
    axes[0].set_ylabel('Survival Probability')
    axes[0].set_ylim(0, 1)
    
    # Report the median survival time
    print(f"Median survival time (overall): {kmf.median_survival_time_:.0f} days")
    
    # Stratify by position group on the right panel
    for position in sorted(df['position_group'].unique()):
        mask = df['position_group'] == position
        kmf.fit(df.loc[mask, 'duration'], event_observed=df.loc[mask, 'event'], label=position)
        kmf.plot_survival_function(ax=axes[1])
        print(f"Median survival time for {position}: {kmf.median_survival_time_:.0f} days")
    
    axes[1].set_title('Injury-free survival by position')
    axes[1].set_xlabel('Days into Season')
    axes[1].set_ylabel('Survival Probability')
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc='lower left')
    
    plt.tight_layout()
    plt.savefig('kaplan_meier.png', dpi=150)
    plt.show()
    
    # Log-rank test: Compare Attack againnst each other position
    for position in ['Midfield', 'Defence', 'Goalkeeper']:
        mask_attack = df['position_group'] == 'Attack'
        mask_other = df['position_group'] == position
        result = logrank_test(df.loc[mask_attack, 'duration'], df.loc[mask_other, 'duration'])
        print(f"Log-rank test Attack vs {position}: p-value = {result.p_value:.4f}, statistic = {result.test_statistic:.3f}")
        
'''
STEP 7: Cox PH and Weibull AFT Models with C-Index
'''
def prepare_survival_covariates(df):
    '''
    Prepare Covariate Dataframe for survival models.
    '''
    surv_df = df[['duration', 'event', 'age', 'total_minutes', 'previous_injuries', 'bayesian_performance', 'total_yellow_cards']].copy()
    
    position_dummies = pd.get_dummies(df['position_group'], prefix='pos', drop_first=True)
    surv_df = pd.concat([surv_df, position_dummies], axis=1)
    surv_df = surv_df.dropna()
    
    # Standardize the continuous variables
    for col in ['age', 'total_minutes', 'previous_injuries', 'bayesian_performance', 'total_yellow_cards']:
        if surv_df[col].std() > 0:
            surv_df[col] = (surv_df[col] - surv_df[col].mean()) / surv_df[col].std()
    
    return surv_df

def fit_cox_model(surv_df):
    '''
    Fit Cox PH model and report C-index.
    '''
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(surv_df, duration_col='duration', event_col='event')
    print("=== Cox Proportional Hazards Model Summary ===")
    cph.print_summary()
    print(f"\nC-index for Cox PH model: {cph.concordance_index_:.4f}")
    return cph

def fit_weibull_model(surv_df):
    '''
    Fit Weibull AFT model and report C-index.
    '''
    wft = WeibullAFTFitter(penalizer=0.01)
    wft.fit(surv_df, duration_col = 'duration', event_col =  'event')
    print("=== Weibull AFT Model Summary ===")
    wft.print_summary()
    print(f"\nWeibull C-index: {wft.score(surv_df, scoring_method='concordance_index'):.4f}")
    return wft

def compare_models(cph, wft, surv_df):
    '''
    Compare Cox PH and Weibull AFT models side-by-side.
    '''
    cox_c = cph.score(surv_df, scoring_method='concordance_index')
    wft_c = wft.score(surv_df, scoring_method='concordance_index')
    
    print("=== Model Comparison ===")
    print(f"Cox PH C-index: {cox_c:.4f}")
    print(f"Weibull AFT C-index: {wft_c:.4f}")
    print(f"Better model: {'Cox PH' if cox_c > wft_c else 'Weibull AFT'}")
    
    # Plot coeffients side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cph.plot(ax=axes[0])
    axes[0].set_title(f'Cox PH Hazard Ratios (C={cox_c:.4f})')
    wft.plot(ax=axes[1])
    axes[1].set_title(f'Weibull AFT Hazard Ratios (C={wft_c:.4f})')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.show()
    
    # Check proportional hazards assumption for Cox model
    print("\n=== Checking Proportional Hazards Assumption for Cox PH Model ===")
    try:
        cph.check_assumptions(surv_df, p_value_threshold=0.05)
    except Exception as e:
        print(f"Error checking proportional hazards assumption: {e}")
    
    return cox_c, wft_c

'''
STEP 8: Substitution recommendation system
'''
def predict_injury_risk(cph, wft, player_data):
    '''
    Ensemble prediction from Cox PH and Weibull AFT models
    '''
    # Get the survival curves from both the functions
    cox_surv = cph.predict_survival_function(player_data)
    wft_surv = wft.predict_survival_function(player_data)
    
    # Use the player's current duration as the starting point
    current_day = player_data['duration'].values[0]
    risks = {}
    
    # Compute risks at 1-day, 7-day and 14 day horizons
    for horizon_name, horizon_days in [("1-day", 1), ("7-day", 7), ("14-day", 14)]:
        target_day = min(current_day + horizon_days, cox_surv.index.max())
        
        # Risk = 1 - survival probability at the target day
        cox_risk = 1 - cox_surv.loc[target_day].values[0]
        weibull_risk = 1 - wft_surv.loc[target_day].values[0]
        
        # Average both models for robust ensemble
        risks[horizon_name] = (cox_risk + weibull_risk) / 2
        
    return risks

def classify_risk(risk_7d):
    '''
    Classify injury risk into actionable categories based on 7-day risk thresholds.
    '''
    if risk_7d > 0.3:
        return "HIGH RISK - Recommend Rest"
    elif risk_7d > 0.15:
        return "MONITOR - Consider Rotation"
    else:
        return "LOW RISK - Available"
    
def generate_squad_report(cph, wft, surv_df, df):
    '''
    Generate risk_performance report for the squad.
    ''' 
    recommendations = []
    
    # Iterate over first 25 players in the survival dataframe
    for idx in surv_df.index[:25]:
        player_row = surv_df.loc[[idx]]
        try:
            risks = predict_injury_risk(cph, wft, player_row)
            recommendation = classify_risk(risks['7-day'])
            
            # Get Bayesian performance from original df
            perf = df.loc[idx, 'bayesian_performance'] if idx in df.index else 0
            
            recommendations.append({
                'player_idx': idx,
                'performance_posterior': perf,
                'risk_1d': risks['1-day'],
                'risk_7d': risks['7-day'],
                'risk_14d': risks['14-day'],
                'recommendation': recommendation
            })
        except Exception:
            continue
        
    rec_df = pd.DataFrame(recommendations)
    return rec_df

def plot_risk_performance_scatter(rec_df):
    """Scatter plot: performance vs injury risk."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: scatter of performance vs 7-day risk
    colors = rec_df["risk_7d"].values
    scatter = axes[0].scatter(
        rec_df["performance_posterior"], rec_df["risk_7d"],
        c=colors, cmap="RdYlGn_r", s=60, edgecolors="black", linewidth=0.5
    )
    axes[0].set_xlabel("Bayesian Performance (Posterior Mean)")
    axes[0].set_ylabel("7-Day Injury Risk")
    axes[0].set_title("Performance vs. Injury Risk")
    axes[0].axhline(y=0.30, color="red", linestyle="--", alpha=0.7, label="High Risk Threshold")
    axes[0].axhline(y=0.15, color="orange", linestyle="--", alpha=0.7, label="Monitor Threshold")
    axes[0].legend()
    plt.colorbar(scatter, ax=axes[0], label="Risk")

    # Right panel: heatmap of multi-horizon risk
    risk_matrix = rec_df[["risk_1d", "risk_7d", "risk_14d"]].copy()
    risk_matrix.columns = ["Next 1 Day", "Next 7 Days", "Next 14 Days"]
    risk_matrix.index = [f"Player {i+1}" for i in range(len(risk_matrix))]
    sns.heatmap(risk_matrix.head(15), annot=True, fmt=".2f", cmap="RdYlGn_r",
                vmin=0, vmax=0.5, ax=axes[1])
    axes[1].set_title("Squad Injury Risk Heatmap")

    plt.tight_layout()
    plt.savefig("squad_risk_performance.png", dpi=150)
    plt.show()

'''
Main function to run the entire analysis pipeline
'''
if __name__=='__main__':
    PROFILES_PATH = 'data/player_profiles.csv'
    PERFORMANCES_PATH = 'data/player_performances.csv'
    INJURIES_PATH = 'data/player_injuries.csv'

    # STEP 2: Load the data
    print("Loading data...")
    profiles, performances, injuries = load_data(PROFILES_PATH, PERFORMANCES_PATH, INJURIES_PATH)

    # STEP 3: Clean and merge the data
    print("Cleaning and merging data...")
    df = clean_and_merge(profiles, performances, injuries, target_season="22/23")
    print(df.shape)
    prior_injuries = count_previous_injuries(injuries, target_season="22/23")
    print(prior_injuries.shape)
    df = df.merge(prior_injuries, on='player_id', how='left')
    print(df.shape)
    df['previous_injuries'] = df['previous_injuries'].fillna(0).astype(int)
    print(f"Merged Dataset has: {df.shape[0]} players and {df.shape[1]} features.")
    
    # STEP 4: Bayesian Hierarchical Performance Model
    print("Fitting Bayesian Hierarchical Performance Model...")
    model, df, coords = build_hierarchical_model(df)
    trace = sample_hierarchical_model(model, draws=1000, tune=1000, cores=2)
    trace = analyze_posterior(trace, df, coords, model=model)
    df = extract_player_posteriors(trace, df)
    
    # STEP 5 Prepare Survival Analysis Dataset
    print("\nPreparing survival analysis dataset...")
    df = prepare_survival_data(df)
    
    # STEP 6: Kaplan-Meier Curves and Log-Rank Tests
    print("\nPlotting Kaplan-Meier curves...")
    plot_kaplan_meier(df)
    
    # STEP 7: Cox PH and Weibull AFT Models with C-Index
    print("\nFitting Survival Models...")
    surv_df = prepare_survival_covariates(df)
    cph = fit_cox_model(surv_df)
    wft = fit_weibull_model(surv_df)
    cox_c, wft_c = compare_models(cph, wft, surv_df)
    
    
    # STEP 8: Generating squad recommendation
    print("\nGenerating squad risk-performance report...")
    rec_df = generate_squad_report(cph, wft, surv_df, df)
    print(rec_df[['performance_posterior', 'risk_7d', "recommendation"]].to_string())
    plot_risk_performance_scatter(rec_df)