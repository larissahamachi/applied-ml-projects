"""
This explanatory annotation was added during the 2026 portfolio update; it was
not part of the original 2024 project development. 
The class is based on the income-anomaly-detection functions originally
implemented in the project notebook and refactors them into a reusable object
that can support a machine-learning workflow beyond a notebook proof of concept.

The pipeline filters recurring income transactions, identifies the main income
source, detects significant income drops using a median-absolute-deviation
threshold, evaluates premature income stops, analyzes user-level CUSUM
deviations, and compiles detected anomalies into a results DataFrame.

"""
#calculations
import pandas as pd
import numpy as np

#plotting
import matplotlib.pyplot as plt

#statistical modeling
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


class IncomeAnomalyDetection (object):
    def __init__(self, df):
        self.df = df
        
    def filter_income_transactions(self):
        self.df_income = self.df[self.df['transaction_type'] == 'income']
        
    def filter_income_intervals(self):
        self.df_income_filtered = self.df_income[(self.df_income['median_interval'] >= 5) & (self.df_income['median_interval'] < 33)]
        
    def calculate_main_source_of_income(self):
        grouped = self.df_income_filtered.groupby(['public_token', 'clean_description'])['amount'].sum().reset_index()
        max_amount_per_user = grouped.groupby('public_token')['amount'].transform(max)
        main_source_of_income = grouped[grouped['amount'] == max_amount_per_user].copy()
        main_source_of_income['main_source_of_income'] = 'Y'
        self.df_income_filtered = pd.merge(self.df_income_filtered, main_source_of_income[['public_token', 'clean_description', 'main_source_of_income']], 
                                           on=['public_token', 'clean_description'], how='left')
        self.df_income_filtered['main_source_of_income'].fillna('N', inplace=True)
        
    def calculate_mad(self, group):
        medians = group['amount'].median()
        devs = group['amount'] - medians
        absolute_deviations = np.abs(group['amount'] - medians)
        mad = max(absolute_deviations.median(), 0.05 * abs(medians))
        group['median_amount_per_income_stream'] = medians
        group['abs_deviations_from_median'] = absolute_deviations
        group['MAD'] = mad
        group['MAD_threshold'] = 2.5 * mad
        group['amount_outlier'] = (group['abs_deviations_from_median'] > group['MAD_threshold']).map({True: 'Y', False: 'N'})
        group['income_drop'] = np.where((group['amount_outlier'] == 'Y') & (devs < 0), 'Y', 'N')
        group['main_income_drop'] = np.where((group['income_drop'] == 'Y') & (group['main_source_of_income'] == 'Y'), 'Y', 'N')
        return group
    
    def detect_income_drop(self):
        self.df_income_filtered = self.df_income_filtered.groupby(['public_token', 'transaction_type', 'clean_description'], group_keys=False).apply(self.calculate_mad).reset_index(drop=True)
        
    def premature_income_stop(self):
        df_income_prem = self.df_income_filtered[self.df_income_filtered['last_transaction_in_seq'] == 'Y'].groupby(['public_token', 'transaction_type', 'clean_description'])
        
        def calculate_premature_income_stop(group):
            return ['Y' if days > 33 else 'N' for days in group['days_until_last_transaction']]
        
        result_dict_prems = df_income_prem.apply(calculate_premature_income_stop).to_dict()
        
        def map_premature_income_stop(row):
            key = (row['public_token'], row['transaction_type'], row['clean_description'])
            return result_dict_prems.get(key)[0]
        
        self.df_income_filtered['premature_income_stop'] = self.df_income_filtered.apply(map_premature_income_stop, axis=1)
        self.df_income_filtered['main_income_stop'] = self.df_income_filtered.apply(lambda row: 'Y' if row['premature_income_stop'] == 'Y' and row['main_source_of_income'] == 'Y' else 'N', axis=1)
    
    def recent_premature_income_stop(self):
        df_income_prem = self.df_income_filtered[self.df_income_filtered['last_transaction_in_seq'] == 'Y'].groupby(['public_token', 'transaction_type', 'clean_description'])

        def calculate_recent_premature_income_stop(group):
            return ['Y' if 66 > days > 33 else 'N' for days in group['days_until_last_transaction']]

        result_dict_prems1 = df_income_prem.apply(calculate_recent_premature_income_stop).to_dict()

        def map_recent_premature_income_stop(row):
            key = (row['public_token'], row['transaction_type'], row['clean_description'])
            return result_dict_prems1.get(key)[0]

        self.df_income_filtered['recent_premature_income_stop'] = self.df_income_filtered.apply(map_recent_premature_income_stop, axis=1)
    
    def analyze_cusum_transactions(self, flag_threshold=17.5):
        transactions = self.df_income_filtered[self.df_income_filtered['amount_outlier'] == 'N']
        df_cusum = transactions.sort_values(by='date_posted').groupby('public_token')

        def calculate_cusum(amounts):
            return np.cumsum(amounts)

        def rmspe(y_true, y_pred):
            return np.sqrt(np.mean(np.square(((y_true - y_pred) / y_true)), axis=0)) * 100

        def rmsd(y_true, y_pred):
            return np.sqrt(np.mean(np.square(y_true - y_pred)))

        for public_token, group_data in df_cusum:
            group_data['cusum'] = calculate_cusum(group_data['amount'])
            mean_cusum = np.mean(group_data['cusum'])

            X = pd.to_numeric(group_data['date_posted']).values.reshape(-1, 1)
            y = group_data['cusum'].values.reshape(-1, 1)

            model = LinearRegression()
            model.fit(X, y)

            slope = model.coef_[0][0]

            y_pred = model.predict(X)

            group_data['max_cusum_deviation_percentage'] = (np.max(np.abs(group_data['cusum'] - y_pred.flatten())) / mean_cusum) * 100
            group_data['cusum_deviation_flag'] = np.where(group_data['max_cusum_deviation_percentage'] >= flag_threshold, 'Y', 'N')

            self.df_income_filtered.loc[self.df_income_filtered['public_token'] == public_token, 'max_cusum_deviation_percentage'] = group_data['max_cusum_deviation_percentage']
            self.df_income_filtered.loc[self.df_income_filtered['public_token'] == public_token, 'cusum_deviation_flag'] = group_data['cusum_deviation_flag']

    def compile_results(self):
        drop_df = self.df_income_filtered[self.df_income_filtered['income_drop'] == 'Y']
        stop_df = self.df_income_filtered[(self.df_income_filtered['premature_income_stop'] == 'Y') & (self.df_income_filtered['cusum_deviation_flag'] == 'Y')]

        results_df = pd.DataFrame()

        if not drop_df.empty:
            drop_results = {
                'public_token': sorted(drop_df['public_token'].unique()),
                'transaction_type': drop_df.groupby('public_token')['transaction_type'].first().values,
                'detected_anomaly': 'significant income drop',
                'main_income_drop': drop_df.groupby('public_token')['main_income_drop'].max().values,
                'main_income_stop': drop_df.groupby('public_token')['main_income_stop'].max().values,
                'recent_income_stop': drop_df.groupby('public_token')['recent_premature_income_stop'].max().values
            }
            drop_results_df = pd.DataFrame(drop_results)
            results_df = pd.concat([results_df, drop_results_df], ignore_index=True)

        if not stop_df.empty:
            stop_results = {
                'public_token': sorted(stop_df['public_token'].unique()),
                'transaction_type': stop_df.groupby('public_token')['transaction_type'].first().values,
                'detected_anomaly': 'premature income stop with irregular or no replacement',
                'main_income_drop': stop_df.groupby('public_token')['main_income_drop'].max().values,
                'main_income_stop': stop_df.groupby('public_token')['main_income_stop'].max().values,
                'recent_income_stop': stop_df.groupby('public_token')['recent_premature_income_stop'].max().values
            }
            stop_results_df = pd.DataFrame(stop_results)
            results_df = pd.concat([results_df, stop_results_df], ignore_index=True)

        return results_df

    def run_detection_pipeline(self):
        self.filter_income_transactions()
        self.filter_income_intervals()
        self.calculate_main_source_of_income()
        self.detect_income_drop()
        self.premature_income_stop()
        self.recent_premature_income_stop()
        self.analyze_cusum_transactions()
        return self.compile_results()
