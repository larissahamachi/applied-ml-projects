"""
This explanatory annotation was added during the 2026 portfolio update; it was
not part of the original 2024 project development. This class is
based on the original `load_transactions_from_csv()` and `feature_engineering()`
functions in the project notebook.

This Python file was created as an additional voluntary deliverable to support
the client’s potential use of the preprocessing logic in a production-oriented
machine-learning workflow, rather than limiting the work to a proof of concept
implemented only in a notebook.

Transactions_Preprocessing provides reusable preprocessing methods for transaction
time-series data. It loads transaction records, cleans and normalizes descriptions,
classifies transactions as income or debt, calculates user- and income-stream-level
features, identifies recurring transactions, and derives transaction intervals and
recurrence-frequency categories. The resulting filtered DataFrame is prepared for
downstream income-anomaly detection, including income-drop and income-stop analysis.

"""
#loading data
import csv

#calculations
import pandas as pd
import numpy as np

#plotting
import matplotlib.pyplot as plt

#text processing
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords


class Transactions_Preprocessing(object):
    def __init__(self):
        pass
    
    def load_transactions_from_csv(self, csv_file):
        """
        Load transactions (time series data) from a CSV file into a pandas DataFrame.

        Args:
            csv_file (str): Path to the CSV file.

        Returns:
            pandas.DataFrame: DataFrame containing the time series data from the CSV file.
        """
        try:
            transaction_DF = pd.read_csv(csv_file, parse_dates=['date_posted'], header=0)
            return transaction_DF
        except Exception as e:
            print(f"Error loading CSV file: {e}")
            return None

    def preprocess_memo(self, memo):
        # Remove punctuation
        memo = re.sub(r'[^\w\s]', '', memo)
    
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        words = memo.split()
        filtered_words = [word for word in words if word.lower() not in stop_words]
        memo = ' '.join(filtered_words)
    
        # Remove common suffixes like .com
        memo = re.sub(r'\b(?:com|org|net|gov|edu)\b', '', memo)
        
        # Remove numerical sequences with at least 5 digits
        memo = re.sub(r'\b\d{5,}\b', '', memo)
    
        # Remove alphanumerical sequences with at least 10 characters
        memo = re.sub(r'\b(?:[A-Za-z]+\d+|\d+[A-Za-z]+)[A-Za-z\d]{8,}\b', '', memo)
    
        # Remove masked sequences with at least 4 'x'
        memo = re.sub(r'\b(?:\w*?x){4,}\w*\b', '', memo)
    
        # Remove letter sequences preceded by the word "ref"
        memo = re.sub(r'\bref\s+(\w+)\b', '', memo)
    
        jargon_words = ['aa', 'aba', 'acco', 'account', 'acct', 'acctverify', 'ach', 'achdw', 'adjustment', 'advance', 'af', 'affirm', 'afterpay', 'amount', 'apy', 'asf', 'att', 'auth', 'authorized', 'auto', 'autopay', 'balance', 'banking', 'benef', 'benefit', 'bill', 'billings', 'billwa', 'bk', 'bkg', 'card', 'cc', 'ccd', 'ch', 'change', 'charge', 'check', 'checkcard', 'chg', 'chk', 'ck', 'claim', 'claims', 'cn', 'coa', 'coe', 'compa', 'company', 'conf', 'confirmation', 'corp', 'corpor', 'corporati', 'corporatio', 'cr', 'crd', 'crdt', 'credit', 'creditcard', 'db', 'dbt', 'dd', 'dda', 'ddir', 'deb', 'debit', 'debits', 'dep', 'des', 'desc', 'descr', 'descriptive', 'dfas', 'dfasin', 'dir', 'dirdep', 'direct', 'disburseme', 'earned', 'ecc', 'edeposit', 'edi', 'edipyments', 'ee', 'eed', 'eff', 'effective', 'eft', 'enclos', 'ending', 'epay', 'epayment', 'eud', 'excessive', 'f', 'facfin', 'fee', 'fo', 'fr', 'frm', 'future', 'ho', 'hold', 'httpswww', 'inc', 'inst', 'internet', 'invoice', 'llc', 'mktp', 'mobile', 'number', 'online', 'paid', 'pay', 'payment', 'payments', 'paymnt', 'payout', 'pmnt', 'pmt', 'pmts', 'pos', 'pp', 'ppd', 'processed', 'pur', 'purcha', 'purchas', 'purchase', 'pym', 'pymnts', 'pymt', 'rcvd', 'rd', 'recd', 'received', 'ref', 'reim', 'remote', 'res', 'ret', 'reversal', 'reverse', 'reversed', 'rt', 'rtp', 'sale', 'sales', 'scheduled', 'sent', 'sha', 'share', 'shares', 'statement', 'store', 'storecard', 'sv', 'svc', 'sw', 'swach', 'swpos', 'swposauth', 'telephone', 'tfr', 'trace', 'tran', 'trans', 'transaction', 'transfer', 'trf', 'trn', 'vi', 'via', 'vis', 'visa', 'voucher', 'vstd', 'w', 'waived', 'web', 'withdraw', 'withdrawal', 'withdrwl', 'www', 'xfer', 'xhare']
        
        # Remove financial jargon terms
        memo = ' '.join([word for word in memo.split() if word.lower() not in jargon_words])
    
        # Remove US state abbreviations
        state_abbreviations = [
            'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA', 
            'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD', 
            'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ', 
            'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 
            'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY'
        ]
    
        memo = re.sub(r'\b(?:' + '|'.join(state_abbreviations) + r')\b', '', memo, flags=re.IGNORECASE)
    
        # Remove duplicated words 
        # Use a set to store unique words and preserve their order of first occurrence
        unique_words = set()
        memo = ' '.join([word for word in memo.split() if not (word in unique_words or unique_words.add(word))])
    
        return memo 
    
    def categorize_frequency(self, median_interval):
        if pd.isnull(median_interval):
            return 'other'
        days = median_interval
    
        if days >= 100:
            return 'longer than quarterly'
        elif 100 > days >= 85:
            return 'quarterly'
        elif 85 > days >= 33:
            return 'around every couple of months'
        elif 33 > days >= 25:
            return 'monthly'
        elif 25 > days >= 17:
            return 'around every couple of weeks'
        elif 17 > days >= 10:
            return 'bi-weekly'
        elif 10 > days >= 5:
            return 'weekly'
        elif 5 > days >= 1:
            return 'daily'
        else:
            return 'other'
    
    def feature_engineering(self, df):
        # Add transaction type label
        df['transaction_type'] = df['amount'].apply(lambda x: 'income' if x > 0 else 'debt')

        # Add clean description 
        df['clean_description'] = df['description'].apply(lambda x: self.preprocess_memo(x))

        # Add number of recurrences
        df['number_recurrences'] = df.groupby(['public_token', 'transaction_type', 'clean_description']).transform('size')

        # Add month of year and day of month columns
        df['day_of_month'] = df['date_posted'].dt.day
        df['month_of_year'] = df['date_posted'].dt.month
        
        # Add columns for date range brackets 
        day_tolerance = 3 #days
        df['day_tolerance_min'] = df['day_of_month'].apply(lambda x: max(1, x - day_tolerance))
        df['day_tolerance_max'] = df['day_of_month'].apply(lambda x: min(31, x + day_tolerance))

        # Add first & last transaction date per user and calculate days until last transaction and total date range
        df['date_last_transaction'] = df.groupby('public_token')['date_posted'].transform('max')
        df['date_first_transaction'] = df.groupby('public_token')['date_posted'].transform('min')
        # Calculate the difference in days and store it in a new column
        df['days_until_last_transaction'] = (df['date_last_transaction'] - df['date_posted']).dt.days
        # Calculate date range in months for all transactions per user
        df['transaction_date_range_months'] = round((((df['date_last_transaction'] - df['date_first_transaction']).dt.days) / 30), 2)

        # Add value tolerance thresholds 
        amount_tolerance = 0.1 
        df['min_amount'] = round(df['amount'].apply(lambda x: x + (x * amount_tolerance) if x < 0 else x - (x * amount_tolerance)), 2)
        df['max_amount'] = round(df['amount'].apply(lambda x: x - (x * amount_tolerance) if x < 0 else x + (x * amount_tolerance)), 2)

        # Filter for recurrent transactions
        # filtering for users with at least 12 months of data
        df_filtered_range = df[df['transaction_date_range_months'] >= 12]
        # filtering for transactions with more than 3 recurrences
        df_filtered = df_filtered_range[df_filtered_range['number_recurrences'] > 3]

        # Add interval and recurrence frequency, 'last_transaction_in_seq'
        # sort and calculate interval
        df_filtered = df_filtered.sort_values(by=['public_token', 'transaction_type', 'clean_description', 'date_posted'])  # Sort by all relevant columns
        
        # calculate last transaction or not
        df_filtered['last_transaction_in_seq'] = df_filtered.groupby(['public_token', 'transaction_type', 'clean_description'])['date_posted'] \
                                        .rank(method='dense', ascending=False) \
                                        .eq(1) \
                                        .map({True: 'Y', False: 'N'})
        
        df_filtered['interval'] = df_filtered.groupby(['public_token', 'transaction_type', 'clean_description'])['date_posted'].diff()
        df_filtered['interval_days'] = df_filtered['interval'].dt.days
        # Filter out '0 days' intervals & group by user, transaction type, and memo, and calculate median of 'interval'
        df_median = df_filtered[df_filtered['interval'] != '0 days'].groupby(['public_token', 'transaction_type', 'clean_description'])
        medians = df_median['interval'].median()
        means = df_median['interval_days'].mean()
        std_perc = ((df_median['interval_days'].std()) / means) * 100
        # Convert the result to a dictionary with index as keys
        result_dict_medians = medians.apply(lambda x: x.days).to_dict()
        result_dict_means = means.to_dict()
        result_dict_std = std_perc.to_dict()
        # Map dictionary to create 'median_interval', 'mean_interval', 'interval_std_%_of_mean' columns in original DataFrame
        df_filtered['median_interval'] = df_filtered.set_index(['public_token', 'transaction_type', 'clean_description']).index.map(result_dict_medians.get)
        df_filtered['mean_interval'] = df_filtered.set_index(['public_token', 'transaction_type', 'clean_description']).index.map(result_dict_means.get).map(lambda x: round(x,2))
        df_filtered['interval_std_%_of_mean'] = df_filtered.set_index(['public_token', 'transaction_type', 'clean_description']).index.map(result_dict_std.get).map(lambda x: round(x,2))

        # Apply categorize_frequency function to every record in 'interval' column
        df_filtered['recurrence_freq'] = df_filtered['median_interval'].apply(self.categorize_frequency)

        return df_filtered
