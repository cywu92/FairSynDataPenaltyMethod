from abc import abstractmethod
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
import numpy as np
import itertools


class Dataset:
    def __init__(self, name, rawdata_path, mode, datasets_path, results_path, sensitive_attributes, target, cat_columns, all_columns, number_of_clients,
                 num_clients_per_round, num_epochs, learning_rate):
        self.name = name
        self.rawdata_path = rawdata_path
        self.mode = mode
        self.datasets_path = datasets_path
        self.results_path = results_path
        self.sensitive_attributes = sensitive_attributes
        self.df = pd.read_csv('./rawdata/{}.csv'.format(self.name))
        self.sensitive_idx = [self.df.columns.get_loc(s.name) for s in sensitive_attributes]
        self.target = target
        self.cat_columns = cat_columns
        self.all_columns = all_columns
        self.n_features = len(all_columns)
        self.number_of_clients = number_of_clients
        self.num_clients_per_round = num_clients_per_round
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.combs = self.create_combinations(True)
        self.combs_without_target = self.create_combinations(False)

    def preprocess(self):
        df = pd.read_csv('./rawdata/{}.csv'.format(self.name))
        df = self.custom_preprocess(df)

        if self.name == "law":  # already clean
            return df
        elif self.name == "dutch":
            return df

        df[self.cat_columns] = df[self.cat_columns].astype('category')
        df[self.cat_columns] = df[self.cat_columns].apply(lambda x: x.cat.codes)

        return df

    def train_val_test_split(self, seed):
        df = self.preprocess()
        X = df.loc[:, df.columns != self.target.name].to_numpy()
        y = df[self.target.name].to_numpy()
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=seed)
        x_test, x_val, y_test, y_val = train_test_split(x_test, y_test, test_size=0.5, random_state=seed)
        x_train = x_train.astype(np.float32)
        y_train = y_train.astype(np.int32)
        x_test = x_test.astype(np.float32)
        y_test = y_test.astype(np.int32).reshape(len(y_test), 1)
        x_val = x_val.astype(np.float32)
        y_val = y_val.astype(np.int32).reshape(len(y_val), 1)

        return x_train, y_train, x_test, y_test, x_val, y_val


    def _calculate_sp(self, df, dataset):
        df_temp_unpriv = df.copy(deep=True)
        df_temp_priv = df.copy(deep=True)

        for s in dataset.sensitive_attributes:
            df_temp_unpriv = df_temp_unpriv[df_temp_unpriv[s.name] == 0.0]
            df_temp_priv = df_temp_priv[df_temp_priv[s.name] == 1.0]

        S_0 = len(df_temp_unpriv)
        S_1 = len(df_temp_priv)
        df_temp_unpriv = df_temp_unpriv[df_temp_unpriv[dataset.target.name] == 1.0]
        df_temp_priv = df_temp_priv[df_temp_priv[dataset.target.name] == 1.0]
        Y_1_S_0 = len(df_temp_unpriv)
        Y_1_S_1 = len(df_temp_priv)

        print("S_0", S_0)
        print("Y_1_S_0", Y_1_S_0)
        print("S_1", S_1)
        print("Y_1_S_1", Y_1_S_1)

        if S_0 == 0 or S_1 == 0:
            return 0

        if (Y_1_S_1 / S_1) == 0:
            return 0
        return round((Y_1_S_0 / S_0) / (Y_1_S_1 / S_1), 3)

    # Returns something like: [{'income': 1.0, 'gender': 1.0}, {'income': 1.0, 'gender': 0.0}, {'income': 0.0,
    # 'gender': 1.0}, {'income': 0.0, 'gender': 0.0}]
    def create_combinations(self, with_target):

        for s in self.sensitive_attributes:
            classes = [[
                {s.name: [1, s.positive, s.positive_label]},
                {s.name: [0, s.negative, s.negative_label]}
            ]]

        if with_target:
            classes.append([
                {self.target.name: [1, self.target.positive, self.target.positive_label]},
                {self.target.name: [0, self.target.negative, self.target.negative_label]}
            ])

        combs_tuples = itertools.product(*classes)
        # If "print(list(combs_tuples))", get below:
        #[({'pass_bar': [1, 1.0, 'pass']}, {'race': [1, ['White'], 'White']}), ({'pass_bar': [1, 1.0, 'pass']}, {'race': [0, ['Non-White'], 'Non-White']}), ({'pass_bar': [0, 0.0, 'non-pass']}, {'race': [1, ['White'], 'White']}), ({'pass_bar': [0, 0.0, 'non-pass']}, {'race': [0, ['Non-White'], 'Non-White']})]
        combs = []
        for comb_tuples in combs_tuples:
            comb = {}
            for d in comb_tuples:
                comb.update(d)
            combs.append(comb)

        return combs

    @abstractmethod
    def custom_preprocess(self, df):
        raise NotImplementedError("Must override update")


# comb = {"gender": "Female", "income": ">50K"}
def get_weight(df, comb):
    df_temp = df.copy(deep=True)
    expected = 1

    for attribute_name, [attribute_value, _, _] in comb.items():
        df_temp = df_temp[df_temp[attribute_name] == attribute_value]
        expected = expected * (len(df[df[attribute_name] == attribute_value]) / len(df))

    observed = len(df_temp) / len(df)
    if observed == 0 or expected == 0:
        weight = 1.0
    else:
        weight = expected / observed

    return weight


def get_indexes_for_weight(df_i, comb):
    df_temp = df_i.copy(deep=True)

    for k, [v, _, _] in comb.items():
        df_temp = df_temp[df_temp[k] == v]

    return df_temp.index.values.tolist()
