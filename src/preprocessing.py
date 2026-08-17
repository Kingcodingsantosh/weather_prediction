import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

class WeatherPreprocessor:
    def __init__(self):
        # We increase max_iter slightly to help convergence, but tol=0.1 speeds it up.
        self.imputer = IterativeImputer(max_iter=15, tol=0.1, random_state=42)
        self.scaler = StandardScaler()
        
        # We will use Scikit-Learn's encoder to prevent the missing column error
        self.encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        
        self.continuous_cols = [
            'MinTemp', 'MaxTemp', 'Rainfall', 'WindGustSpeed',
            'WindSpeed9am', 'WindSpeed3pm', 'Humidity9am', 'Humidity3pm',
            'Pressure9am', 'Pressure3pm', 'Temp9am', 'Temp3pm',
            'Sunshine', 'Evaporation', 'Cloud3pm', 'Cloud9am'
        ]
        self.nominal_cols = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm']
        self.cols_to_impute = None
        self.encoded_col_names = None

    def _base_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Missing indicators
        sparse_cols = ['Sunshine', 'Evaporation', 'Cloud3pm', 'Cloud9am']
        for col in sparse_cols:
            df[f"{col}_is_missing"] = np.where(df[col].isnull(), 1.0, 0.0)

        # Date engineering
        df['Date'] = pd.to_datetime(df['Date'])
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        df.drop(columns=['Date'], inplace=True)

        # Handle simple categorical logic
        cat_cols = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainToday']
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
            
        df['RainToday'] = df['RainToday'].map({'Yes': 1, 'No': 0})
        
        return df

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        X_train = self._base_engineering(X_train)
        
        # 1. Fit and transform the categorical columns safely
        encoded_data = self.encoder.fit_transform(X_train[self.nominal_cols])
        self.encoded_col_names = self.encoder.get_feature_names_out(self.nominal_cols)
        
        # Create a dataframe from the encoded data and drop original nominal columns
        encoded_df = pd.DataFrame(encoded_data, columns=self.encoded_col_names, index=X_train.index)
        X_train = pd.concat([X_train.drop(columns=self.nominal_cols), encoded_df], axis=1)

        # 2. Identify which columns need imputation
        self.cols_to_impute = X_train.columns[X_train.isnull().any()].tolist()
        
        # 3. Fit and transform the imputer
        X_train[self.cols_to_impute] = self.imputer.fit_transform(X_train[self.cols_to_impute])
        
        # 4. Fit and transform the scaler
        X_train[self.continuous_cols] = self.scaler.fit_transform(X_train[self.continuous_cols])
        
        # Final pass to ensure all column names are string type (Scikit-learn requires this)
        X_train.columns = X_train.columns.astype(str)
        return X_train

    def transform(self, X_test: pd.DataFrame) -> pd.DataFrame:
        X_test = self._base_engineering(X_test)
        
        # 1. Transform categorical columns safely
        encoded_data = self.encoder.transform(X_test[self.nominal_cols])
        encoded_df = pd.DataFrame(encoded_data, columns=self.encoded_col_names, index=X_test.index)
        X_test = pd.concat([X_test.drop(columns=self.nominal_cols), encoded_df], axis=1)

        # 2. Transform the imputer
        X_test[self.cols_to_impute] = self.imputer.transform(X_test[self.cols_to_impute])
        
        # 3. Transform the scaler
        X_test[self.continuous_cols] = self.scaler.transform(X_test[self.continuous_cols])
        
        # Final pass to ensure all column names are string type
        X_test.columns = X_test.columns.astype(str)
        return X_test

def get_prepared_data(file_path: str):
    df = pd.read_csv(file_path)
    df = df.dropna(subset=['RainTomorrow']).copy()
    
    X = df.drop(columns=['RainTomorrow'])
    y = df['RainTomorrow'].map({'Yes': 1, 'No': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    preprocessor = WeatherPreprocessor()
    X_train_clean = preprocessor.fit_transform(X_train)
    X_test_clean = preprocessor.transform(X_test)
    
    # passing the preprocessor object back to the main script
    return X_train_clean, X_test_clean, y_train, y_test, preprocessor