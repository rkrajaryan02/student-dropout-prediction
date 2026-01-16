import pandas as pd
from pathlib import Path

# laod data 
def load_data(Raw_data_path:Path)->pd.DataFrame:
      df=pd.read_csv(Raw_data_path)
      return df

# standardize column names 
def standardize_column_names(df:pd.DataFrame)->pd.DataFrame:
      df=df.copy()
      df.columns=(
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ","_")
            .str.replace("?", "", regex=False)
      )

      return df

# normalizing string text 
def normalize_categorical_text(df:pd.DataFrame)->pd.DataFrame:
      for col in df.select_dtypes(include="object"):
            df[col]=(
                  df[col]
                  .astype(str)
                  .str.strip()
                  .str.lower()

            )
      return df


#  Encode binary categorical columns into 0 and 1 
def encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
      df=df.copy()

      binary_map={
            "yes":1,
            "no":0,
            "male":1,
            "female":0,
            "m":1,
            "f":0
      }

      for col in df.select_dtypes(include="object"):
            unique_values=set(df[col].unique())

            # Only encode columns that are truly binary
            if unique_values.issubset(binary_map.keys()):
                  df[col] = df[col].map(binary_map)

      return df

def  convert_numeric_columns(df:pd.DataFrame)->pd.DataFrame:
      df=df.copy()

      for col in df.columns:
            df[col]=pd.to_numeric(df[col],errors="ignore")
      return df

def encode_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode target column with three classes into binary:
    Dropout -> 1
    Graduate / Enrolled -> 0
    """
    df = df.copy()

    df["dropout_binary"] = df["target"].map({
        "dropout": 1,
        "graduate": 0,
        "enrolled": 0
    })

    return df


def save_clean_data(df:pd.DataFrame,output_path:Path)->None:
      df.to_csv(output_path,index=False)
      print(f"clean data saved to {output_path}")





    

      













def main():
      BASE_DIR=Path(__file__).resolve().parents[1]
      RAW_DATA_PATH=BASE_DIR/"data"/"raw"/"dataset.csv"
      PROCESSED_DATA_PATH= BASE_DIR / "data" / "processed" / "student_dropout_clean.csv"

      df=load_data(RAW_DATA_PATH)
      df=standardize_column_names(df)
      df=normalize_categorical_text(df)
      df=encode_binary_columns(df)
      df=encode_target_column(df)
      df=convert_numeric_columns(df)

      PROCESSED_DATA_PATH.parent.mkdir(exist_ok=True)

      save_clean_data(df,PROCESSED_DATA_PATH)

if __name__=="__main__":
      main()
        
        




