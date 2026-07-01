import os,warnings,sys

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from urllib.parse import urlparse
import mlflow
from mlflow.models import infer_signature

import logging

logging.basicConfig(level=logging.WARN)
logger=logging.getLogger(__name__)

def eval_metrics(actual,pred):
    rmse=np.sqrt(mean_squared_error(actual,pred))
    mae=mean_absolute_error(actual,pred)
    r2=r2_score(actual,pred)
    return rmse,mae,r2


if __name__=="__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Read the wine-quality csv file from the URL
    csv_url=(
        "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    )

    try:
        data=pd.read_csv(csv_url,sep=";")
    except Exception as e:
        logger.exception(
            "Unable to download training & test CSV, check your internet connect. Error: %s" % e
        )

    # Split the data into training and test sets. (0.75,0.25) split.

    train,test=train_test_split(data)

    ## The predicted column is "quality" which is scalar from [3,9]

    train_x=train.drop(['quality'],axis=1)
    test_x=test.drop(['quality'],axis=1)
    train_y=train[["quality"]]
    test_y=test[["quality"]]

    alpha=float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
    l1_ratio=float(sys.argv[2]) if len(sys.argv) > 2 else 0.1 ## you can keep adjusting this value to experiment

    mlflow.set_experiment('"Wine Quality - ElasticNet 2"') 
    ## We use this to name the experiment session. If you dont include it the UI will show default. Click it to see the experiments within the session 

    with mlflow.start_run():
        lr=ElasticNet(alpha=alpha,l1_ratio=l1_ratio,random_state=42)
        lr.fit(train_x,train_y)

        predicted_qualities=lr.predict(test_x)

        (rmse, mae, r2) = eval_metrics(test_y,predicted_qualities)

        print("Elasticnet model (alpha={:f}, l1_ratio={:f}):".format(alpha,l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)

        ## for the tracking
        mlflow.log_param("alpha",alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse",rmse)
        mlflow.log_metric("r2",r2)
        mlflow.log_metric("mae",mae)

        predictions=lr.predict(train_x)
        signature=infer_signature(train_x,predictions)

        tracking_url_type_store=urlparse(mlflow.get_tracking_uri()).scheme ## because we are doing this locally, it will return none/empty

        # Model registry does not work with file store
        if tracking_url_type_store != "file":
            # Register the model
            # There are other ways to use the Model Registry, which depends on
            # please refer to the mlflow doc (online) for more information

            mlflow.sklearn.log_model(
                lr,"model",registered_model_name="ElasticWineModel",
                signature=signature
            )

        else:
            mlflow.sklearn.log_model(
                lr,"model",signature=signature
            )
            
## Now you will see a folder called mlruns that tracks allt he activities of this app
## Text '> mlflow ui' in the terminal to get the user interface url for visualization
## The more times you run the app the more experiments tracked. You will be able to compare in the UI


        