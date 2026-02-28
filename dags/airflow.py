from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from src.lab import load_data, data_preprocessing, build_save_model, evaluate_model
from airflow import configuration as conf

# Enable pickle support for XCom
conf.set('core', 'enable_xcom_pickling', 'True')

default_args = {
    'owner': 'your_name',
    'start_date': datetime(2024, 1, 1),
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'Airflow_Lab1',
    default_args=default_args,
    description='Breast Cancer classification using Random Forest',
    schedule_interval=None,  # Manual trigger
)

load_data_task = PythonOperator(
    task_id='load_data_task',
    python_callable=load_data,
    dag=dag,
)

preprocess_task = PythonOperator(
    task_id='data_preprocessing_task',
    python_callable=data_preprocessing,
    dag=dag,
)

build_model_task = PythonOperator(
    task_id='build_save_model_task',
    python_callable=build_save_model,
    dag=dag,
)

evaluate_model_task = PythonOperator(
    task_id='evaluate_model_task',
    python_callable=evaluate_model,
    dag=dag,
)

# Task dependencies
load_data_task >> preprocess_task >> build_model_task >> evaluate_model_task