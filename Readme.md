# Fiber Optics Adoption Prediction Notebook

## Overview and objectives

The goal of this notebook is to predict fiber optics adoption based on categorical data and geo data from MOSAIKS API.

### Expectations

A model that generalize optimally well on unknown data, and have less train and inference time.

### File Description

This file is responsible for preprocessing the dataset, selecting meaningful geo features, constructing a model, evaluating the model, and creating a submission.

## Performance metric

The Evaluation Metric is AUC

### Score on Zindi

Private : `0.92589805`
Public : `0.922673591`

## ETL process

### Data Used

Train DataSet given in the competition `(Train.csv)`
Test DataSet given in the competition for submission creation `(Test.csv)`

### Features Used

The features are split in two. The categorical one, and the geo data (Numerical).
All Categorical feature are used in prediction, but only a handfull of numerical features are used.
The choice of numerical feature is done by Elimination based on correlation matrix.
The categorical Features Explanation are given in `Metadonnées.csv` file

### Input Files

- The train set : stored as `Train.csv` in the same directory
- The test set : stored as `Test.csv` in the same directory

## Data Modeling

### Description of the Data Model(s)

The project utilizes a voting ensemble method combining predictions of several powerful classifiers: CatBoostClassifier, XGBoostClassifier, LightGBMClassifier, and AdaBoostClassifier. The voting approach leverages the strengths of each individual model to improve overall performance. This methodology is grounded in the theory that diverse models, when combined, can produce more robust and accurate predictions.

#### Model architecture

![image](image.png)

### Feature Selection, Engineering, and Normalization

Feature selection was performed by eliminating multicollinearity among numerical features. Multicollinearity can distort the performance of machine learning models, leading to unreliable results. By removing highly correlated features, we ensure that the model learns distinct and relevant patterns from the data. For further reading on the effects of multicollinearity, refer to studies such as "The Problem of Multicollinearity in Regression Analysis" (Farrar & Glauber, 1967) and "Multicollinearity: Causes, Effects, and Remedies" (O’Brien, 2007).

Normalization of features was conducted using MinMaxScaler, which scales the data to a fixed range of [0, 1]. This process ensures that all features contribute equally to the model's learning process and prevents dominance by features with larger numerical ranges. For more information on the benefits of normalization, see the study "The Effect of Standardization and Normalization on Neural Networks" (Patro & Sahu, 2015).

### Model Training

The models in the voting ensemble were trained with the following configurations:

- **CatBoostClassifier**: `CatBoostClassifier(n_estimators=450, learning_rate=0.2, random_state=0, max_depth=10, eval_metric='AUC', loss_function='Logloss', thread_count=-1)`
- **XGBoostClassifier**: `xgb.XGBClassifier(n_estimators=1300, learning_rate=0.1, random_state=0, max_depth=150, eval_metric='auc', objective='binary:logistic')`
- **AdaBoostClassifier**: `AdaBoostClassifier(n_estimators=2000, learning_rate=0.01, random_state=0)`
- **LightGBMClassifier**: `lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.01, max_depth=25, random_state=42, n_jobs=-1, metric='auc', objective='binary')`

#### Explanation of Hyperparameters

- **CatBoostClassifier**:
  - `n_estimators=450`: Number of trees to be built.
  - `learning_rate=0.2`: Step size shrinkage used to prevent overfitting.
  - `random_state=0`: Seed used by the random number generator.
  - `max_depth=10`: Maximum depth of the tree to control overfitting.
  - `eval_metric='AUC'`: Evaluation metric used to monitor the model's performance.
  - `loss_function='Logloss'`: Loss function used to optimize the model.
  - `thread_count=-1`: Number of threads used for training; -1 means using all available threads.

- **XGBoostClassifier**:
  - `n_estimators=1300`: Number of boosting rounds.
  - `learning_rate=0.1`: Shrinks the feature weights to make the boosting process more conservative.
  - `random_state=0`: Seed for random number generation.
  - `max_depth=150`: Maximum depth of a tree.
  - `eval_metric='auc'`: Evaluation metric to be monitored during training.
  - `objective='binary:logistic'`: Specifies the learning task and the corresponding learning objective.

- **AdaBoostClassifier**:
  - `n_estimators=2000`: Number of weak learners (trees) to be used.
  - `learning_rate=0.01`: Weight applied to each classifier at each boosting iteration.
  - `random_state=0`: Seed for random number generation.

- **LightGBMClassifier**:
  - `n_estimators=1500`: Number of boosting rounds.
  - `learning_rate=0.01`: Shrinks the feature weights to make the boosting process more conservative.
  - `max_depth=25`: Maximum depth of a tree.
  - `random_state=42`: Seed for random number generation.
  - `n_jobs=-1`: Number of parallel threads used to run boosting.
  - `metric='auc'`: Evaluation metric used to monitor the model's performance.
  - `objective='binary'`: Specifies the learning task and the corresponding learning objective.

These hyperparameters were chosen based on prior experimentation and theoretical insights to optimize performance. Parameters like `n_estimators`, `learning_rate`, and `max_depth` control the complexity and learning dynamics of the models, ensuring they generalize well to new data without overfitting.

### Model Validation and Performance Measurement

Model validation was conducted using cross-validation techniques to ensure that the model's performance is consistent and not overfitted to the training data. The primary evaluation metric used was the Area Under the Curve (AUC), which provides a comprehensive measure of the model's ability to distinguish between classes.

The performance of the voting model was assessed by comparing the AUC scores. This comparison allows us to verify the effectiveness of the voting approach in enhancing predictive accuracy.

## Environnements

- Python 3.11.7
- Anaconda 2024-02
- Developement OS : Linux  6.9.0-1-MANJARO
- The env reproduction file is in `environment.yml` in the same directory

## Running Order of the Cells

`The cells of this notebook must be run in ascending order (From First cell to Last Cell)`

## Runtime

### Estmated Runtime of the whole notebook

This notebook takes `40 min ~ 1 hour` to run on the tests machine :  `(Intel 8th Gen Core i5 with 32 GB RAM)` && `(Intel 6th Gen Core i5 with 16 GB RAM)`

## Inference

This project as given, is not yet deployed. But if it has to be, these are the following points:

### Infrastructure and Services

The ensemble model, composed of XGBoost, CatBoost, LightGBM, and AdaBoost, will be deployed on a cloud-based infrastructure for scalability and flexibility. We will utilize Docker containers to encapsulate, ensuring consistent performance across different environments. Kubernetes will manage these containers, providing orchestration and scalability.

### Inputting New Data and Output Interpretation

New data will be input through secure APIs that preprocess the data according to the models' requirements (e.g., feature scaling, encoding). The preprocessed data will then be fed into the model to produce the final prediction. This output will be interpreted by downstream services that apply business rules or transformations to make the predictions actionable for end-users.

### Model Updates and Versioning

1. **Version Control**: Each model version (XGBoost, CatBoost, LightGBM, AdaBoost) will be versioned using a consistent numbering scheme (e.g., Semantic Versioning).

2. **Rollout Strategy**: New versions of the models will undergo rigorous testing in a staging environment before deployment to production. This ensures that updates do not compromise the performance or stability of the system.

### Retraining Strategies

1. **Data Collection**: Data for retraining will be collected at regular intervals, ensuring that the models stay updated with the latest trends and patterns in the data.

2. **Automated Pipelines**: Automated pipelines will preprocess new data, retrain each model with the updated dataset, and evaluate model performance against the AUC metrics.

3. **Incremental Learning**: To minimize downtime and resource consumption, incremental learning techniques will be employed where feasible, allowing models to learn from new data without requiring a full retraining from scratch.

## Monitoring and Maintenance

1. **Health Checks**: Continuous monitoring will be implemented to detect performance degradation or anomalies in predictions. Alerts will notify the operations team to investigate and take corrective actions promptly.

2. **Maintenance Schedule**: Scheduled maintenance windows will be established for updating dependencies, applying security patches, and optimizing model performance based on feedback and new research advancements.

### Models

1. **Performance Monitoring**: Monitor model performance metrics consistently and up automated alerts for significant performance degradation.

2. **Data Drift Detection**: Implement data drift monitoring to detect changes in input data distribution that may impact model performance. Trigger retraining or model update processes as needed.

3. **Versioning and Deployment**: Utilize version control for models and deploy using controlled rollout strategies (e.g., blue-green deployment) to minimize downtime and ensure smooth transitions between versions.

### Inference Systems

1. **Health Checks**: Monitor the health of inference systems, including API endpoints, containerized services, and underlying infrastructure. Set up automated health checks and alerts for system failures or performance issues.

2. **Scalability**: Design inference systems to scale horizontally (e.g., Kubernetes auto-scaling) based on workload demand. Monitor resource utilization and plan capacity upgrades proactively.

3. **Logging and Metrics**: Capture and analyze logs and metrics from inference systems to identify bottlenecks, optimize performance, and troubleshoot issues promptly.

### Strategies for Scaling and Lifecycle Management

1. **Scaling the Solution**: Ensure components are designed for horizontal scaling to accommodate increased data volumes or user traffic. Implement cloud-native services (e.g., AWS ECS, Azure Kubernetes Service) for auto-scaling capabilities.

2. **Load Balancing**: Implement load balancing techniques to distribute workload across multiple instances of ETL processes, models, and inference systems, optimizing resource utilization and responsiveness.

3. **Database Optimization**: Optimize database performance through indexing, partitioning, and query optimization to support scalability and maintain responsiveness.

## Output Files

- The submission file : stored as `voting_testing_submission.csv` in the same directory

## Project Files Structure

![image-2](image-2.png)
