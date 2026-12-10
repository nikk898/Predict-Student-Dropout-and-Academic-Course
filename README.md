# **Predict Student Dropout And Academic Course - classification algorithms study of cases**

### Definition:

 This is a data science project based off Predict Students' Dropout and Academic Success base data, found in UC Irvine machine learning repository.

 The main goal of this project was to analyze the efficiency of four different classification algorithms and establish metrics to find out which one performed the better.

### Algorithms:

 The four algorithms used were, in order:

   1. Random Forest
   2. KNN
   3. Multinomial Logistic Regression
   4. SVM

### Metrics:

Some of the main metrics used to understand the efficiency of each algorithms were:

   1. F1 macro (average for each target class reached)
   2. Precision
   3. Recall
   4. Accuracy
   5. Confusion matrices

### Languages and Libraries:

The python language was used in this project, along with sklearn and pandas libraries.

### Branchs and pre-processing:

We divided the project in five different branchs, in a way that the main branch contains the general pre-processing procedure and the other four branchs contain the content from main and its own specified pre-processing procedure.

### Procedure:

After the specified pre-processing is done, each algorithm is executed through stratified cross validation, using an 80/20 split, these algorithms generate an output specifying the general metrics for two different versions of hyperparameters combinations found by GridSearchCV function and a final comparisson of results of these combinations.
