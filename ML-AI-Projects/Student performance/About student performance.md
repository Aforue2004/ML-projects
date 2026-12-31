## **STUDENT PERFORMANCE PREDICATION**

This project analyzes the Student Performance dataset and builds a classification model to predict students’ academic success. The goal is to help educators and policymakers identify key factors affecting performance and provide early interventions.

## Dataset

## Source: Kaggle – Student Performance Dataset
- Size: 5,000 rows × 15 columns

## Features:
StudentID, Age, gender, Ethnicity, parentalsupport, Studytime, Absences, tutoring, ParentalEducation, Extracurricular, sports, music, voluteer, Gpa, GradeClass
  
## Target: GradeClass classification:
                                  (0: 4.00 - 3.50(Firstclass students)
                                   1: 3.49 - 3.00(Secondclass lower students)
                                   2: 2.99 - 2.00(Secondclass lower students)
                                   3: 1.99 - 1.00(Thirdclass students)
                                   4: 0.9 - 0.01 (Pass students).
## Methodology

- **Data Preprocessing**

Data Visualization to fine trends and patterns in the dataset, plotted a correlation matrix to show
the different relationhip in the Dataset and evaulate, the most important independen variables for the target variable

- **Model Training**

The model was training using RandonForsetClassifer because it makes us eof ensemble techiques by combining multiple DecesionTreeclassifer to make a more accuarcy and presice prediction also allows for simple classification results as in the diagram used Confusion martix to anayslsis predications.

- **Evaluation**

Used R2 score, MAE, MSE.

- **Generated Confusion Matrix to analyze predictions.**

<img width="539" height="453" alt="download" src="https://github.com/user-attachments/assets/83bef3ae-9c62-4090-860e-3245476c2886" />

