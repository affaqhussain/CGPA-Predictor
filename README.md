# CGPA Predictor Using R

A Student GPA Prediction project developed using **R Programming**, **Multiple Linear Regression (MLR)**, **Support Vector Machine (SVM)**, and **Shiny**.

The project analyzes student academic performance and predicts GPA based on different academic and personal factors.

## Project Overview

This project explores the relationship between student performance and factors such as:

- Weekly Study Time
- Number of Absences
- Parental Support
- Extracurricular Activities
- Tutoring

Two machine learning models are implemented to predict student GPA:

1. Multiple Linear Regression (MLR)
2. Support Vector Machine (SVM)

The models are evaluated and compared using Mean Squared Error (MSE) and Root Mean Squared Error (RMSE).

## Features

- Exploratory Data Analysis (EDA)
- Summary Statistics
- Box and Whisker Plots
- Scatter Plot Matrix
- Multiple Linear Regression
- Support Vector Machine
- SVM Hyperparameter Tuning
- Model Diagnostics
- Model Performance Comparison
- Interactive GPA Prediction Dashboard

## Technologies Used

- R Programming
- Shiny
- Shiny Dashboard
- ggplot2
- GGally
- e1071
- caret
- Metrics
- car
- gridExtra

## Project Structure

```text
CGPA-Predictor/
│
├── Student_GPA_App.R
├── Student_GPA_Project.R
├── data/
│   └── student_gpa_500.csv
├── report/
│   ├── Project_Report.pdf
│   └── Project_Report.tex
├── README.md
├── LICENSE
└── .gitignore
```

## Dataset

The project uses a dataset containing 500 student observations and six variables.

**Target Variable:**
- GPA

**Independent Variables:**
- StudyTimeWeekly
- Absences
- ParentalSupport
- Extracurricular
- Tutoring

Dataset Source: Student Performance Dataset by Rabie El Kharoua (Kaggle).

[Add the original Kaggle dataset URL here.]

## Installation

Install R and RStudio, then install the required packages:

```r
install.packages(c(
  "shiny", "shinydashboard", "ggplot2",
  "GGally", "e1071", "caret", "Metrics",
  "car", "gridExtra"
))
```

## How to Run

1. Clone or download this repository.
2. Open the project folder in RStudio.
3. Ensure the dataset is located inside the `data` folder.
4. Run the following command to launch the interactive application:

```r
shiny::runApp(".", launch.browser = TRUE)
```

Alternatively, run `Student_GPA_Project.R` to execute the statistical analysis and model comparison.

## Model Evaluation

The project compares MLR and SVM using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

Lower MSE and RMSE indicate better prediction performance on the test dataset.

## Interactive Dashboard

The Shiny application provides:

- Statistical summaries
- Data visualizations
- MLR model analysis
- SVM model analysis
- Model comparison
- Interactive GPA prediction

## Authors

- M. Affaq
- Sufyan Akbar
- Saim Tahir

## Academic Project

Developed as part of the Probability & Statistics course at FAST NUCES, Islamabad.

**Note:** This project is intended for educational and analytical purposes. Predicted GPA values are estimates and should not be treated as guaranteed academic outcomes.