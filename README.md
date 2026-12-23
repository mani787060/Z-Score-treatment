# Z-Score Treatment in Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

Outliers are observations that differ significantly from the general pattern of a dataset. They may occur because of measurement errors, unusual events, incorrect data entry, or naturally extreme values.

This project demonstrates **outlier detection and treatment using the Z-Score Method**, a statistical technique that measures how far a numerical observation is from its feature's mean in terms of standard deviations.

A commonly used threshold is **±3**. Observations with Z-Scores below -3 or above +3 are flagged as potential outliers.

Using the `placement.csv` dataset, this project explores how to calculate Z-Scores, identify extreme observations, apply threshold-based filtering, and compare data distributions before and after treatment.

The objective is to understand how statistical outlier detection can support data preprocessing in machine learning workflows.

## 🎯 Project Objectives

- Understand the concept of outliers and their impact on data analysis.
- Learn how the Z-Score method identifies extreme observations.
- Calculate the mean and standard deviation of numerical features.
- Apply Z-Score thresholds to detect potential outliers.
- Perform threshold-based outlier treatment.
- Compare datasets before and after outlier removal.
- Visualize changes in numerical distributions.
- Understand the assumptions, advantages, and limitations of Z-Score treatment.

## 📂 Repository Structure

```text
Z-Score-treatment/
│
├── Z-score-treatment.ipynb
├── placement.csv
└── README.md
```

## 📊 Dataset Description

**Dataset:** `placement.csv`

The project uses a placement dataset to demonstrate statistical outlier detection and treatment.

The dataset provides numerical observations that can be analyzed using the Z-Score method.

Before applying the technique, it is important to:

- Inspect the dataset structure.
- Identify numerical and categorical columns.
- Check missing values.
- Understand the distribution of numerical features.
- Examine whether extreme observations are genuine or potential data errors.

**Note:** Z-Score calculations are intended for numerical features. Categorical columns should not be included directly in the calculation.

## 🧠 What Is an Outlier?

An outlier is a data point that lies unusually far from the majority of observations.

For example, consider the following values:

```text
10, 12, 11, 13, 12, 14, 11, 100
```

Most observations are between 10 and 14, while 100 is considerably larger than the others.

The value 100 may be a potential outlier, but it should be investigated before removal. It could represent a genuine observation rather than an error.

Outlier detection helps identify such unusual values for further analysis.

## 📖 Understanding the Z-Score Method

The Z-Score, also known as the standard score, measures the distance between an observation and the mean in units of standard deviation.

### Mathematical Formula

\[
Z = \frac{X-\mu}{\sigma}
\]

Where:

- \(X\) = Individual data point.
- \(\mu\) = Mean of the feature.
- \(\sigma\) = Standard deviation of the feature.
- \(Z\) = Calculated Z-Score.

### Interpretation of Z-Scores

| Z-Score | Interpretation |
|---|---|
| 0 | Observation is equal to the mean. |
| +1 | One standard deviation above the mean. |
| -1 | One standard deviation below the mean. |
| +2 | Two standard deviations above the mean. |
| -2 | Two standard deviations below the mean. |
| Greater than +3 | Potential upper outlier. |
| Less than -3 | Potential lower outlier. |

### Common Threshold

A frequently used rule is:

\[
|Z| > 3
\]

An observation is flagged when its absolute Z-Score exceeds 3.

This is a practical rule of thumb, not a universal definition of an outlier. Its usefulness depends on the distribution and context of the data.

## ⚙️ How Z-Score Outlier Detection Works

The general workflow involves the following stages:

1. **Data Exploration:** Load the dataset and inspect its structure.
2. **Feature Selection:** Identify numerical columns suitable for statistical analysis.
3. **Statistical Calculation:** Calculate the mean and standard deviation for each selected feature.
4. **Z-Score Calculation:** Measure how far each observation is from its feature mean.
5. **Outlier Identification:** Apply a selected threshold, commonly ±3.
6. **Outlier Treatment:** Investigate flagged observations and decide whether to retain, correct, cap, or remove them.
7. **Visualization:** Compare distributions before and after treatment.

### Workflow Diagram

```text
          Original Dataset
                 |
                 v
          Data Exploration
                 |
                 v
       Select Numerical Features
                 |
                 v
       Calculate Mean and Std
                 |
                 v
          Calculate Z-Scores
                 |
                 v
        Apply Threshold (±3)
                 |
                 v
       Identify Potential Outliers
                 |
                 v
        Review and Treat Values
                 |
                 v
       Compare Before and After
                 |
                 v
         Treated Dataset
```

## 💻 Implementation Guide

The following examples illustrate the standard Python workflow for Z-Score detection and treatment. They are reference examples and may need adjustment to match the exact column names and operations in the notebook.

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
```

### 2. Load the Dataset

```python
df = pd.read_csv("placement.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
```

These checks help understand the dataset before applying any statistical transformation.

### 3. Select Numerical Features

```python
numerical_df = df.select_dtypes(include=np.number)
```

Only numerical columns should be used for Z-Score calculations.

### 4. Calculate Z-Scores

```python
z_scores = (
    numerical_df - numerical_df.mean()
) / numerical_df.std()
```

This calculates the standardized distance of each observation from its corresponding feature mean.

Pandas uses sample standard deviation by default (`ddof=1`). The standard deviation convention should remain consistent throughout the analysis.

### 5. Identify Potential Outliers

```python
threshold = 3

outlier_mask = z_scores.abs() > threshold

outlier_counts = outlier_mask.sum()

print(outlier_counts)
```

The resulting mask identifies observations whose absolute Z-Score exceeds the selected threshold for each numerical feature.

### 6. Apply Threshold-Based Filtering

```python
cleaned_df = df[
    ~(z_scores.abs() > threshold).any(axis=1)
]
```

This example removes an entire row if at least one selected numerical feature exceeds the threshold.

**Important:** Row-wise removal can discard valid information from other columns. Review flagged observations before applying this approach to a real dataset.

### 7. Compare Dataset Dimensions

```python
print("Original shape:", df.shape)
print("Treated shape:", cleaned_df.shape)
```

This helps understand how many observations remain after filtering.

### 8. Visualize Distributions

```python
column = numerical_df.columns[0]

plt.figure(figsize=(10, 5))

sns.boxplot(x=df[column])

plt.title(f"Before Treatment: {column}")
plt.show()
```

After treatment:

```python
plt.figure(figsize=(10, 5))

sns.boxplot(x=cleaned_df[column])

plt.title(f"After Treatment: {column}")
plt.show()
```

Boxplots can help visually compare the spread of numerical features and identify changes after treatment.

## 📊 Z-Score and Outlier Treatment

| Component | Purpose |
|---|---|
| Mean | Measures the central value of a feature. |
| Standard Deviation | Measures the spread of observations. |
| Z-Score | Expresses distance from the mean in standard deviation units. |
| Threshold | Defines which observations are flagged. |
| Outlier Mask | Identifies observations exceeding the threshold. |
| Filtering | Removes selected observations based on a treatment rule. |

## 🔍 Key Observations

- Z-Score measures how far an observation is from its feature mean.
- A threshold of ±3 is commonly used to identify potential outliers.
- The method is generally more suitable for approximately normally distributed numerical features.
- Skewed distributions can produce misleading outlier flags.
- Extreme observations can influence the mean and standard deviation used in the calculation.
- Changing the threshold changes the number of observations identified.
- Removing observations can change the shape, spread, and size of the dataset.
- Outliers should be investigated before deciding whether they need treatment.

## ✅ Advantages

- Simple mathematical concept and implementation.
- Easy to calculate using NumPy and Pandas.
- Useful for identifying unusually high or low numerical observations.
- Provides a consistent statistical scale for comparing deviations within a feature.
- Can be integrated into data preprocessing workflows.
- Helps support exploratory data analysis and data quality checks.

## ⚠️ Limitations

- **Distribution Sensitivity:** The method works best when numerical data is approximately normally distributed.
- **Influence of Extreme Values:** Outliers can affect the mean and standard deviation, potentially influencing their own Z-Scores.
- **Skewed Data:** Highly skewed features may produce misleading results.
- **Threshold Dependency:** A threshold of ±3 may not be appropriate for every dataset.
- **Information Loss:** Removing observations can discard useful or genuine information.
- **Feature-Wise Analysis:** Individual Z-Scores do not necessarily identify multivariate outliers that are unusual only when features are considered together.
- **Small Samples:** Mean and standard deviation estimates can be unstable when very few observations are available.

## 🛠️ Alternative Outlier Treatment Techniques

Z-Score is one of several approaches to handling extreme observations.

| Technique | Basic Idea |
|---|---|
| Z-Score | Uses mean and standard deviation. |
| IQR Method | Uses the first and third quartiles. |
| Winsorization | Caps extreme values at selected limits. |
| Capping | Replaces values outside predefined boundaries. |
| Isolation Forest | Uses an anomaly-detection model to identify unusual observations. |

The appropriate method depends on the distribution, dataset size, feature characteristics, and objective of the analysis.

## 💡 Best Practices

1. Explore feature distributions before applying Z-Score treatment.
2. Check for missing values and data-entry errors.
3. Apply Z-Score calculations only to appropriate numerical features.
4. Investigate extreme observations instead of automatically deleting them.
5. Select thresholds based on the data and problem context.
6. Compare distributions before and after treatment.
7. Preserve the original dataset so that changes can be reviewed.
8. In predictive machine learning workflows, learn preprocessing rules using training data only and apply the fitted rules to validation and test data.
9. Evaluate whether outlier treatment actually improves downstream model performance.

## 🏁 Conclusion

Z-Score is a useful statistical method for identifying potential outliers in numerical datasets.

By measuring how many standard deviations an observation lies from its feature mean, it provides a straightforward way to flag unusually high or low values.

This project demonstrates the process of calculating Z-Scores, applying a threshold, identifying potential outliers, and examining the impact of treatment through visualization.

However, outlier detection should not be confused with automatic data cleaning. The decision to remove or modify an observation should always consider the distribution, domain knowledge, and impact on the machine learning task.

## 🔗 Repository

Explore the notebook and dataset:

**[Z-Score Treatment – GitHub Repository](https://github.com/mani787060/Z-Score-treatment)**

## 👨‍💻 Author

**Mani Ratan**

- GitHub: [@mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://www.linkedin.com/in/mani-ratan-159963289/)

---

If you find this project useful for learning statistical outlier detection and machine learning preprocessing, consider giving the repository a ⭐ star.
