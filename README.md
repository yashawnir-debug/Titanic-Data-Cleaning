# Titanic Data Cleaning and Preprocessing

## Project Overview
This project focuses on cleaning and preprocessing the Titanic dataset using Python.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Tasks
1. Loaded and explored the Titanic dataset.
2. Identified missing values.
3. Filled missing Age and Fare values using median.
4. Filled missing Embarked values using mode.
5. Removed the Cabin column because it contained many missing values.
6. Applied Label Encoding to the Sex column.
7. Applied One-Hot Encoding to the Embarked column.
8. Visualized passenger age distribution.
9. Saved the cleaned dataset as a CSV file.

## Final Results
- Original dataset: 891 rows and 12 columns.
- Cleaned dataset: 891 rows and 13 columns.
- Missing values after cleaning: 0.

## Output Files
- `titanic_cleaned.csv`
- `age_distribution.png`

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python titanic_cleaning.py
```

## Conclusion
The Titanic dataset was successfully cleaned and preprocessed. The cleaned dataset is ready for further data analysis and machine learning tasks.
