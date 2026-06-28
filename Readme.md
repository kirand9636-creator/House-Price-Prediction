
# # 🏠 House Price Prediction using Linear Regression

## 📌 Project Overview

This project uses **Linear Regression**, a supervised machine learning algorithm, to predict house prices based on important house features such as:

- Living Area (GrLivArea)
- Number of Bedrooms
- Number of Bathrooms
- Neighborhood (Location)

The model is trained using the **House Prices: Advanced Regression Techniques** dataset from Kaggle.

---

## 🎯 Project Objective

The objective of this project is to develop a machine learning model that predicts the selling price of a house based on its features.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Pickle

---

## 📂 Dataset

**Dataset Name:**
House Prices: Advanced Regression Techniques

**Source:**
Kaggle

The dataset contains information about houses, including:

- Living Area
- Bedrooms
- Bathrooms
- Neighborhood
- Sale Price
- And many other house features

---

## 📁 Project Structure

```
House_Price_Prediction/
│
├── train.csv
├── house_price.py
├── house_price_model.pkl
├── README.md
```

---

## 📦 Required Libraries

Install the required libraries using:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## ▶️ How to Run

1. Download the dataset from Kaggle.
2. Place `train.csv` in the project folder.
3. Open the project in VS Code.
4. Install the required libraries.
5. Run:

```bash
python house_price.py
```

6. Enter the following details when prompted:
   - Living Area
   - Number of Bedrooms
   - Number of Bathrooms
   - Neighborhood

The program will predict the estimated house price.

---

## ⚙️ Machine Learning Workflow

1. Import libraries
2. Load dataset
3. Select useful features
4. Handle missing values
5. Encode categorical data (Neighborhood)
6. Split dataset into training and testing sets
7. Train the Linear Regression model
8. Predict house prices
9. Evaluate model performance
10. Visualize results
11. Save the trained model

---

## 📊 Evaluation Metrics

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

These metrics help measure the prediction accuracy of the model.

---

## 📈 Visualization

The project displays an **Actual vs Predicted House Prices** scatter plot with a reference line to visualize the model's performance.

---

## 💾 Model Saving

The trained model is saved as:

```
house_price_model.pkl
```

This model can be loaded later without retraining.

---

## 🚀 Future Improvements

- Use more house features for better accuracy.
- Compare Linear Regression with other regression models.
- Build a web application using Flask or Streamlit.
- Deploy the model online.

---

## 👨‍💻 Author

**Kiran Dewasi**

