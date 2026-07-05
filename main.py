
import tkinter
from tkinter import filedialog
from tinydb import TinyDB, Query
import hashlib  
# GUI
from tkinter import messagebox, Text, END, Label, Scrollbar
from tkinter import filedialog
import tkinter as tk
# GUI Image Background
from PIL import Image, ImageTk
from tkinter import messagebox, filedialog
# Core
# Core libraries
import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing & splitting
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Regressors
from sklearn.linear_model import (
    PoissonRegressor, HuberRegressor, TweedieRegressor, Ridge, RidgeCV
)
from sklearn.ensemble import StackingRegressor
import lightgbm as lgb

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


main = tkinter.Tk()
main.configure(bg='#f0f8ff')  # Light background
main.title("IndiGo Flight Cancellation") 
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()

# Set window size to full screen
main.geometry(f"{screen_width}x{screen_height}")

global dataset, X, y
global X_train, X_test, y_train, y_test

MODEL_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def uploadDataset():
    global filename
    global dataset

    filename = filedialog.askopenfilename(initialdir="Dataset")

    if filename:
        text.delete('1.0', END)
        text.insert(END, filename + ' Loaded\n')

        dataset = pd.read_csv(filename)

        text.insert(END, str(dataset) + "\n\n")
    else:
        text.delete('1.0', END)
        text.insert(END, "No file selected.\n")


MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def preprocess_data(df, is_train=True):
    global X, y
    text.delete('1.0', END)
    text.insert(END, "Starting data preprocessing...")
    df = df.copy()

    # -----------------------------
    # Time Feature Engineering
    # -----------------------------
    text.insert(END, "Extracting departure and arrival hours...")
    df['dep_hour'] = pd.to_datetime(df['scheduled_departure_time'], format='%H:%M').dt.hour
    df['arr_hour'] = pd.to_datetime(df['scheduled_arrival_time'], format='%H:%M').dt.hour

    df.drop(columns=['scheduled_departure_time', 'scheduled_arrival_time'], inplace=True)
    text.insert(END, "Dropped original time columns.")

    # -----------------------------
    # Encode Categorical Features
    # -----------------------------
    categorical_cols = [
        'origin_city', 'origin_airport_code',
        'destination_city', 'destination_airport_code',
        'cancellation_reason', 'route_type', 'refund_status'
    ]
    
    text.insert(END, "Encoding categorical features...")
    for col in categorical_cols:
        encoder_path = os.path.join(MODEL_DIR, f"{col}_encoder.pkl")

        if is_train:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            joblib.dump(le, encoder_path)
            text.insert(END, f" - {col} encoded and saved to {encoder_path}")
        else:
            le = joblib.load(encoder_path)
            df[col] = le.transform(df[col].astype(str))
            text.insert(END, f" - {col} loaded from {encoder_path} and transformed")

    # -----------------------------
    # Feature / Target Separation
    # -----------------------------
    if 'estimated_passengers_affected' in df.columns:
        X = df.drop(columns=['estimated_passengers_affected'])
        y = df['estimated_passengers_affected']
        text.insert(END, "Target column 'estimated_passengers_affected' separated from features.")
    else:
        X = df.copy()
        y = None
        text.insert(END, "No target column found. Returning features only.")

    
        # -----------------------------
    # Standard Scaling
    # -----------------------------
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
    scaler_path = os.path.join(MODEL_DIR, 'standard_scaler.pkl')

    text.insert(END, "Scaling numeric features...\n")

    if is_train:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        joblib.dump(scaler, scaler_path)

        # Save feature order
        joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "feature_columns.pkl"))

    else:
        scaler = joblib.load(scaler_path)

        # Load training feature order
        feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))

        # Add missing columns
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0

        # Arrange exact order
        X = X[feature_columns]

        numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
        X[numeric_cols] = scaler.transform(X[numeric_cols])

    text.insert(END, "Data preprocessing completed.\n")
    return X, y
   
def perform_eda(df):
    global X, y
    text.delete('1.0', END)
    global dataset

    text.insert(END, "Starting EDA...\n")
    text.see(END)

    plt.figure(figsize=(18, 12))

    # -----------------------------
    # Plot 1: Target Distribution
    # -----------------------------
    plt.subplot(2, 3, 1)
    sns.histplot(df['estimated_passengers_affected'], kde=True)
    plt.title('Distribution of Estimated Passengers Affected')

    # -----------------------------
    # Plot 2: Route Type vs Passengers Affected
    # -----------------------------
    plt.subplot(2, 3, 2)
    sns.boxplot(
        x='route_type',
        y='estimated_passengers_affected',
        data=df
    )
    plt.title('Route Type vs Passengers Affected')

    # -----------------------------
    # Plot 3: Cancellation Reason vs Passengers
    # -----------------------------
    plt.subplot(2, 3, 3)
    sns.boxplot(
        x='cancellation_reason',
        y='estimated_passengers_affected',
        data=df
    )
    plt.xticks(rotation=30)
    plt.title('Cancellation Reason vs Passengers Affected')

    # -----------------------------
    # Plot 4: Refund Status Distribution
    # -----------------------------
    plt.subplot(2, 3, 4)
    sns.countplot(
        x='refund_status',
        data=df
    )
    plt.title('Refund Status Distribution')

    # -----------------------------
    # Plot 5: Day of Month vs Passengers
    # -----------------------------
    plt.subplot(2, 3, 5)
    sns.scatterplot(
        x='day',
        y='estimated_passengers_affected',
        hue='route_type',
        data=df
    )
    plt.title('Day vs Passengers Affected')

    # -----------------------------
    # Plot 6: Weekday vs Passengers
    # -----------------------------
    plt.subplot(2, 3, 6)
    sns.boxplot(
        x='weekday',
        y='estimated_passengers_affected',
        data=df
    )
    plt.title('Weekday vs Passengers Affected')

    plt.tight_layout()
    plt.savefig('eda_plots.png')
    text.insert(END, "EDA plots saved as 'eda_plots.png'\n")
    text.see(END)

    plt.show()

    text.insert(END, "EDA completed successfully.\n\n")
    text.see(END)



def split_train_test(X, y, test_size=0.2, random_state=42):
    global X_train, X_test, y_train, y_test
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    text.insert(END, f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    text.insert(END, f"y_train: {y_train.shape}, y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test

regression_metrics_df = pd.DataFrame(columns=['Algorithm', 'MAE', 'MSE', 'RMSE', 'R2'])

def Calculate_Regression_Metrics(algorithm, y_pred, y_test):
    
    global regression_metrics_df 

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    regression_metrics_df.loc[len(regression_metrics_df)] = [algorithm, mae, mse, rmse, r2]

    text.insert(END, f"{algorithm} Mean Absolute Error (MAE): {mae:.4f}\n")
    text.insert(END, f"{algorithm} Mean Squared Error (MSE): {mse:.4f}\n")
    text.insert(END, f"{algorithm} Root Mean Squared Error (RMSE): {rmse:.4f}\n")
    text.insert(END, f"{algorithm} R² Score: {r2:.4f}\n\n")
    text.see(END)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Resume Score")
    plt.ylabel("Predicted Resume Score")
    plt.title(f"{algorithm} - Actual vs Predicted")
    plt.grid(True)
    plt.tight_layout()

    # Save plot
    plt.savefig(f"results/{algorithm.replace(' ', '_')}_actual_vs_predicted.png")
    text.insert(END, f"{algorithm} Actual vs Predicted plot saved.\n\n")
    text.see(END)
    plt.show()


def train_poisson_regressor(X_train, y_train, X_test, y_test):
    text.delete('1.0', END)
    model_path = os.path.join(MODEL_DIR, 'poisson_regressor.pkl')

    if os.path.exists(model_path):
        print("Loading Poisson Regressor...")
        model = joblib.load(model_path)
    else:
        print("Training Poisson Regressor...")
        # Poisson Regressor expects non-negative target values
        model = PoissonRegressor(alpha=1.0, max_iter=300)
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate
    Calculate_Regression_Metrics("Poisson Regressor", y_pred, y_test)

    return model



def train_lightgbm_regressor(X_train, y_train, X_test, y_test):
    text.delete('1.0', END)
    model_path = os.path.join(MODEL_DIR, 'lightgbm_regressor.pkl')

    if os.path.exists(model_path):
        print("Loading LightGBM Regressor...")
        model = joblib.load(model_path)
    else:
        print("Training LightGBM Regressor...")
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42
        )
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate
    Calculate_Regression_Metrics("LightGBM Regressor", y_pred, y_test)

    return model


def train_ridge_regressor(X_train, y_train, X_test, y_test, alpha=1.0):
    text.delete('1.0', END)
    model_path = os.path.join(MODEL_DIR, f'ridge_regressor_alpha.pkl')

    if os.path.exists(model_path):
        print("Loading Ridge Regressor...")
        model = joblib.load(model_path)
    else:
        print("Training Ridge Regressor...")
        model = Ridge(alpha=alpha, random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate
    Calculate_Regression_Metrics(f"Ridge Regressor", y_pred, y_test)

    return model


def train_stacking_regressor(X_train, y_train, X_test, y_test):
    text.delete('1.0', END)
    model_path = os.path.join(MODEL_DIR, 'stacking_regressor.pkl')

    if os.path.exists(model_path):
        print("Loading Stacking Regressor...")
        model = joblib.load(model_path)
    else:
        print("Training Stacking Regressor...")

        # Base learners
        base_learners = [
            ('huber', HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=100)),
            ('tweedie', TweedieRegressor(power=1.0, alpha=0.0, max_iter=1000)),
        ]

        # Final estimator
        final_estimator = RidgeCV()

        # Stacking Regressor
        model = StackingRegressor(estimators=base_learners, final_estimator=final_estimator, cv=5)
        model.fit(X_train, y_train)

        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate
    Calculate_Regression_Metrics("Stacking Regressor(Huber and Tweedie)", y_pred, y_test)

    return model



def plot_regression_model_performance_tkinter():
    if regression_metrics_df.empty:
        messagebox.showerror("Error", "No regression results available. Train models first.")
        return

    text.delete('1.0', END)
    text.insert(END, "Plotting Regression Model Performance Comparison (Higher = Better)...\n")
    text.see(END)

    # Copy dataframe to avoid modifying original
    df_plot = regression_metrics_df.copy()

    # Convert error metrics so that higher is better
    df_plot['MAE'] = 1 / df_plot['MAE']
    df_plot['RMSE'] = 1 / df_plot['RMSE']

    sns.set(style="whitegrid")
    plt.figure(figsize=(14, 7))

    df_melt = df_plot.melt(
        id_vars='Algorithm',
        value_vars=['MAE', 'RMSE', 'R2'],
        var_name='Metric',
        value_name='Score'
    )

    ax = sns.barplot(
        x='Algorithm',
        y='Score',
        hue='Metric',
        data=df_melt
    )

    plt.xticks(rotation=45, ha='right')
    plt.title("Regression Model Performance Comparison (Higher = Better)")
    plt.ylabel("Score")

    # Dynamic limits
    plt.ylim(0, df_melt['Score'].max() * 1.15)

    # Annotate bars
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{height:.3f}",
            (p.get_x() + p.get_width() / 2., height),
            ha='center',
            va='bottom',
            fontsize=9,
            xytext=(0, 3),
            textcoords='offset points'
        )

    plt.legend(title="Metric")
    plt.tight_layout()

    save_path = "results/regression_model_performance_comparison.png"
    plt.savefig(save_path)
    plt.show()

    text.insert(END, f"Plot saved as '{save_path}'\n\n")
    text.see(END)



def upload_testdata():
    text.delete('1.0', END)
    global testdata

    filename = filedialog.askopenfilename(
        initialdir="Dataset",
        title="Select Test CSV",
        filetypes=[("CSV files", "*.csv")]
    )

    if filename:
        testdata = pd.read_csv(filename)
        text.delete('1.0', END)

        text.insert(END, f"Test dataset loaded from {filename}\n")
        text.insert(END, f"Records: {testdata.shape[0]}, Columns: {testdata.shape[1]}\n\n")
        text.insert(END, str(testdata) + "\n\n")
        text.see(END)
    else:
        text.insert(END, "No file selected.\n\n")
        text.see(END)
    

def predict_testdata():
    text.delete('1.0', END)
    global testdata, X_testdata, model, pred

    if 'testdata' not in globals() or testdata is None:
        text.insert(END, "Please upload test data first!\n\n")
        text.see(END)
        return

    text.insert(END, "Starting test data preprocessing...\n")
    text.see(END)

    X_testdata, _ = preprocess_data(testdata, is_train=False)

    model_path = os.path.join(MODEL_DIR, 'stacking_regressor.pkl')

    if not os.path.exists(model_path):
        text.insert(END, "Error: Stacking model not found.\n\n")
        text.see(END)
        return

    model = joblib.load(model_path)

    pred = model.predict(X_testdata)
    pred = np.clip(pred, 0, None)

    testdata["predicted_passengers_affected"] = pred

    text.delete('1.0', END)
    text.insert(END, "Prediction Results:\n\n")

    for idx, val in enumerate(pred[:10], start=1):
        text.insert(END, f"Row {idx}: {round(val)} passengers affected\n")

    output_path = os.path.join(RESULTS_DIR, "prediction_output.csv")
    testdata.to_csv(output_path, index=False)

    text.insert(END, f"\n\nSaved to: {output_path}")
    text.see(END)


# Set Background Image
def setBackground():
    global bg_photo
    image_path = r"BG_image\background.jpg" # Update with correct image path
    bg_image = Image.open(image_path)
    bg_image = bg_image.resize((screen_width, screen_height), Image.LANCZOS)
    #bg_image = bg_image.resize((900, 600), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = Label(main, image=bg_photo)
    bg_label.place(relwidth=1, relheight=1)

setBackground()


db = TinyDB("users_db.json")
users_table = db.table("users")


def signup(role):
    def register_user():
        username = username_entry.get()
        password = password_entry.get()

        if username and password:
            # Optional: hash password
            hashed_password = hashlib.sha256(password.encode()).hexdigest()

            # Check if username already exists
            User = Query()
            if users_table.search((User.username == username) & (User.role == role)):
                messagebox.showerror("Error", f"{role} with this username already exists!")
                return

            # Insert new user
            users_table.insert({
                "username": username,
                "password": hashed_password,
                "role": role
            })

            messagebox.showinfo("Success", f"{role} Signup Successful!")
            signup_window.destroy()
        else:
            messagebox.showerror("Error", "Please enter all fields!")

    signup_window = tk.Toplevel(main)
    signup_window.geometry("400x300")
    signup_window.title(f"{role} Signup")

    Label(signup_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(signup_window)
    username_entry.pack(pady=5)

    Label(signup_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(signup_window, show="*")
    password_entry.pack(pady=5)

    tk.Button(signup_window, text="Signup", command=register_user).pack(pady=10)


def login(role):
    def verify_user():
        username = username_entry.get()
        password = password_entry.get()

        if username and password:
            hashed_password = hashlib.sha256(password.encode()).hexdigest()

            User = Query()
            result = users_table.search(
                (User.username == username) &
                (User.password == hashed_password) &
                (User.role == role)
            )

            if result:
                messagebox.showinfo("Success", f"{role} Login Successful!")
                login_window.destroy()
                if role == "Admin":
                    show_admin_buttons()
                elif role == "User":
                    show_user_buttons()
            else:
                messagebox.showerror("Error", "Invalid Credentials!")
        else:
            messagebox.showerror("Error", "Please enter all fields!")

    login_window = tk.Toplevel(main)
    login_window.geometry("400x300")
    login_window.title(f"{role} Login")

    Label(login_window, text="Username").pack(pady=5)
    username_entry = tk.Entry(login_window)
    username_entry.pack(pady=5)

    Label(login_window, text="Password").pack(pady=5)
    password_entry = tk.Entry(login_window, show="*")
    password_entry.pack(pady=5)

    tk.Button(login_window, text="Login", command=verify_user).pack(pady=10)



# Clear buttons function
def clear_buttons():
    for widget in main.place_slaves():
        if isinstance(widget, tkinter.Button):
            widget.destroy()

# -----------------------------
# Admin Button Functions
# -----------------------------

def show_admin_buttons():
    font1 = ('times', 13, 'bold')
    clear_buttons()

    tk.Button(main, text="Upload Dataset", 
              command=uploadDataset, 
              font=font1, bg='#F3E8FF', fg='black').place(x=80, y=150)

    tk.Button(main, text="Preprocess Dataset", 
              command=lambda: preprocess_data(dataset), 
              font=font1, bg='#F3E8FF', fg='black').place(x=300, y=150)

    tk.Button(main, text="Show EDA Image", 
              command=lambda: perform_eda(dataset), 
              font=font1, bg='#F3E8FF', fg='black').place(x=550, y=150)

    tk.Button(main, text="Train-Test-Split", 
              command=lambda: split_train_test(X, y), 
              font=font1, bg='#F3E8FF', fg='black').place(x=750, y=150)

    tk.Button(main, text="Poisson Regressor", 
              command=lambda: train_poisson_regressor(X_train, y_train, X_test, y_test),
              font=font1, bg='#F3E8FF', fg='black').place(x=100, y=220)

    tk.Button(main, text="LightGBM Regressor", 
              command=lambda: train_lightgbm_regressor(X_train, y_train, X_test, y_test),
              font=font1, bg='#F3E8FF', fg='black').place(x=300, y=220)

    tk.Button(main, text="Ridge Regressor", 
              command=lambda: train_ridge_regressor(X_train, y_train, X_test, y_test),
              font=font1, bg='#F3E8FF', fg='black').place(x=550, y=220)

    tk.Button(main, text="Stacking Regressor", 
              command=lambda: train_stacking_regressor(X_train, y_train, X_test, y_test),
              font=font1, bg='#F3E8FF', fg='black').place(x=750, y=220)

    tk.Button(main, text="Regression Model Comparison",
              command=plot_regression_model_performance_tkinter,
              font=font1, bg='#F3E8FF', fg='black').place(x=1000, y=220)

    tk.Button(main, text="Logout", 
              command=show_login_screen, 
              font=font1, bg="red").place(x=1400, y=600)


# -----------------------------
# User Button Functions
# -----------------------------
def show_user_buttons():
    font1 = ('times', 13, 'bold')
    clear_buttons()

    tk.Button(main, text="Upload Test Data", 
              command=upload_testdata,  
              font=font1, bg='#ECFDF3', fg='black').place(x=300, y=200)

    tk.Button(main, text="Predict Passengers Affected", 
              command=predict_testdata, 
              font=font1, bg='#ECFDF3', fg='black').place(x=550, y=200)

    tk.Button(main, text="Regression Model Comparison",
              command=plot_regression_model_performance_tkinter,
              font=font1, bg='#ECFDF3', fg='black').place(x=900, y=200)

    tk.Button(main, text="Exit", 
              command=close, 
              font=font1, bg='#ECFDF3', fg='black').place(x=1300, y=200)

    tk.Button(main, text="Logout", 
              command=show_login_screen, 
              font=font1, bg="red").place(x=1400, y=600)



def show_login_screen():
    clear_buttons()
    font1 = ('times', 14, 'bold')

    tk.Button(main, text="Admin Signup", command=lambda: signup("Admin"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=100, y=100)
    tk.Button(main, text="User Signup", command=lambda: signup("User"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=400, y=100)
    tk.Button(main, text="Admin Login", command=lambda: login("Admin"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=700, y=100)
    tk.Button(main, text="User Login", command=lambda: login("User"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=1000, y=100)

def close():
    main.destroy()


font = ('times', 16, 'bold')
title = Label(
    main,
    text="Passenger Impact Forecasting for Airline Cancellations using Operational and Route Analytics",
    bg='#9A3412', 
    fg='white',
    font=font,
    height=3,
    width=120
)
title.pack(pady=10)


                     
font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=100)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=500,y=420)
text.config(font=font1) 


# Admin and User Buttons
font1 = ('times', 14, 'bold')


tk.Button(main, text="Admin Signup", command=lambda: signup("Admin"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=100, y=100)

tk.Button(main, text="User Signup", command=lambda: signup("User"), font=font1, width=20, height=1, bg='#F3E8FF').place(x=400, y=100)


admin_button = tk.Button(main, text="Admin Login", command=lambda: login("Admin"), font=font1, width=20, height=1, bg='#F3E8FF')
admin_button.place(x=700, y=100)

user_button = tk.Button(main, text="User Login", command=lambda: login("User"), font=font1, width=20, height=1, bg='#F3E8FF')
user_button.place(x=1000, y=100)

main.mainloop()
