# Task 6: Customer Segmentation using K-Means Clustering
**Intern:** Leena Chekuri  
**Organization:** Synent Technologies – Data Science Internship  
**Repository:** `synent-task6-customersegmentation-leenachekuri`

---

## 📌 Problem Statement
A retail store wants to understand its customers better to improve marketing strategies. This project segments **1,000 store customers** into distinct groups based on their Annual Income and Spending Score using K-Means Clustering, enabling targeted marketing campaigns.

---

## 📊 Dataset Details
- **Name:** Mall Customer Segmentation Dataset
- **Source:** [Kaggle – Mall Customer Segmentation Dataset](https://www.kaggle.com/datasets/hosseinbadrnezhad/mall-customer-segmentation-dataset)
- **File:** `store_customers.csv`
- **Columns:** CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
- **Rows:** 1,000 customers
- **Gender format:** M / F
- **Missing values:** Small number of missing Age, Income, and Spending Score values (handled in preprocessing)

---

## 🔍 Approach

### 1. Data Preprocessing
- Checked for missing values (Age, Annual Income, Spending Score, Gender)
- Dropped rows missing Income or Spending Score (required for clustering)
- Filled missing Age with median; missing Gender with `'Unknown'`
- Encoded Gender (M/Male=0, F/Female=1)
- Standardized features using StandardScaler

### 2. Optimal Cluster Selection (Elbow Method)
- Ran K-Means for K = 1 to 10
- Plotted WCSS (Within Cluster Sum of Squares)
- Identified elbow point as optimal K

### 3. K-Means Clustering
- Applied K-Means with optimal K on **Annual Income** and **Spending Score**
- Used `k-means++` initialization for better convergence
- Assigned cluster labels to all customers

### 4. Cluster Analysis
- Computed average Income, Spending Score, and Age per cluster
- Labeled segments using dataset medians (Income ~49k, Spending Score ~47)
- Interpreted each cluster's business meaning

---

## 📈 Key Insights
- **990 customers** used after cleaning (10 rows dropped due to missing Income/Score)
- **Optimal K = 4** clusters identified via Elbow Method
- **Saver segment:** High income (~78k–105k), low spending (e.g. Cluster 2: avg score 6.5)
- **Impulsive segment:** Lower income (~30k–45k), higher spending (avg score 47–63)
- Largest cluster: 342 customers | Smallest: 152 customers
- Income range: $15k–$144k | Spending score: 1–92 | Age: 18–80 years

---

## 🛠️ Tools & Libraries
- Python 3.x
- Pandas, NumPy
- Matplotlib
- Scikit-learn (KMeans, StandardScaler)

---

## ▶️ How to Run

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Run the script (from any directory)
python task6_customer_segmentation.py
```

**Outputs Generated:**
- `outputs/customers_segmented.csv` – Dataset with cluster labels
- `outputs/task6_visualizations.png` – 5-chart clustering visualization

---

## 📁 Project Structure
```
synent-task6-customersegmentation-leenachekuri/
│
├── task6_customer_segmentation.py  # Main Python script
├── store_customers.csv             # Dataset (1000 customers)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
└── outputs/
    ├── customers_segmented.csv     # Segmented dataset
    └── task6_visualizations.png    # Cluster charts
```
Thank You
