

"""
Project: ISM2411 Capstone - Small-Business Loan Portfolio

Business Questions:
  1. Do loans with low credit scores default more often than loans with high credit scores?
  2. Do loans with high interest rates default more often than loans with low interest rates?
  3. Which region brings the bank more profit?
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns        
from pathlib import Path

# ===== 1. LOAD =====
DATA = Path(__file__).parent / "data"
CHARTS = Path(__file__).parent / "charts"
CHARTS.mkdir(exist_ok=True)              
df = pd.read_csv(DATA / "capstone_finance.csv")

# DATA QUALITY ISSUES (found before cleaning):
# 0. Column names have spaces/capitals -> I will: make them lowercase_with_underscores because they're easier to use in code
# 1. Industry typos/capitalization -> I will: standardize them because they are still real loans in that industry
# 2. Region blanks (128)           -> I will: fill with "Unknown" because they are still real loans
# 3. Employees = 9999              -> I will: blank out the employee count but keep the loan because 9999 is a placeholder
# 4. Loan Amount & Profit as text  -> I will: remove $ and commas and convert to numbers because we can't do math on text
# 5. Duplicate rows (40)           -> I will: drop them because each loan should only be counted once
# 6. Application Date blanks (30)  -> I will: keep the loans and convert the column to real dates because the loans are still valid
# 7. Credit Score blanks (91)      -> I will: leave blank because a made-up score could make a risky borrower look safe
# 8. Negative Profit values        -> I will: keep them because they are real losses on defaulted loans
# 9. Dates in 3 formats + impossible dates (00/00/0000, month 13) -> I will: read all formats and blank the impossible ones because the loans are still real

# ===== 2. CLEAN =====
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df = df.drop_duplicates()

for money_col in ["loan_amount", "profit"]:
    df[money_col] = pd.to_numeric(df[money_col].str.replace(r"[$,]", "", regex=True))

df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})

df["region"] = df["region"].fillna("Unknown")

df["employees"] = df["employees"].mask(df["employees"] == 9999)

df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
# Credit score blanks are left empty on purpose (no made-up scores)
# Negative profits are kept on purpose (real losses on defaulted loans)

# Confirm the cleaning worked (column types and blank counts)
df.info()

# ===== 3. DERIVED COLUMNS =====
# Flag defaulted loans (1 = defaulted, 0 = not) so we can calculate default rates
df["defaulted"] = (df["loan_status"] == "Default").astype(int)

# Group credit scores into standard bands so we can compare default rates by risk level
df["credit_band"] = pd.cut(df["credit_score"], bins=[0, 579, 669, 739, 850],
                           labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Very Good+ (740+)"])

# Group interest rates into ranges so we can compare default rates by rate level
df["rate_band"] = pd.cut(df["interest_rate"], bins=[0, 8, 10, 12, 14, 100], right=False,
                         labels=["Under 8%", "8-10%", "10-12%", "12-14%", "14%+"])

# ===== 4. DESCRIPTIVE SUMMARY =====
# Overall portfolio numbers to give context before answering the business questions
print("Total loans:", len(df))
print("Total amount lent: $", round(df["loan_amount"].sum(), 2))
print("Total profit: $", round(df["profit"].sum(), 2))
print("Overall default rate (%):", round(df["defaulted"].mean() * 100, 1))
print(df["loan_status"].value_counts())

# ===== 5. BUSINESS QUESTION 1 =====
# Q1: Do loans with low credit scores default more often than loans with high credit scores?
# Default rate (%) for each credit band; loans with no credit score are left out automatically
q1_default_rate = df.groupby("credit_band", observed=True)["defaulted"].mean() * 100
print(q1_default_rate.round(1))


# Bar chart: default rate by credit band
fig, ax = plt.subplots(figsize=(8,5))
bars = ax.bar(q1_default_rate.index.astype(str), q1_default_rate.values, color="steelblue")
ax.bar_label(bars, fmt="%.1f%%")
ax.set_title("Default Rate by Credit Score Band")
ax.set_xlabel("Credit Score Band")
ax.set_ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig(CHARTS / "q1_default_by_credit_band.png", dpi=150)
plt.show()
# Interpretation: Poor credit loans (<580) default at 26.9% compared to only 3.4% for Very Good+ (740+), 
# so mostly you find the most loans defaulting at a poor credit score in comparison to a very good credit score that rarely default.
#So the business should prioritize customers with higher credit scores with the lower default rate,  poor credit scores have a 1 in 4 chance of defaulting

# ===== 6. BUSINESS QUESTION 2 =====
# Q2: Do loans with high interest rates default more often than loans with low interest rates?
# Default rate (%) for each interest rate range
q2_default_rate = df.groupby("rate_band", observed=True)["defaulted"].mean() * 100
print(q2_default_rate.round(1))

# Bar chart: default rate by interest rate range
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(q2_default_rate.index.astype(str), q2_default_rate.values, color="darkorange")
ax.bar_label(bars, fmt="%.1f%%")
ax.set_title("Default Rate by Interest Rate Range")
ax.set_xlabel("Interest Rate Range")
ax.set_ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig(CHARTS / "q2_default_by_interest_rate.png", dpi=150)
plt.show()
# Interpretation: Loans at lower rate default at 3.3% compared to 32.6% for higher rates, so typically 
# the lower interest rate at under 8% get paid off at better rates than interest rates that are at a higher at 14%+.
# So the bank should address this trend by focusing on interest rate under 14% to maximize profits and reduce defaults.

# ===== 7. BUSINESS QUESTION 3 =====
# Q3: Which region brings the bank the most profit?
# Total profit ($) for each region, including "Unknown" so no loans are left out
q3_profit_by_region = df.groupby("region")["profit"].sum().sort_values(ascending=False)
print(q3_profit_by_region.round(2))

# Lollipop chart: total profit by region (green = profit, red = loss)
dot_colors = ["seagreen" if value >= 0 else "firebrick" for value in q3_profit_by_region.values]
fig, ax = plt.subplots(figsize=(9, 5))
ax.hlines(y=q3_profit_by_region.index, xmin=0, xmax=q3_profit_by_region.values, color=dot_colors, linewidth=3)
ax.scatter(q3_profit_by_region.values, q3_profit_by_region.index, color=dot_colors, s=150, zorder=3)
for region, value in q3_profit_by_region.items():
    ax.text(value, region, f"   ${value:,.0f}   ", va="center", ha="left" if value >= 0 else "right")
ax.axvline(0, color="black", linewidth=0.8)
ax.xaxis.set_major_formatter("${x:,.0f}")
ax.margins(x=0.25)
ax.set_title("Total Profit by Region")
ax.set_xlabel("Total Profit ($)")
ax.set_ylabel("Region")
plt.tight_layout()
plt.savefig(CHARTS / "q3_profit_by_region.png", dpi=150)
plt.show()

# Interpretation: Tampa Bay earned the most at $322,082, while Central FLorida lost the most at -$710,412.
# So the bank should focus on minimizing their losses having Central and South Florida losing over half a million in the regions,
# they should reduce the amount of loans that are given out to those regions or lower the interest rates.

# ===== 8. SAVE CLEAN DATA =====
# Save the cleaned data so the analysis can be rerun without redoing the cleaning
df.to_csv(DATA / "clean_data.csv", index=False)