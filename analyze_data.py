import pandas as pd
import matplotlib.pyplot as plt
import os

# Ensure output directories exist
os.makedirs('figures', exist_ok=True)
os.makedirs('docs', exist_ok=True)

# Read the CSV file
df = pd.read_csv('data/ar_with_scaffolds.csv')

# Total number of compounds (excluding header)
total_compounds = len(df)
print(f'Total compounds: {total_compounds}')

# Unique scaffolds count
unique_scaffolds = df['murcko_scaffold'].nunique()
print(f'Unique scaffolds (k): {unique_scaffolds}')

# pIC50 distribution (using pchembl_value)
pIC50 = df['pchembl_value'].dropna()
print(f'pIC50 count: {len(pIC50)}')
print(f'pIC50 mean: {pIC50.mean():.2f}')
print(f'pIC50 std: {pIC50.std():.2f}')
print(f'pIC50 min: {pIC50.min():.2f}')
print(f'pIC50 max: {pIC50.max():.2f}')

# Generate activity distribution histogram
plt.figure(figsize=(8, 6))
plt.hist(pIC50, bins=30, edgecolor='black')
plt.xlabel('pIC50')
plt.ylabel('Frequency')
plt.title('Activity Distribution (pIC50)')
plt.grid(True, alpha=0.3)
plt.savefig('figures/activity_distribution.png', dpi=150)
plt.close()

# Scaffold frequency distribution
scaffold_counts = df['murcko_scaffold'].value_counts()
plt.figure(figsize=(10, 6))
# Plot top 20 scaffolds for clarity, or all if less
top_n = min(20, len(scaffold_counts))
scaffold_counts.head(top_n).plot(kind='bar')
plt.xlabel('Scaffold')
plt.ylabel('Frequency')
plt.title(f'Scaffold Frequency (Top {top_n})')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/scaffold_frequency.png', dpi=150)
plt.close()

# Write report to docs/data_report.md
report = f'''
# Data Analysis Report

## Dataset Overview
- **Total compounds**: {total_compounds}
- **Unique scaffolds (k)**: {unique_scaffolds}

## pIC50 Statistics
- **Count**: {len(pIC50)}
- **Mean**: {pIC50.mean():.2f}
- **Standard deviation**: {pIC50.std():.2f}
- **Minimum**: {pIC50.min():.2f}
- **Maximum**: {pIC50.max():.2f}

## Generated Figures
1. `figures/activity_distribution.png`: Histogram of pIC50 values showing activity distribution.
2. `figures/scaffold_frequency.png`: Bar chart of scaffold frequencies (top {top_n} scaffolds shown).

## Notes
- The pIC50 values are derived from the `pchembl_value` column.
- Scaffold analysis uses the `murcko_scaffold` column.
'''

with open('docs/data_report.md', 'w') as f:
    f.write(report)

print('Analysis complete. Report saved to docs/data_report.md')