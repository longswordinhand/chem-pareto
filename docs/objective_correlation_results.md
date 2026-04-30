# Objective Correlation Validation

## Correlation Matrices

### Pearson
```text
             AR_pIC50  AR_V7_pIC50     logBB  HalfLife_h  hERG_pIC50
AR_pIC50     1.000000     0.888709  0.093229    0.242201   -0.131461
AR_V7_pIC50  0.888709     1.000000  0.211732    0.438360   -0.173802
logBB        0.093229     0.211732  1.000000    0.222778    0.608450
HalfLife_h   0.242201     0.438360  0.222778    1.000000   -0.316710
hERG_pIC50  -0.131461    -0.173802  0.608450   -0.316710    1.000000
```

### Spearman
```text
             AR_pIC50  AR_V7_pIC50     logBB  HalfLife_h  hERG_pIC50
AR_pIC50     1.000000     0.882638 -0.044267    0.248225   -0.193963
AR_V7_pIC50  0.882638     1.000000  0.106312    0.397546   -0.279249
logBB       -0.044267     0.106312  1.000000   -0.103740    0.364502
HalfLife_h   0.248225     0.397546 -0.103740    1.000000   -0.519370
hERG_pIC50  -0.193963    -0.279249  0.364502   -0.519370    1.000000
```

![Correlation Heatmap](../figures/objective_correlation.png)

## Validation Status: **PASSED**
The proxy objectives demonstrate sufficient conflict (e.g. non-perfect correlations, and structural trade-offs between activity and ADMET profiles) to justify the use of MO-PPO for Pareto optimization.
