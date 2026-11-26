# Between- vs within-recording readout (linear ridge, 40 held-out subjects)

R2_between: which recording of an action was faster on average. R2_within: speed changes inside one recording (baseline = no fluctuation). share_between: fraction of the template's within-class error that is between recordings.

## MM (share_between = 0.673)

| condition | layer | R2_wc | R2_between [95% CI] | R2_within [95% CI] |
|---|---|---|---|---|
| simple | h | 0.071 | 0.098 [0.034, 0.160] | 0.018 [0.003, 0.032] |
| random | h | 0.113 | 0.155 [0.097, 0.213] | 0.026 [0.008, 0.045] |
| ce | h | 0.103 | 0.169 [0.123, 0.214] | -0.034 [-0.053, -0.017] |
| supcon | h | 0.139 | 0.218 [0.160, 0.271] | -0.023 [-0.049, 0.000] |
| supcon | z | 0.047 | 0.083 [0.061, 0.104] | -0.028 [-0.041, -0.016] |

| contrast | ΔR2_wc | of which between-recording | of which within-recording | ΔR2_within [95% CI] |
|---|---|---|---|---|
| supcon·h − ce·h | +0.036 | +0.033 | +0.003 | +0.011 [-0.001, +0.022] |
| supcon·z − supcon·h | -0.092 | -0.091 | -0.001 | -0.004 [-0.024, +0.015] |
| ce·h − random·h | -0.010 | +0.009 | -0.020 | -0.060 [-0.075, -0.047] |

## CSI (share_between = 0.673)

| condition | layer | R2_wc | R2_between [95% CI] | R2_within [95% CI] |
|---|---|---|---|---|
| simple | h | 0.002 | 0.009 [-0.021, 0.043] | -0.012 [-0.016, -0.009] |
| random | h | -0.006 | 0.004 [-0.012, 0.023] | -0.027 [-0.032, -0.023] |
| ce | h | 0.004 | 0.015 [-0.006, 0.040] | -0.018 [-0.022, -0.014] |
| supcon | h | -0.005 | 0.001 [-0.018, 0.025] | -0.020 [-0.023, -0.016] |
| supcon | z | 0.001 | 0.002 [-0.002, 0.007] | -0.000 [-0.001, 0.000] |

| contrast | ΔR2_wc | of which between-recording | of which within-recording | ΔR2_within [95% CI] |
|---|---|---|---|---|
| supcon·h − ce·h | -0.010 | -0.009 | -0.001 | -0.002 [-0.004, +0.001] |
| supcon·z − supcon·h | +0.007 | +0.000 | +0.006 | +0.019 [+0.016, +0.023] |
| ce·h − random·h | +0.010 | +0.007 | +0.003 | +0.009 [+0.006, +0.013] |

# Dedicated within-recording probe (target and features centred per recording; linear ridge)

## MM

| condition | layer | R2_within_probe [95% CI] |
|---|---|---|
| simple | h | 0.062 [0.045, 0.081] |
| random | h | 0.062 [0.042, 0.082] |
| ce | h | 0.063 [0.043, 0.082] |
| supcon | h | 0.083 [0.060, 0.107] |
| supcon | z | 0.018 [0.007, 0.028] |

| contrast | ΔR2_within_probe [95% CI] |
|---|---|
| supcon·h − ce·h | +0.021 [+0.015, +0.027] |
| supcon·z − supcon·h | -0.065 [-0.084, -0.048] |
| ce·h − random·h | +0.001 [-0.010, +0.010] |
| random·h − simple·h | -0.001 [-0.011, +0.010] |

## CSI

| condition | layer | R2_within_probe [95% CI] |
|---|---|---|
| simple | h | 0.002 [0.000, 0.003] |
| random | h | -0.001 [-0.002, -0.000] |
| ce | h | 0.000 [-0.001, 0.002] |
| supcon | h | -0.001 [-0.002, 0.001] |
| supcon | z | -0.001 [-0.001, -0.000] |

| contrast | ΔR2_within_probe [95% CI] |
|---|---|
| supcon·h − ce·h | -0.001 [-0.002, +0.001] |
| supcon·z − supcon·h | -0.000 [-0.002, +0.001] |
| ce·h − random·h | +0.001 [-0.000, +0.003] |
| random·h − simple·h | -0.002 [-0.004, -0.001] |
