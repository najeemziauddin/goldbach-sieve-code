# Code archive: "An odd symmetry and second-moment bounds for fixed-sum modular sieves of Goldbach type"

Python 3 with NumPy only. Keep the folder together: `general_sets_with3_discrepancy.py`,
`verify_add_prime.py` and `z23_discrepancy.py` import helpers from sibling scripts.
Each `<script>_output.txt` is the recorded output of the command in the table below.

## Versions
Outputs marked "re-run" below were reproduced on 22 December 2026 with Python 3.13.18 and
NumPy 2.5.3 (Linux, x86-64) and matched the recorded outputs exactly. The two large runs
(`z23_discrepancy.py`, `large_variance_ratio.py`) were not re-run on that date; they need
several gigabytes of memory and long run times.

## Scripts, commands and verification levels

| Paper item | Command | Verification level | Re-run 22 Dec 2026 |
|---|---|---|---|
| Table 3, z <= 19 | `python3 exact_discrepancy.py 19 half` | exact integer arithmetic (full range, with odd-symmetry check, for z <= 17) | yes, identical |
| Table 3, z = 23 | `python3 z23_discrepancy.py` | double-precision FFT + exact spot checks (numerical, not certified) | no |
| Table 4 | `python3 general_sets_discrepancy.py`; `python3 general_sets_with3_discrepancy.py` | double-precision FFT, finite search | yes, identical |
| Table 5 and the L >= 2 maxima | `python3 exact_variance_ratio.py` | exact, exhaustive for z <= 13; z = 17 sampled | yes, identical values |
| Section 5, z = 19, 23 samples | `python3 large_variance_ratio.py` | double precision, samples in n | no |
| Remark 5.3 (non-primorial moduli) | `python3 verify_general_moduli.py 5 7 11 13 35 77 143 385 1001 2431 3315` | double precision; prints (max Q, (n, L)) overall and for L >= 2 | yes |
| Theorems 3.3, 4.1, 4.7, 4.11, 4.13 | `python3 verify_theorems.py`; `python3 verify_manuscript.py`; `python3 verify_class_average.py` | numerical checks | yes, identical |
| Lemma 4.14, Theorem 4.15 | `python3 verify_add_prime.py`; `python3 verify_pointwise_L.py`; `python3 verify_bruteforce.py` | numerical checks; `verify_bruteforce.py` uses direct enumeration only | yes, identical |

`exact_variance_ratio.py` now also prints the maxima over L >= 2 reported in Table 5; earlier
copies of the script printed only the overall maxima.

SHA-256 checksums of every file are in `SHA256SUMS` (`sha256sum -c SHA256SUMS`).
