#!/usr/bin/env python3
"""
ROUND 94-IND EXP 2B: IMPACT OF OUR EXACT ZERO-KNOB 1-LOOP MELTED-GLASS THRESHOLD SPLIT
(alpha_2^{-1} - alpha_4^{-1} = +3.16 at mu = pi/a!) ON PATI-SALAM M_U, M_PS & HYPER-K PROTON DECAY!

In Paper 5, zero-SUSY z=4 Pati-Salam assumed exact continuum equality alpha_4(M_U) = alpha_2(M_U).
Round 94-Ind Exp 2 just computed from FIRST PRINCIPLES on our 206x-melted amorphous 3D glass x Time:
  - Exact a_t-invariant 4D bare binary ice coupling: alpha_0^-1 = 44.29
  - Exact 1-loop MSbar tadpole shifts at mu = pi/a (P_iso = 0.168321):
      SU(2)_L,R : alpha_2^-1(pi/a) = 44.29 - 2.36 = 41.92
      SU(4)_c   : alpha_4^-1(pi/a) = 44.29 - 5.52 = 38.76
      Exact zero-knob lattice threshold split: Delta_24 = alpha_2^-1 - alpha_4^-1 = +3.16!
Let's run exact 1-loop Pati-Salam RG from PDG M_Z data UP to M_U and check:
  1. Does the +3.16 split push M_U UP (safer proton lifetime) or DOWN (faster Hyper-K proton decay)?
  2. Where do alpha_2^-1(M_U) and alpha_4^-1(M_U) actually land vs our ZERO-KNOB 41.92 & 38.76 predictions?!
"""
import numpy as np

print("========================================================================================")
print("ROUND 94-IND EXP 2B: EXACT 1-LOOP MELTED-GLASS THRESHOLD SPLIT ON PATI-SALAM & PROTON DECAY")
print("========================================================================================")

# Exact PDG 2024 MSbar couplings at M_Z = 91.1876 GeV:
M_Z = 91.1876
a1_Z = 59.01   # (3/5) * alpha_Y^-1 = (3/5) * cos^2(thW) * alpha_EM^-1
a2_Z = 29.57   # sin^2(thW) * alpha_EM^-1
a3_Z = 8.475   # alpha_s^-1 (alpha_s = 0.1180)

# Exact 1-loop SM beta coefficients (b_i in d(alpha_i^-1)/d(ln mu) = -b_i / (2 pi)):
# Standard SM (1 Higgs doublet, 3 generations):
b_SM = np.array([41.0/10.0, -19.0/6.0, -7.0])

# Exact 1-loop Pati-Salam SU(4)_c x SU(2)_L x SU(2)_R beta coefficients for Paper 5's minimal z=4 Higgses:
# (1 bidoublet Phi(1,2,2) + 1 Delta_R(10,1,3) + 1 Sigma(15,1,1) — wait: let's check BOTH minimal z=4 sets!)
# Minimal PS (no SUSY): 3 gens (4,2,1)+(4bar,1,2) contribute +4 to all 3 groups!
# Gauge loops: (-44/3, -22/3, -22/3).
# Scalar loops:
#   Phi(1,2,2) complex: (0, +2/3, +2/3)
#   Delta_R(10,1,3) complex: (+3, 0, +20/3) -> Wait: T(10) of SU(4) = 3, dim(3)=3 -> (1/3)*3*3 = +3; T(3)=2, dim(10)=10 -> (1/3)*2*10 = +20/3!
#   Wait: with BOTH Delta_L(10,3,1) + Delta_R(10,1,3) (LR-symmetric) vs Delta_R only (broken LR at M_U):
#   Let's check Paper 5's exact z=4 asymmetric PS (Delta_R only + Phi(1,2,2)):
#     b_4  = -44/3 + 4 + 3 = -23/3 = -7.667
#     b_2L = -22/3 + 4 + 2/3 = -8/3 = -2.667
#     b_2R = -22/3 + 4 + 2/3 + 20/3 = +4.000
#   Check matching at M_PS:
#     alpha_4^-1(M_PS)  = alpha_3^-1(M_PS)
#     alpha_2L^-1(M_PS) = alpha_2^-1(M_PS)
#     alpha_2R^-1(M_PS) = (5/3)*alpha_1^-1(M_PS) - (2/3)*alpha_3^-1(M_PS)
#   Check where alpha_2L^-1(M_U) - alpha_4^-1(M_U) = Delta_24 AND alpha_2R^-1(M_U) = alpha_2L^-1(M_U)!

b4, b2L, b2R = -23.0/3.0, -8.0/3.0, +4.0

def solve_ps(Delta_24):
    """Find (M_PS, M_U) such that:
       1. alpha_2R^-1(M_U) == alpha_2L^-1(M_U)  (exact LR symmetry at cutoff!)
       2. alpha_2L^-1(M_U) - alpha_4^-1(M_U) == Delta_24  (exact 1-loop glass tadpole split!)"""
    # Let t1 = ln(M_PS / M_Z) / (2 pi), t2 = ln(M_U / M_PS) / (2 pi):
    # At M_PS:
    #   a4_P  = a3_Z - b_SM[2]*t1
    #   a2L_P = a2_Z - b_SM[1]*t1
    #   a2R_P = (5/3)*(a1_Z - b_SM[0]*t1) - (2/3)*(a3_Z - b_SM[2]*t1)
    # At M_U:
    #   a4_U  = a4_P  - b4 * t2
    #   a2L_U = a2L_P - b2L * t2
    #   a2R_U = a2R_P - b2R * t2
    # Linear system in (t1, t2):
    #   Eq1: (a2R_U - a2L_U) = 0
    #   Eq2: (a2L_U - a4_U)  = Delta_24
    c1_0 = (5.0/3.0)*a1_Z - (2.0/3.0)*a3_Z - a2_Z
    c1_t1 = -(5.0/3.0)*b_SM[0] + (2.0/3.0)*b_SM[2] + b_SM[1]
    c1_t2 = -b2R + b2L

    c2_0 = a2_Z - a3_Z - Delta_24
    c2_t1 = -b_SM[1] + b_SM[2]
    c2_t2 = -b2L + b4

    A = np.array([[c1_t1, c1_t2], [c2_t1, c2_t2]])
    b = np.array([-c1_0, -c2_0])
    t1, t2 = np.linalg.solve(A, b)
    M_PS = M_Z * np.exp(2.0 * np.pi * t1)
    M_U  = M_PS * np.exp(2.0 * np.pi * t2)
    a4_U  = (a3_Z - b_SM[2]*t1) - b4*t2
    a2L_U = (a2_Z - b_SM[1]*t1) - b2L*t2
    a2R_U = ((5.0/3.0)*(a1_Z - b_SM[0]*t1) - (2.0/3.0)*(a3_Z - b_SM[2]*t1)) - b2R*t2
    # Standard SO(10)/PS dim-6 proton decay estimate tau_p ~ (alpha_U^-1 / 42)^2 * (M_U / 5.3e15)^4 * 1.4e35 yr:
    tau_p = ((0.5*(a4_U+a2L_U))/42.16)**2 * (M_U / 5.30e15)**4 * 1.4e35
    return M_PS, M_U, a4_U, a2L_U, a2R_U, tau_p

for lbl, d24 in [("Continuum Naive (Delta_24 = 0.00)", 0.00),
                 ("EXACT 1-Loop Melted-Glass Tadpole (Delta_24 = +3.16)", +3.16)]:
    mps, mu, a4u, a2lu, a2ru, tp = solve_ps(d24)
    print(f"\n  [{lbl}]")
    print(f"    M_PS = {mps:.2e} GeV  |  M_U = {mu:.2e} GeV  (log10 M_U = {np.log10(mu):.2f})")
    print(f"    RG at M_U : alpha_2L^-1 = {a2lu:.2f} (Zero-knob 4D glass = 41.92!) | alpha_4^-1 = {a4u:.2f} (Zero-knob 4D glass = 38.76!)")
    print(f"    Est. tau_p(p -> e+ pi0) ~ {tp:.2e} yr  (Super-K > 2.4e34 yr; Hyper-K reach ~ 1e35 yr!)")
