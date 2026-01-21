"""
DLTFS Calculator - Al/Al0.48In0.52As/InP Heterostructure Band Diagram and DLTS Simulation

This module calculates and visualizes:
    1. Band alignment for Al/Al0.48In0.52As/InP heterostructure
    2. Depletion widths and electric fields at interfaces
    3. Band diagrams: before contact, thermal equilibrium, and under applied bias
    4. Emission rates and Arrhenius plots for deep levels (S donor, Fe acceptor)
    5. Capacitance-DLTS spectrum simulation

Physical model includes:
    - Temperature-dependent band gap calculation (Varshni equation)
    - Anderson model for heterojunction band alignment
    - Schottky contact at Al/AlInAs interface
    - p-n junction at AlInAs/InP interface

Author: Created for DLTFS analysis of III-V semiconductor heterostructures
"""

import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# BAND GAP CALCULATION FUNCTIONS
# ============================================================================

def calculate_alinas_band_gap(x, T=300):
    """
    Calculate band gap of Al_x In_(1-x) As
    """
    E_g_InAs_300 = 0.354  # eV
    E_g_AlAs_300 = 2.163  # eV

    alpha_InAs = 2.76e-4
    beta_InAs = 93
    alpha_AlAs = 3.6e-4
    beta_AlAs = 204

    E_g_InAs_0 = E_g_InAs_300 + alpha_InAs * 300**2 / (300 + beta_InAs)
    E_g_AlAs_0 = E_g_AlAs_300 + alpha_AlAs * 300**2 / (300 + beta_AlAs)

    C = 0.70  # Bowing parameter

    E_g_0 = x * E_g_AlAs_0 + (1-x) * E_g_InAs_0 - C * x * (1-x)

    alpha = x * alpha_AlAs + (1-x) * alpha_InAs
    beta = x * beta_AlAs + (1-x) * beta_InAs

    E_g = E_g_0 - alpha * T**2 / (T + beta)

    return E_g


# ============================================================================
# PHYSICAL CONSTANTS
# ============================================================================

# Physical constants
q = 1.602e-19  # Elementary charge (C)
eps_0 = 8.854e-12  # Vacuum permittivity (F/m)
k_B = 1.381e-23  # Boltzmann constant (J/K)
T = 300  # Temperature (K)
V_T = k_B * T / q  # Thermal voltage (V)

# ============================================================================
# MATERIAL PARAMETERS
# ============================================================================

# InP substrate parameters
E_g_InP = 1.344  # eV at 300K
chi_InP = 4.38  # eV
eps_r_InP = 12.5  # Relative permittivity
N_S_InP = 5e16  # S (sulfur) donor concentration (cm^-3)
N_d_InP = N_S_InP  # Total n-type doping

# Al0.48In0.52As layer parameters
x = 0.48
E_g_AlInAs = calculate_alinas_band_gap(x, T=300)

# Electron affinity
chi_InAs = 4.90  # eV
chi_AlAs = 3.50  # eV
chi_AlInAs = x * chi_AlAs + (1-x) * chi_InAs

# Material parameters for AlInAs
eps_r_AlInAs = 12.5  # Relative permittivity (approximation)
N_Fe = 1e15  # cm^-3 Fe concentration
N_a_AlInAs = N_Fe  # Effective p-type doping due to Fe

# ============================================================================
# BAND ALIGNMENT CALCULATIONS (Anderson Model)
# ============================================================================

# Set vacuum level as reference
E_vac = 0

# Al metal contact parameters
W_Al = 4.28  # Work function of Al (eV)
E_F_Al = -W_Al  # Fermi level of Al metal

# InP substrate bands (before contact)
E_c_InP = -chi_InP
E_v_InP = E_c_InP - E_g_InP

# Al0.48In0.52As layer bands (before contact)
E_c_AlInAs = -chi_AlInAs
E_v_AlInAs = E_c_AlInAs - E_g_AlInAs

# Intrinsic carrier concentration (simplified)
n_i_InP = 1.3e7  # cm^-3 at 300K
n_i_AlInAs = 1e6  # cm^-3 (approximate)

# Deep levels
# S donor level in InP (shallow donor, close to conduction band)
E_S_level = E_c_InP - 0.007  # S is shallow donor, ~7 meV below conduction band

# Fe acceptor level in AlInAs (deep acceptor)
E_Fe_level = E_v_AlInAs + 0.4  # Fe level

# Fermi levels (before contact) - considering doping
# For n-type InP (S-doped)
E_f_InP = E_c_InP - V_T * np.log(N_d_InP / n_i_InP)

# For p-type AlInAs (Fe-doped, semi-insulating behavior)
# Fe creates deep acceptor, Fermi level pinned near mid-gap
E_f_AlInAs = E_Fe_level  # Fermi level pinned at Fe level

# Band offsets at interface
delta_Ec = E_c_AlInAs - E_c_InP
delta_Ev = E_v_AlInAs - E_v_InP

# ============================================================================
# THERMAL EQUILIBRIUM AND DEPLETION WIDTH CALCULATIONS
# ============================================================================

print("="*70)
print("CALCULATING THERMAL EQUILIBRIUM FOR Al0.48In0.52As/InP HETEROSTRUCTURE")
print("="*70)

# Built-in potential
V_bi = E_f_AlInAs - E_f_InP  # eV
print(f"\nBuilt-in potential: V_bi = {V_bi:.3f} V")

# Calculate depletion widths using charge neutrality
# For n-InP / p-AlInAs heterojunction
# Charge neutrality: N_a * W_p = N_d * W_n

eps_AlInAs = eps_r_AlInAs * eps_0  # F/m
eps_InP = eps_r_InP * eps_0  # F/m

# Convert doping to SI units (m^-3)
N_a_SI = N_a_AlInAs * 1e6
N_d_SI = N_d_InP * 1e6

# Depletion width calculation
# W_n = sqrt(2*eps_InP*V_bi*N_a / (q*N_d*(N_a + N_d)))
# W_p = sqrt(2*eps_AlInAs*V_bi*N_d / (q*N_a*(N_a + N_d)))

W_n = np.sqrt(2 * eps_InP * abs(V_bi) * N_a_SI / (q * N_d_SI * (N_a_SI + N_d_SI)))  # meters
W_p = np.sqrt(2 * eps_AlInAs * abs(V_bi) * N_d_SI / (q * N_a_SI * (N_a_SI + N_d_SI)))  # meters

# Convert to nm
W_n_nm = W_n * 1e9
W_p_nm = W_p * 1e9

print(f"Depletion width in InP (n-side): W_n = {W_n_nm:.1f} nm")
print(f"Depletion width in AlInAs (p-side): W_p = {W_p_nm:.1f} nm")
print(f"Total depletion width: W_total = {W_n_nm + W_p_nm:.1f} nm")

# Maximum electric field at junction
E_max = q * N_d_SI * W_n / eps_InP  # V/m
E_max_kV_cm = E_max / 1e5  # kV/cm
print(f"Maximum electric field at junction: E_max = {E_max_kV_cm:.2f} kV/cm")

# THERMAL EQUILIBRIUM CALCULATION
# In thermal equilibrium, Fermi level must be constant throughout entire structure
# We have two interfaces:
# 1. Al/AlInAs Schottky contact
# 2. AlInAs/InP p-n junction

# Common Fermi level in equilibrium
# The Fermi level aligns with Al metal Fermi level
E_f_common = E_F_Al  # All materials align to Al Fermi level

# Calculate band bending at each interface

# 1. Al/AlInAs Schottky barrier
# Built-in potential at Schottky contact
Phi_B = W_Al - chi_AlInAs  # Schottky barrier height
V_bi_Schottky = Phi_B - (E_f_AlInAs - E_v_AlInAs)  # Built-in potential at metal-semiconductor
print(f"\nAl/AlInAs Schottky contact:")
print(f"  Schottky barrier height: Φ_B = {Phi_B:.3f} eV")
print(f"  Built-in potential: V_bi(Schottky) = {V_bi_Schottky:.3f} V")

# 2. AlInAs/InP p-n junction
# Built-in potential (already calculated)
V_bi_pn = V_bi
print(f"\nAlInAs/InP p-n junction:")
print(f"  Built-in potential: V_bi(p-n) = {V_bi_pn:.3f} V")

# Total band bending in AlInAs
# At Al/AlInAs interface: bands bend by V_bi_Schottky
# At AlInAs/InP interface: additional bending by V_bi_pn
# But we need to maintain E_f_common throughout

# Band positions far from junctions (in neutral regions) in thermal equilibrium
# Reference: Al Fermi level = E_F_Al = E_f_common

# In InP (far from AlInAs/InP junction):
# Fermi level drops by V_bi_pn relative to AlInAs
band_bending_InP = E_f_InP - E_f_common  # Shift to align with common Fermi level
E_c_InP_eq = E_c_InP - band_bending_InP
E_v_InP_eq = E_v_InP - band_bending_InP
E_S_eq = E_S_level - band_bending_InP

# In AlInAs (far from both junctions):
# Fermi level shifts to align with Al
band_bending_AlInAs = E_f_AlInAs - E_f_common
E_c_AlInAs_eq = E_c_AlInAs - band_bending_AlInAs
E_v_AlInAs_eq = E_v_AlInAs - band_bending_AlInAs
E_Fe_eq = E_Fe_level - band_bending_AlInAs

print("\nBand bending (shift to align Fermi levels):")
print(f"  In InP (neutral region): {band_bending_InP:.3f} eV")
print(f"  In AlInAs (neutral region): {band_bending_AlInAs:.3f} eV")
print(f"  Common Fermi level: {E_f_common:.3f} eV")

# Calculate Schottky depletion width at Al/AlInAs interface
# W_Schottky = sqrt(2*eps*V_bi_Schottky / (q*N_a))
W_Schottky = np.sqrt(2 * eps_AlInAs * abs(V_bi_Schottky) / (q * N_a_SI))  # meters
W_Schottky_nm = W_Schottky * 1e9  # nm
print(f"\nSchottky depletion width at Al/AlInAs: W_Schottky = {W_Schottky_nm:.1f} nm")

# Applied voltage
V_app = -0.5  # Applied voltage (V), negative = reverse bias, positive = forward bias

print(f"\n{'='*70}")
print(f"APPLIED VOLTAGE: V_app = {V_app:.2f} V")
print(f"{'='*70}")

# Under applied voltage, the built-in potentials change
# For reverse bias (V_app < 0): depletion widens, barriers increase
# For forward bias (V_app > 0): depletion narrows, barriers decrease

# Modified built-in potentials under bias
V_bi_pn_bias = V_bi_pn - V_app  # p-n junction
V_bi_Schottky_bias = V_bi_Schottky  # Schottky contact (voltage drops mainly across p-n junction)

print(f"\nUnder applied voltage:")
print(f"  V_bi(p-n) under bias: {V_bi_pn_bias:.3f} V")
print(f"  V_bi(Schottky) under bias: {V_bi_Schottky_bias:.3f} V")

# Recalculate depletion widths under bias
W_n_bias = np.sqrt(2 * eps_InP * abs(V_bi_pn_bias) * N_a_SI / (q * N_d_SI * (N_a_SI + N_d_SI)))
W_p_bias = np.sqrt(2 * eps_AlInAs * abs(V_bi_pn_bias) * N_d_SI / (q * N_a_SI * (N_a_SI + N_d_SI)))
W_n_bias_nm = W_n_bias * 1e9
W_p_bias_nm = W_p_bias * 1e9

print(f"\nDepletion widths under bias:")
print(f"  W_n (InP): {W_n_bias_nm:.1f} nm")
print(f"  W_p (AlInAs): {W_p_bias_nm:.1f} nm")
print(f"  Total: {W_n_bias_nm + W_p_bias_nm:.1f} nm")

# ============================================================================
# BAND DIAGRAM VISUALIZATION
# ============================================================================

# Create figure with three subplots
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

# ===== PLOT 1: Before Contact =====
# Al metal contact (far left)
ax1.fill_between([-0.2, 0], E_vac - 1, E_vac, alpha=0.4, color='gray', label='Al metal')
ax1.hlines(E_F_Al, -0.2, 0, colors='orange', linewidth=2, linestyle='-.')
ax1.text(-0.1, E_vac - 0.5, 'Al\ncontact', ha='center', fontsize=10, fontweight='bold')

# Al0.48In0.52As layer (middle)
ax1.hlines(E_c_AlInAs, 0, 0.4, colors='blue', linewidth=3, label='Conduction Band')
ax1.hlines(E_v_AlInAs, 0, 0.4, colors='red', linewidth=3, label='Valence Band')
ax1.hlines(E_f_AlInAs, 0, 0.4, colors='orange', linewidth=2, linestyle='-.', label='Fermi Level')
ax1.hlines(E_Fe_level, 0, 0.4, colors='purple', linewidth=2, linestyle=':',
          label=f'Fe level (N={N_Fe:.0e} cm$^{{-3}}$)')
ax1.fill_between([0, 0.4], E_v_AlInAs, E_c_AlInAs, alpha=0.2, color='lightgreen')
ax1.text(0.2, E_c_AlInAs + 0.05, 'Al$_{0.48}$In$_{0.52}$As\n(p-type, Fe-doped)', ha='center',
        fontsize=10, fontweight='bold')

# InP substrate (right side)
ax1.hlines(E_c_InP, 0.4, 1, colors='blue', linewidth=3)
ax1.hlines(E_v_InP, 0.4, 1, colors='red', linewidth=3)
ax1.hlines(E_f_InP, 0.4, 1, colors='orange', linewidth=2, linestyle='-.')
ax1.hlines(E_S_level, 0.4, 1, colors='green', linewidth=2, linestyle=':',
          label=f'S donor level (N={N_S_InP:.0e} cm$^{{-3}}$)')
ax1.fill_between([0.4, 1], E_v_InP, E_c_InP, alpha=0.2, color='lightblue')
ax1.text(0.7, E_c_InP + 0.05, f'InP\n(n-type, S-doped)\nN$_S$={N_S_InP:.0e} cm$^{{-3}}$', ha='center',
        fontsize=10, fontweight='bold')

# Draw interface connection
ax1.plot([0.4, 0.4], [E_c_AlInAs, E_c_InP], 'b-', linewidth=3)
ax1.plot([0.4, 0.4], [E_v_AlInAs, E_v_InP], 'r-', linewidth=3)

# Vacuum level
ax1.hlines(E_vac, 0, 1, colors='black', linewidth=1, linestyle='--', label='Vacuum Level')

# Add band offset annotations
if abs(delta_Ec) > 0.05:
    ax1.annotate(f'ΔE$_c$ = {delta_Ec*1000:.0f} meV',
                xy=(0.4, (E_c_InP + E_c_AlInAs)/2), xytext=(0.15, (E_c_InP + E_c_AlInAs)/2),
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

if abs(delta_Ev) > 0.05:
    ax1.annotate(f'ΔE$_v$ = {delta_Ev*1000:.0f} meV',
                xy=(0.4, (E_v_InP + E_v_AlInAs)/2), xytext=(0.15, (E_v_InP + E_v_AlInAs)/2),
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# Add energy values
ax1.text(1.05, E_c_InP, f'{E_c_InP:.2f} eV', va='center', fontsize=9)
ax1.text(1.05, E_v_InP, f'{E_v_InP:.2f} eV', va='center', fontsize=9)
ax1.text(1.05, E_f_InP, f'{E_f_InP:.2f} eV', va='center', fontsize=9, color='orange')

ax1.text(-0.15, E_c_AlInAs, f'{E_c_AlInAs:.2f} eV', va='center', fontsize=9, ha='right')
ax1.text(-0.15, E_v_AlInAs, f'{E_v_AlInAs:.2f} eV', va='center', fontsize=9, ha='right')
ax1.text(-0.15, E_f_AlInAs, f'{E_f_AlInAs:.2f} eV', va='center', fontsize=9, color='orange', ha='right')
ax1.text(-0.15, E_Fe_level, f'{E_Fe_level:.2f} eV', va='center', fontsize=9, color='purple', ha='right')

ax1.text(1.05, E_S_level, f'{E_S_level:.2f} eV', va='center', fontsize=9, color='green')

ax1.set_xlim(-0.3, 1.2)
ax1.set_ylim(min(E_v_InP, E_v_AlInAs, E_vac - 1) - 0.3, E_vac + 0.3)
ax1.set_ylabel('Energy (eV)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Position', fontsize=12, fontweight='bold')
ax1.set_title('Before Contact (Separated Materials)', fontsize=14, fontweight='bold')
ax1.set_xticks([0.2, 0.7])
ax1.set_xticklabels(['Al$_{0.48}$In$_{0.52}$As', 'InP'])
ax1.legend(fontsize=9, loc='best')
ax1.grid(True, alpha=0.3, axis='y')

# ===== PLOT 2: In Thermal Equilibrium (Contact) =====
# Generate position array (in nm for visualization)
# Interface at 0 nm (AlInAs/InP)
# Al contact from -250 to -200 nm
# AlInAs extends from -200 to 0 nm
# InP extends from 0 to 200 nm

x_nm = np.linspace(-500, 1000, 10000)  # nm

# Initialize band arrays
E_c_profile = np.zeros_like(x_nm)
E_v_profile = np.zeros_like(x_nm)

# Calculate band bending profile using Poisson equation solution
# We have three regions with band bending:
# 1. Al/AlInAs Schottky depletion (from -200 to -200+W_Schottky_nm)
# 2. AlInAs/InP p-n junction depletion in AlInAs (from -W_p_nm to 0)
# 3. AlInAs/InP p-n junction depletion in InP (from 0 to W_n_nm)

for i, x_pos in enumerate(x_nm):
    if x_pos < -200:  # In Al metal or before
        E_c_profile[i] = E_f_common + 2.0  # Above Fermi level (not meaningful in metal)
        E_v_profile[i] = E_f_common - 2.0  # Below Fermi level (not meaningful in metal)
    elif x_pos < 0:  # AlInAs side (p-type)
        # Distance from Al/AlInAs interface
        x_from_Al = x_pos + 200  # 0 at interface, increases into AlInAs

        if x_from_Al < W_Schottky_nm:
            # In Schottky depletion region near Al contact
            # Parabolic potential from Schottky barrier
            phi_Schottky = V_bi_Schottky * ((x_from_Al / W_Schottky_nm)**2 - 1)
            E_c_profile[i] = E_c_AlInAs_eq - phi_Schottky
            E_v_profile[i] = E_v_AlInAs_eq - phi_Schottky
        elif x_pos > -W_p_nm:
            # In p-n junction depletion region near InP
            # Parabolic potential from p-n junction
            phi_pn = -V_bi_pn * (1 - (x_pos / W_p_nm)**2)
            E_c_profile[i] = E_c_AlInAs_eq + phi_pn
            E_v_profile[i] = E_v_AlInAs_eq + phi_pn
        else:
            # Neutral region in AlInAs (between two depletion regions)
            E_c_profile[i] = E_c_AlInAs_eq
            E_v_profile[i] = E_v_AlInAs_eq
    else:  # InP side (n-type)
        if x_pos < W_n_nm:
            # In p-n junction depletion region
            phi_pn = V_bi_pn * ((x_pos / W_n_nm)**2 - 1)
            E_c_profile[i] = E_c_InP_eq - phi_pn
            E_v_profile[i] = E_v_InP_eq - phi_pn
        else:
            # Neutral region in InP
            E_c_profile[i] = E_c_InP_eq
            E_v_profile[i] = E_v_InP_eq

# Plot bands
ax2.plot(x_nm, E_c_profile, 'b-', linewidth=3, label='Conduction Band')
ax2.plot(x_nm, E_v_profile, 'r-', linewidth=3, label='Valence Band')
ax2.fill_between(x_nm, E_v_profile, E_c_profile, alpha=0.2, color='gray')

# Common Fermi level (extends through entire structure)
ax2.hlines(E_f_common, -250, 200, colors='orange', linewidth=2, linestyle='-.', label='Fermi Level (E$_F$)')

# Fe deep level (only in AlInAs region, follows band bending)
E_Fe_profile = np.zeros_like(x_nm)
for i, x_pos in enumerate(x_nm):
    if -200 <= x_pos < 0:  # AlInAs side only
        x_from_Al = x_pos + 200

        if x_from_Al < W_Schottky_nm:
            # In Schottky depletion region
            phi_Schottky = V_bi_Schottky * ((x_from_Al / W_Schottky_nm)**2 - 1)
            E_Fe_profile[i] = E_Fe_eq - phi_Schottky
        elif x_pos > -W_p_nm:
            # In p-n junction depletion region
            phi_pn = -V_bi_pn * (1 - (x_pos / W_p_nm)**2)
            E_Fe_profile[i] = E_Fe_eq + phi_pn
        else:
            # Neutral region
            E_Fe_profile[i] = E_Fe_eq

# Plot Fe level only in AlInAs
mask_AlInAs = (x_nm >= -200) & (x_nm < 0)
ax2.plot(x_nm[mask_AlInAs], E_Fe_profile[mask_AlInAs], 'purple', linewidth=2, linestyle=':',
         label=f'Fe level (N={N_Fe:.0e} cm$^{{-3}}$)')

# S donor level (only in InP region, follows band bending)
E_S_profile = np.zeros_like(x_nm)
for i, x_pos in enumerate(x_nm):
    if x_pos >= 0:  # InP side
        if x_pos < W_n_nm:
            # In p-n junction depletion region
            phi_pn = V_bi_pn * ((x_pos / W_n_nm)**2 - 1)
            E_S_profile[i] = E_S_eq - phi_pn
        else:
            # Neutral region
            E_S_profile[i] = E_S_eq

# Plot S level only in InP
mask_InP = x_nm >= 0
ax2.plot(x_nm[mask_InP], E_S_profile[mask_InP], 'green', linewidth=2, linestyle=':',
         label=f'S donor level (N={N_S_InP:.0e} cm$^{{-3}}$)')

# Al metal contact region
ax2.axvspan(-250, -200, alpha=0.4, color='gray', label='Al metal contact')
ax2.hlines(E_F_Al, -250, -200, colors='orange', linewidth=2, linestyle='-.')
ax2.text(-225, E_vac - 0.5, 'Al\ncontact', ha='center', fontsize=10, fontweight='bold')

# Material regions
ax2.axvspan(-200, 0, alpha=0.1, color='green', label='Al$_{0.48}$In$_{0.52}$As (p-type)')
ax2.axvspan(0, 200, alpha=0.1, color='blue', label='InP (n-type)')

# Depletion regions
# Schottky depletion at Al/AlInAs
ax2.axvspan(-200, -200 + W_Schottky_nm, alpha=0.15, color='orange')
ax2.text(-200 + W_Schottky_nm/2, min(E_v_profile) - 0.5, f'Schottky\ndepletion\n{W_Schottky_nm:.0f} nm',
         ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

# p-n junction depletion
ax2.axvspan(-W_p_nm, 0, alpha=0.15, color='red')
ax2.axvspan(0, W_n_nm, alpha=0.15, color='red')
ax2.text(0, min(E_v_profile) - 0.15, f'p-n depletion\nW={W_p_nm+W_n_nm:.0f} nm',
         ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# Interface line
ax2.axvline(x=0, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Interface')

# Add annotations for band bending
ax2.annotate('', xy=(-150, E_c_AlInAs_eq), xytext=(-150, E_c_AlInAs_eq + V_bi),
            arrowprops=dict(arrowstyle='<->', color='blue', lw=1.5))
ax2.text(-170, E_c_AlInAs_eq + V_bi/2, f'V$_{{bi}}$\n{V_bi:.2f}V',
         fontsize=9, ha='right', color='blue')

ax2.set_xlim(-280, 200)
ax2.set_ylim(min(E_v_profile) - 0.3, max(E_c_profile) + 0.3)
ax2.set_ylabel('Energy (eV)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Position (nm)', fontsize=12, fontweight='bold')
ax2.set_title('In Thermal Equilibrium (V=0)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=8, loc='best')
ax2.grid(True, alpha=0.3, axis='y')

# ===== PLOT 3: Under Applied Voltage =====
# Band positions in neutral regions (same as equilibrium but shifted by voltage)
E_c_InP_bias = E_c_InP_eq
E_v_InP_bias = E_v_InP_eq
E_S_bias = E_S_eq

# AlInAs side shifts by applied voltage
E_c_AlInAs_bias = E_c_AlInAs_eq - V_app
E_v_AlInAs_bias = E_v_AlInAs_eq - V_app
E_Fe_bias = E_Fe_eq - V_app

# Initialize band arrays for biased case
E_c_profile_bias = np.zeros_like(x_nm)
E_v_profile_bias = np.zeros_like(x_nm)

# Calculate band bending profile under applied voltage
for i, x_pos in enumerate(x_nm):
    if x_pos < -200:  # In Al metal
        E_c_profile_bias[i] = E_f_common + 2.0
        E_v_profile_bias[i] = E_f_common - 2.0
    elif x_pos < 0:  # AlInAs side (p-type)
        x_from_Al = x_pos + 200

        if x_from_Al < W_Schottky_nm:
            # In Schottky depletion region (unchanged)
            phi_Schottky = V_bi_Schottky * ((x_from_Al / W_Schottky_nm)**2 - 1)
            E_c_profile_bias[i] = E_c_AlInAs_bias - phi_Schottky
            E_v_profile_bias[i] = E_v_AlInAs_bias - phi_Schottky
        elif x_pos > -W_p_bias_nm:
            # In p-n junction depletion region (modified by bias)
            phi_pn = -V_bi_pn_bias * (1 - (x_pos / W_p_bias_nm)**2)
            E_c_profile_bias[i] = E_c_AlInAs_bias + phi_pn
            E_v_profile_bias[i] = E_v_AlInAs_bias + phi_pn
        else:
            # Neutral region
            E_c_profile_bias[i] = E_c_AlInAs_bias
            E_v_profile_bias[i] = E_v_AlInAs_bias
    else:  # InP side (n-type)
        if x_pos < W_n_bias_nm:
            # In p-n junction depletion region
            phi_pn = V_bi_pn_bias * ((x_pos / W_n_bias_nm)**2 - 1)
            E_c_profile_bias[i] = E_c_InP_bias - phi_pn
            E_v_profile_bias[i] = E_v_InP_bias - phi_pn
        else:
            # Neutral region
            E_c_profile_bias[i] = E_c_InP_bias
            E_v_profile_bias[i] = E_v_InP_bias

# Plot bands
ax3.plot(x_nm, E_c_profile_bias, 'b-', linewidth=3, label='Conduction Band')
ax3.plot(x_nm, E_v_profile_bias, 'r-', linewidth=3, label='Valence Band')
ax3.fill_between(x_nm, E_v_profile_bias, E_c_profile_bias, alpha=0.2, color='gray')

# Fermi levels (split under bias)
ax3.hlines(E_f_common, -250, -200, colors='orange', linewidth=2, linestyle='-.', label='E$_F$ (Al)')
ax3.hlines(E_f_common - V_app, -200, 200, colors='darkorange', linewidth=2, linestyle='--',
          label=f'E$_F$ (semiconductors)')

# Fe deep level under bias
E_Fe_profile_bias = np.zeros_like(x_nm)
for i, x_pos in enumerate(x_nm):
    if -200 <= x_pos < 0:
        x_from_Al = x_pos + 200

        if x_from_Al < W_Schottky_nm:
            phi_Schottky = V_bi_Schottky * ((x_from_Al / W_Schottky_nm)**2 - 1)
            E_Fe_profile_bias[i] = E_Fe_bias - phi_Schottky
        elif x_pos > -W_p_bias_nm:
            phi_pn = -V_bi_pn_bias * (1 - (x_pos / W_p_bias_nm)**2)
            E_Fe_profile_bias[i] = E_Fe_bias + phi_pn
        else:
            E_Fe_profile_bias[i] = E_Fe_bias

mask_AlInAs_bias = (x_nm >= -200) & (x_nm < 0)
ax3.plot(x_nm[mask_AlInAs_bias], E_Fe_profile_bias[mask_AlInAs_bias], 'purple',
        linewidth=2, linestyle=':', label=f'Fe level (N={N_Fe:.0e} cm$^{{-3}}$)')

# S donor level under bias
E_S_profile_bias = np.zeros_like(x_nm)
for i, x_pos in enumerate(x_nm):
    if x_pos >= 0:
        if x_pos < W_n_bias_nm:
            phi_pn = V_bi_pn_bias * ((x_pos / W_n_bias_nm)**2 - 1)
            E_S_profile_bias[i] = E_S_bias - phi_pn
        else:
            E_S_profile_bias[i] = E_S_bias

mask_InP_bias = x_nm >= 0
ax3.plot(x_nm[mask_InP_bias], E_S_profile_bias[mask_InP_bias], 'green',
        linewidth=2, linestyle=':', label=f'S donor level (N={N_S_InP:.0e} cm$^{{-3}}$)')

# Al metal contact region
ax3.axvspan(-250, -200, alpha=0.4, color='gray', label='Al metal contact')
ax3.hlines(E_F_Al, -250, -200, colors='orange', linewidth=2, linestyle='-.')
ax3.text(-225, E_vac - 0.5, 'Al\ncontact', ha='center', fontsize=10, fontweight='bold')

# Material regions
ax3.axvspan(-200, 0, alpha=0.1, color='green', label='Al$_{0.48}$In$_{0.52}$As (p-type)')
ax3.axvspan(0, 200, alpha=0.1, color='blue', label='InP (n-type)')

# Depletion regions under bias
ax3.axvspan(-200, -200 + W_Schottky_nm, alpha=0.15, color='orange')
ax3.text(-200 + W_Schottky_nm/2, min(E_v_profile_bias) - 0.5,
        f'Schottky\ndepletion\n{W_Schottky_nm:.0f} nm',
        ha='center', fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

ax3.axvspan(-W_p_bias_nm, 0, alpha=0.15, color='red')
ax3.axvspan(0, W_n_bias_nm, alpha=0.15, color='red')
ax3.text(0, min(E_v_profile_bias) - 0.15,
        f'p-n depletion\nW={W_p_bias_nm+W_n_bias_nm:.0f} nm',
        ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# Interface line
ax3.axvline(x=0, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Interface')

# Add voltage annotation
bias_type = "Reverse" if V_app < 0 else "Forward" if V_app > 0 else "Zero"
ax3.text(-100, max(E_c_profile_bias) + 0.2, f'{bias_type} Bias\nV = {V_app:.2f} V',
        ha='center', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightcoral' if V_app < 0 else 'lightgreen', alpha=0.8))

ax3.set_xlim(-280, 200)
ax3.set_ylim(min(E_v_profile_bias) - 0.6, max(E_c_profile_bias) + 0.3)
ax3.set_ylabel('Energy (eV)', fontsize=12, fontweight='bold')
ax3.set_xlabel('Position (nm)', fontsize=12, fontweight='bold')
ax3.set_title(f'Under Applied Voltage (V={V_app:.2f}V)', fontsize=14, fontweight='bold')
ax3.legend(fontsize=7, loc='best')
ax3.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# ============================================================================
# DEEP LEVEL EMISSION RATE CALCULATIONS (DLTFS Analysis)
# ============================================================================

# ===== CALCULATE EMISSION RATES AS A FUNCTION OF TEMPERATURE =====
print("\n" + "="*70)
print("EMISSION RATES FOR DEEP LEVELS (DLTFS ANALYSIS)")
print("="*70)

# Physical constants for emission rate calculations
m_e = 9.109e-31  # Electron mass (kg)
h = 6.626e-34    # Planck constant (J·s)

# Temperature range for DLTFS (typically 77K to 400K)
T_range = np.linspace(77, 400, 100)  # Kelvin

# Effective masses (in units of m_e)
m_eff_InP = 0.08  # Effective mass in InP
m_eff_AlInAs = 0.075  # Effective mass in AlInAs (approximate)

# Thermal velocity: v_th = sqrt(3*k_B*T/m*)
def thermal_velocity(T, m_eff):
    """Calculate thermal velocity in cm/s"""
    m_star = m_eff * m_e
    v_th = np.sqrt(3 * k_B * T / m_star)  # m/s
    return v_th * 100  # Convert to cm/s

# Effective density of states: N_c = 2*(2*pi*m*k_B*T/h^2)^(3/2)
def effective_density_of_states(T, m_eff):
    """Calculate effective density of states in cm^-3"""
    m_star = m_eff * m_e
    N_c = 2 * (2 * np.pi * m_star * k_B * T / h**2)**(3/2)  # m^-3
    return N_c * 1e-6  # Convert to cm^-3

# Emission rate: e_n = sigma * v_th * N_c * exp(-E_a / k_B*T)
def emission_rate(T, E_a, sigma, m_eff):
    """
    Calculate emission rate in s^-1

    Parameters:
    T: Temperature (K)
    E_a: Activation energy (eV)
    sigma: Capture cross-section (cm^2)
    m_eff: Effective mass (in units of m_e)
    """
    v_th = thermal_velocity(T, m_eff)  # cm/s
    N_c = effective_density_of_states(T, m_eff)  # cm^-3
    E_a_J = E_a * q  # Convert eV to Joules

    e_n = sigma * v_th * N_c * np.exp(-E_a_J / (k_B * T))
    return e_n

# ==== S DONOR IN InP ====
# Shallow donor: E_a = 7 meV = 0.007 eV
E_a_S = 0.007  # eV
sigma_S = 1e-15  # cm^2 (typical for shallow donors)

e_n_S = emission_rate(T_range, E_a_S, sigma_S, m_eff_InP)

# ==== Fe ACCEPTOR IN AlInAs ====
# Deep acceptor: E_a = 0.4 eV (from valence band)
E_a_Fe = 0.4  # eV
sigma_Fe = 1e-14  # cm^2 (typical for deep levels, can vary widely)

# For hole emission from acceptor, use hole effective mass
m_eff_h_AlInAs = 0.45  # Heavy hole effective mass
e_p_Fe = emission_rate(T_range, E_a_Fe, sigma_Fe, m_eff_h_AlInAs)

# Create Arrhenius plot (log(e_n/T^2) vs 1000/T)
fig_emission, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# ==== PLOT 1: Emission rate vs Temperature ====
ax1.semilogy(T_range, e_n_S, 'g-', linewidth=3, label=f'S donor (InP)\nE$_a$={E_a_S*1000:.1f} meV')
ax1.semilogy(T_range, e_p_Fe, 'purple', linewidth=3, label=f'Fe acceptor (AlInAs)\nE$_a$={E_a_Fe:.2f} eV')

# Add typical DLTS rate window range
ax1.axhspan(1e2, 1e4, alpha=0.1, color='yellow', label='Typical DLTS\nrate window')

# Mark some characteristic temperatures
for rate in [1e2, 1e3, 1e4]:
    # Find temperature where S donor has this emission rate
    idx_S = np.argmin(np.abs(e_n_S - rate))
    if e_n_S[idx_S] > 1e-10:
        ax1.plot(T_range[idx_S], rate, 'go', markersize=8)
        ax1.text(T_range[idx_S], rate*2, f'{T_range[idx_S]:.0f}K',
                ha='center', fontsize=9, color='green')

    # Find temperature where Fe acceptor has this emission rate
    idx_Fe = np.argmin(np.abs(e_p_Fe - rate))
    if e_p_Fe[idx_Fe] > 1e-10:
        ax1.plot(T_range[idx_Fe], rate, 'o', color='purple', markersize=8)
        ax1.text(T_range[idx_Fe], rate*0.3, f'{T_range[idx_Fe]:.0f}K',
                ha='center', fontsize=9, color='purple')

ax1.set_xlabel('Temperature (K)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Emission Rate e$_n$ (s$^{-1}$)', fontsize=12, fontweight='bold')
ax1.set_title('Emission Rate vs Temperature', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.grid(True, alpha=0.3, which='both')
ax1.set_xlim([75, 400])
ax1.set_ylim([1e-5, 1e12])

# ==== PLOT 2: Arrhenius Plot (DLTS analysis) ====
# Arrhenius plot: ln(e_n/T^2) vs 1000/T
# Slope = -E_a/k_B, Intercept = ln(sigma * v_th_0 * N_c_0)

inv_T = 1000.0 / T_range  # 1000/T for better axis scaling
ln_e_T2_S = np.log(e_n_S / T_range**2)
ln_e_T2_Fe = np.log(e_p_Fe / T_range**2)

ax2.plot(inv_T, ln_e_T2_S, 'g-', linewidth=3,
        label=f'S donor: E$_a$={E_a_S*1000:.1f} meV, σ={sigma_S:.0e} cm²')
ax2.plot(inv_T, ln_e_T2_Fe, 'purple', linewidth=3,
        label=f'Fe acceptor: E$_a$={E_a_Fe:.2f} eV, σ={sigma_Fe:.0e} cm²')

# Add linear fit to show Arrhenius behavior
# For S donor
mask_S = (T_range > 100) & (T_range < 200)
z_S = np.polyfit(inv_T[mask_S], ln_e_T2_S[mask_S], 1)
p_S = np.poly1d(z_S)
ax2.plot(inv_T[mask_S], p_S(inv_T[mask_S]), 'g--', linewidth=2, alpha=0.5,
        label=f'S fit: slope={z_S[0]:.1f} K')

# For Fe acceptor
mask_Fe = (T_range > 250) & (T_range < 350)
z_Fe = np.polyfit(inv_T[mask_Fe], ln_e_T2_Fe[mask_Fe], 1)
p_Fe = np.poly1d(z_Fe)
ax2.plot(inv_T[mask_Fe], p_Fe(inv_T[mask_Fe]), 'm--', linewidth=2, alpha=0.5,
        label=f'Fe fit: slope={z_Fe[0]:.1f} K')

# Calculate activation energy from slope
E_a_from_slope_S = -z_S[0] * k_B / q  # Convert to eV
E_a_from_slope_Fe = -z_Fe[0] * k_B / q

ax2.text(0.05, 0.95, f'Extracted E$_a$ from slope:\nS: {E_a_from_slope_S*1000:.2f} meV\nFe: {E_a_from_slope_Fe:.3f} eV',
        transform=ax2.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax2.set_xlabel('1000/T (K$^{-1}$)', fontsize=12, fontweight='bold')
ax2.set_ylabel('ln(e$_n$/T$^2$) (s$^{-1}$K$^{-2}$)', fontsize=12, fontweight='bold')
ax2.set_title('Arrhenius Plot (DLTS Analysis)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='best')
ax2.grid(True, alpha=0.3)
ax2.invert_xaxis()  # Higher temperature on left

plt.tight_layout()
plt.show()

# Print emission rate summary
print("\n--- S DONOR IN InP (Shallow donor) ---")
print(f"Activation energy: E_a = {E_a_S*1000:.1f} meV")
print(f"Capture cross-section: σ = {sigma_S:.0e} cm²")
print(f"Emission rates:")
print(f"  At 77K:  e_n = {emission_rate(77, E_a_S, sigma_S, m_eff_InP):.2e} s⁻¹")
print(f"  At 150K: e_n = {emission_rate(150, E_a_S, sigma_S, m_eff_InP):.2e} s⁻¹")
print(f"  At 300K: e_n = {emission_rate(300, E_a_S, sigma_S, m_eff_InP):.2e} s⁻¹")
print(f"\nDLTS peak temperature (at rate window ~1 kHz): ~{T_range[np.argmin(np.abs(e_n_S - 1000))]:.0f} K")

print("\n--- Fe ACCEPTOR IN AlInAs (Deep level) ---")
print(f"Activation energy: E_a = {E_a_Fe:.2f} eV")
print(f"Capture cross-section: σ = {sigma_Fe:.0e} cm²")
print(f"Emission rates:")
print(f"  At 77K:  e_p = {emission_rate(77, E_a_Fe, sigma_Fe, m_eff_h_AlInAs):.2e} s⁻¹")
print(f"  At 200K: e_p = {emission_rate(200, E_a_Fe, sigma_Fe, m_eff_h_AlInAs):.2e} s⁻¹")
print(f"  At 300K: e_p = {emission_rate(300, E_a_Fe, sigma_Fe, m_eff_h_AlInAs):.2e} s⁻¹")
print(f"  At 400K: e_p = {emission_rate(400, E_a_Fe, sigma_Fe, m_eff_h_AlInAs):.2e} s⁻¹")
print(f"\nDLTS peak temperature (at rate window ~1 kHz): ~{T_range[np.argmin(np.abs(e_p_Fe - 1000))]:.0f} K")

print("\n--- DLTFS EXPERIMENTAL PREDICTIONS ---")
print("For standard DLTS measurement with rate window ~1 kHz:")
print(f"  S donor will show peak around {T_range[np.argmin(np.abs(e_n_S - 1000))]:.0f}K (very low T)")
print(f"  Fe acceptor will show peak around {T_range[np.argmin(np.abs(e_p_Fe - 1000))]:.0f}K")
print("\nNote: These are theoretical predictions. Actual values depend on:")
print("  - Exact capture cross-sections (can vary by orders of magnitude)")
print("  - Defect configuration and local environment")
print("  - Electric field effects on emission rates")

# ============================================================================
# CAPACITANCE-DLTS SPECTRUM SIMULATION
# ============================================================================

# ===== CAPACITANCE-DLTS SPECTRUM SIMULATION =====
print("\n" + "="*70)
print("CAPACITANCE-DLTS SPECTRUM SIMULATION")
print("="*70)

# DLTS measurement parameters
V_reverse = -0.5  # Reverse bias voltage (V)
V_fill = 0.0      # Filling pulse voltage (V)
t_fill = 1e-3     # Filling pulse width (s)

# Rate windows for DLTS (typical lock-in frequencies)
rate_windows = [10, 50, 100, 500, 1000, 5000]  # Hz

# Temperature range for DLTS scan (K)
T_dlts = np.linspace(77, 400, 200)

print(f"\nDLTS measurement parameters:")
print(f"  Reverse bias: V_r = {V_reverse} V")
print(f"  Filling pulse: V_fill = {V_fill} V, width = {t_fill*1e3} ms")
print(f"  Rate windows: {rate_windows} Hz")
print(f"  Temperature scan: {T_dlts[0]:.0f}K to {T_dlts[-1]:.0f}K")

# Calculate junction capacitance
def junction_capacitance(V_bias, N_a, N_d, eps_r, area=1e-4):
    """
    Calculate p-n junction capacitance in F/cm^2

    Parameters:
    V_bias: Applied bias voltage (V), negative for reverse bias
    N_a, N_d: Doping concentrations (cm^-3)
    eps_r: Relative permittivity
    area: Junction area (cm^2)
    """
    eps = eps_r * eps_0  # F/m
    N_a_SI = N_a * 1e6  # Convert to m^-3
    N_d_SI = N_d * 1e6

    # Built-in potential (use the calculated value)
    V_total = V_bi - V_bias  # Total potential across junction

    # Capacitance per unit area: C = sqrt(q*eps*N_a*N_d / (2*(N_a+N_d)*V_total))
    C_per_area = np.sqrt(q * eps * N_a_SI * N_d_SI / (2 * (N_a_SI + N_d_SI) * abs(V_total)))

    # Convert to F/cm^2
    C_per_area_cm2 = C_per_area * 1e-4

    return C_per_area_cm2 * area  # Total capacitance (F)

# Capacitance at reverse bias (equilibrium)
C_reverse = junction_capacitance(V_reverse, N_a_AlInAs, N_d_InP, eps_r_InP)

print(f"\nJunction capacitance at V = {V_reverse}V: C = {C_reverse*1e12:.2f} pF")

# DLTS signal calculation
def dlts_signal(T, E_a, sigma, m_eff, N_trap, rate_window):
    """
    Calculate DLTS signal amplitude (ΔC) for given temperature and rate window

    The DLTS signal peaks when emission rate matches the rate window:
    e_n ≈ rate_window

    Parameters:
    T: Temperature (K)
    E_a: Activation energy (eV)
    sigma: Capture cross-section (cm^2)
    m_eff: Effective mass
    N_trap: Trap concentration (cm^-3)
    rate_window: DLTS rate window (Hz)
    """
    e_n = emission_rate(T, E_a, sigma, m_eff)

    # DLTS signal is proportional to trap concentration and has Gaussian-like peak
    # Peak occurs when e_n = rate_window
    # Signal amplitude: ΔC/C = N_trap / (2 * N_doping)

    # For standard rate window analysis: S = ΔC * exp(-(ln(e_n/rate_window))^2 / (2*σ_peak^2))
    sigma_peak = 0.5  # Width of DLTS peak (adjustable parameter)

    if e_n > 0:
        peak_factor = np.exp(-((np.log(e_n / rate_window))**2) / (2 * sigma_peak**2))
    else:
        peak_factor = 0

    # Signal amplitude proportional to trap concentration
    delta_C_C = N_trap / (N_d_InP + N_a_AlInAs)  # Normalized capacitance change

    signal = delta_C_C * peak_factor * C_reverse  # Absolute capacitance change (F)

    return signal

# Calculate DLTS spectra for both traps at different rate windows
fig_dlts, (ax_dlts1, ax_dlts2) = plt.subplots(2, 1, figsize=(14, 12))

# ==== PLOT 1: DLTS Spectra at Multiple Rate Windows ====
colors = plt.cm.viridis(np.linspace(0, 1, len(rate_windows)))

for i, rate_win in enumerate(rate_windows):
    # S donor DLTS signal
    signal_S = np.array([dlts_signal(T, E_a_S, sigma_S, m_eff_InP, N_S_InP, rate_win)
                        for T in T_dlts])

    # Fe acceptor DLTS signal
    signal_Fe = np.array([dlts_signal(T, E_a_Fe, sigma_Fe, m_eff_h_AlInAs, N_Fe, rate_win)
                         for T in T_dlts])

    # Total DLTS signal (sum of both traps)
    signal_total = signal_S + signal_Fe

    # Convert to pF for plotting
    ax_dlts1.plot(T_dlts, signal_total * 1e12, linewidth=2.5, color=colors[i],
                 label=f'{rate_win} Hz')

    # Mark peak positions
    if np.max(signal_S) > 1e-15:
        peak_idx_S = np.argmax(signal_S)
        ax_dlts1.plot(T_dlts[peak_idx_S], signal_S[peak_idx_S] * 1e12, 'go',
                     markersize=6, alpha=0.7)

    if np.max(signal_Fe) > 1e-15:
        peak_idx_Fe = np.argmax(signal_Fe)
        ax_dlts1.plot(T_dlts[peak_idx_Fe], signal_Fe[peak_idx_Fe] * 1e12, 'o',
                     color='purple', markersize=6, alpha=0.7)

ax_dlts1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax_dlts1.set_xlabel('Temperature (K)', fontsize=12, fontweight='bold')
ax_dlts1.set_ylabel('DLTS Signal ΔC (pF)', fontsize=12, fontweight='bold')
ax_dlts1.set_title('Capacitance-DLTS Spectra at Different Rate Windows',
                   fontsize=14, fontweight='bold')
ax_dlts1.legend(title='Rate Window', fontsize=10, loc='best', ncol=2)
ax_dlts1.grid(True, alpha=0.3)
ax_dlts1.set_xlim([75, 400])

# Add trap identification labels
ax_dlts1.text(120, ax_dlts1.get_ylim()[1] * 0.8,
             'S donor\n(shallow)', ha='center', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
ax_dlts1.text(320, ax_dlts1.get_ylim()[1] * 0.8,
             'Fe acceptor\n(deep level)', ha='center', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='plum', alpha=0.7))

# ==== PLOT 2: Arrhenius Plot from DLTS Peak Positions ====
# Extract peak temperatures for each rate window
T_peak_S = []
T_peak_Fe = []
rates_S = []
rates_Fe = []

for rate_win in rate_windows:
    # Calculate signals
    signal_S = np.array([dlts_signal(T, E_a_S, sigma_S, m_eff_InP, N_S_InP, rate_win)
                        for T in T_dlts])
    signal_Fe = np.array([dlts_signal(T, E_a_Fe, sigma_Fe, m_eff_h_AlInAs, N_Fe, rate_win)
                         for T in T_dlts])

    # Find peak positions
    if np.max(signal_S) > 1e-15:
        peak_idx_S = np.argmax(signal_S)
        T_peak_S.append(T_dlts[peak_idx_S])
        rates_S.append(rate_win)

    if np.max(signal_Fe) > 1e-15:
        peak_idx_Fe = np.argmax(signal_Fe)
        T_peak_Fe.append(T_dlts[peak_idx_Fe])
        rates_Fe.append(rate_win)

# Convert to arrays
T_peak_S = np.array(T_peak_S)
T_peak_Fe = np.array(T_peak_Fe)
rates_S = np.array(rates_S)
rates_Fe = np.array(rates_Fe)

# Arrhenius plot: ln(e_n/T^2) vs 1000/T
if len(T_peak_S) > 2:
    inv_T_peak_S = 1000.0 / T_peak_S
    ln_e_T2_peak_S = np.log(rates_S / T_peak_S**2)

    ax_dlts2.plot(inv_T_peak_S, ln_e_T2_peak_S, 'go-', linewidth=3, markersize=10,
                 label='S donor (from DLTS peaks)')

    # Linear fit
    z_S_dlts = np.polyfit(inv_T_peak_S, ln_e_T2_peak_S, 1)
    p_S_dlts = np.poly1d(z_S_dlts)
    ax_dlts2.plot(inv_T_peak_S, p_S_dlts(inv_T_peak_S), 'g--', linewidth=2, alpha=0.5)

    E_a_extracted_S = -z_S_dlts[0] * k_B / q  # eV
    print(f"\nExtracted from S donor DLTS peaks:")
    print(f"  Activation energy: E_a = {E_a_extracted_S*1000:.2f} meV")
    print(f"  (Input value: {E_a_S*1000:.2f} meV)")

if len(T_peak_Fe) > 2:
    inv_T_peak_Fe = 1000.0 / T_peak_Fe
    ln_e_T2_peak_Fe = np.log(rates_Fe / T_peak_Fe**2)

    ax_dlts2.plot(inv_T_peak_Fe, ln_e_T2_peak_Fe, 'o-', color='purple',
                 linewidth=3, markersize=10, label='Fe acceptor (from DLTS peaks)')

    # Linear fit
    z_Fe_dlts = np.polyfit(inv_T_peak_Fe, ln_e_T2_peak_Fe, 1)
    p_Fe_dlts = np.poly1d(z_Fe_dlts)
    ax_dlts2.plot(inv_T_peak_Fe, p_Fe_dlts(inv_T_peak_Fe), 'm--', linewidth=2, alpha=0.5)

    E_a_extracted_Fe = -z_Fe_dlts[0] * k_B / q  # eV
    print(f"\nExtracted from Fe acceptor DLTS peaks:")
    print(f"  Activation energy: E_a = {E_a_extracted_Fe:.3f} eV")
    print(f"  (Input value: {E_a_Fe:.3f} eV)")

ax_dlts2.set_xlabel('1000/T (K$^{-1}$)', fontsize=12, fontweight='bold')
ax_dlts2.set_ylabel('ln(e$_n$/T$^2$) (s$^{-1}$K$^{-2}$)', fontsize=12, fontweight='bold')
ax_dlts2.set_title('Arrhenius Plot from DLTS Peak Analysis', fontsize=14, fontweight='bold')
ax_dlts2.legend(fontsize=11, loc='best')
ax_dlts2.grid(True, alpha=0.3)
ax_dlts2.invert_xaxis()

# Add text box with extracted parameters
info_text = "Extracted Parameters:\n"
if len(T_peak_S) > 2:
    info_text += f"S: E_a = {E_a_extracted_S*1000:.2f} meV\n"
if len(T_peak_Fe) > 2:
    info_text += f"Fe: E_a = {E_a_extracted_Fe:.3f} eV\n"

ax_dlts2.text(0.05, 0.95, info_text,
             transform=ax_dlts2.transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.show()

print("\n--- DLTS SPECTRUM ANALYSIS ---")
print(f"S donor (N_trap = {N_S_InP:.0e} cm⁻³):")
print(f"  DLTS peak temperatures: {T_peak_S} K")
print(f"  Corresponding rate windows: {rates_S} Hz")

print(f"\nFe acceptor (N_trap = {N_Fe:.0e} cm⁻³):")
print(f"  DLTS peak temperatures: {T_peak_Fe} K")
print(f"  Corresponding rate windows: {rates_Fe} Hz")

print("\n--- EXPERIMENTAL INTERPRETATION ---")
print("The DLTS spectrum shows:")
print("  1. Peak shift to higher T with increasing rate window (expected)")
print("  2. Peak amplitude proportional to trap concentration")
print("  3. Arrhenius analysis recovers the input activation energies")
print("\nThis demonstrates how DLTFS can identify and characterize deep levels!")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("\nAl metal contact:")
print(f"  Work function: W = {W_Al:.2f} eV")
print(f"  Fermi level: {E_F_Al:.2f} eV")

print("\nInP substrate (n-type, S-doped):")
print(f"  Band gap: {E_g_InP:.3f} eV")
print(f"  Electron affinity: {chi_InP:.3f} eV")
print(f"  S (sulfur) donor concentration: N_S = {N_S_InP:.0e} cm^-3")
print(f"  S donor level: E_c - 0.007 eV (shallow donor)")
print(f"  Total n-type doping: N_d = {N_d_InP:.0e} cm^-3")
print(f"  Fermi level (before contact): {E_f_InP:.3f} eV")

print("\nAl0.48In0.52As layer (p-type, Fe-doped):")
print(f"  Band gap: {E_g_AlInAs:.3f} eV")
print(f"  Electron affinity: {chi_AlInAs:.3f} eV")
print(f"  Fe concentration: {N_Fe:.0e} cm^-3")
print(f"  Effective acceptor doping: N_a = {N_a_AlInAs:.0e} cm^-3")
print(f"  Fermi level (before contact): {E_f_AlInAs:.3f} eV (pinned at Fe level)")
print(f"  Fe deep level: E_v + 0.4 eV")

print("\nBand offsets:")
print(f"  ΔE_c (conduction): {delta_Ec:.3f} eV ({delta_Ec*1000:.0f} meV)")
print(f"  ΔE_v (valence): {delta_Ev:.3f} eV ({delta_Ev*1000:.0f} meV)")

# Calculate Schottky barrier
Phi_B_Al_AlInAs = W_Al - chi_AlInAs  # Schottky barrier height
print("\nAl/Al0.48In0.52As Schottky contact:")
print(f"  Schottky barrier height: Φ_B = {Phi_B_Al_AlInAs:.3f} eV")
print(f"  Contact type: {'Ohmic' if Phi_B_Al_AlInAs < 0 else 'Schottky (rectifying)'}")

print("\nIn thermal equilibrium (p-n junction):")
print(f"  Built-in potential: V_bi = {V_bi:.3f} V")
print(f"  Depletion width in InP: W_n = {W_n_nm:.1f} nm")
print(f"  Depletion width in AlInAs: W_p = {W_p_nm:.1f} nm")
print(f"  Total depletion width: {W_n_nm + W_p_nm:.1f} nm")
print(f"  Maximum electric field: {E_max_kV_cm:.2f} kV/cm")
print(f"  Common Fermi level: {E_f_common:.3f} eV")
