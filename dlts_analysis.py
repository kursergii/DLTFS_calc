"""
DLTS Analysis Tool

Calculates and visualizes Deep Level Transient Spectroscopy (DLTS) data
for semiconductor deep levels.

Input parameters:
    - E_a: Activation energy (eV)
    - sigma: Capture cross-section (cm²)
    - m_eff: Effective mass (m_e units)
    - N_trap: Trap concentration (cm⁻³)

Outputs:
    1. Emission rate vs temperature plot
    2. Arrhenius plot with linear fitting
    3. Capacitance-DLTS spectrum at specified rate window
"""

import numpy as np
import matplotlib.pyplot as plt

# ======================== PHYSICAL CONSTANTS ========================
q = 1.602e-19       # Elementary charge (C)
k_B = 1.381e-23     # Boltzmann constant (J/K)
m_e = 9.109e-31     # Electron mass (kg)
h = 6.626e-34       # Planck constant (J·s)
eps_0 = 8.854e-12   # Vacuum permittivity (F/m)

# ======================== INPUT PARAMETERS ========================
print("="*70)
print("DLTS ANALYSIS TOOL - MULTIPLE TRAP ANALYSIS")
print("="*70)

# Define multiple deep levels
# Format: (E_a, sigma, m_eff, N_trap, label, color)
# Note: E_a value will be automatically added to labels
traps_input = [
    (0.25, 1e-14, 0.45, 8e14, "Trap A", "green"),
    (0.4, 1e-12, 0.45, 1e15, "Fe in AlInAs", "purple"),
    (0.6, 1e-13, 0.45, 5e14, "Trap B", "red"),
]

# Automatically generate full names with E_a values
traps = [(E_a, sigma, m_eff, N_trap, f"{label} ({E_a:.2f} eV)", color)
         for E_a, sigma, m_eff, N_trap, label, color in traps_input]

# Semiconductor and junction parameters
N_doping = 5e16         # Background doping concentration (cm⁻³)
eps_r = 12.5            # Relative permittivity
V_reverse = -0.5        # Reverse bias voltage (V)
V_bi = 0.8              # Built-in potential (V)
junction_area = 1e-4    # Junction area (cm²)

# DLTS measurement parameters
single_rate_window = 1000  # Rate window (Hz)
dlts_peak_width = 0.5      # Gaussian peak width parameter

# Temperature range
T_min = 77              # Minimum temperature (K)
T_max = 400             # Maximum temperature (K)
T_points = 2000          # Number of temperature points

# Print input summary
print(f"\nInput Parameters:")
print(f"  Number of traps: {len(traps)}")
print(f"  Background doping: N_d = {N_doping:.2e} cm⁻³")
print(f"  Rate window: {single_rate_window} Hz")
print("\nTrap definitions:")
for i, (E_a, sigma, m_eff, N_trap, name, color) in enumerate(traps, 1):
    print(f"  {i}. {name}")
    print(f"     E_a = {E_a:.3f} eV, σ = {sigma:.2e} cm², "
          f"m* = {m_eff:.2f}m_e, N = {N_trap:.2e} cm⁻³")

# ======================== CORE PHYSICS FUNCTIONS ========================

def thermal_velocity(T, m_eff):
    """Calculate thermal velocity (cm/s)"""
    m_star = m_eff * m_e
    v_th = np.sqrt(3 * k_B * T / m_star)  # m/s
    return v_th * 100  # Convert to cm/s


def effective_density_of_states(T, m_eff):
    """Calculate effective density of states (cm⁻³)"""
    m_star = m_eff * m_e
    N_c = 2 * (2 * np.pi * m_star * k_B * T / h**2)**(3/2)  # m⁻³
    return N_c * 1e-6  # Convert to cm⁻³


def emission_rate(T, E_a, sigma, m_eff):
    """
    Calculate carrier emission rate (s⁻¹) using Arrhenius relation.

    e_n = σ × v_th × N_c × exp(-E_a / k_B T)

    Parameters:
        T: Temperature (K) - scalar or array
        E_a: Activation energy (eV)
        sigma: Capture cross-section (cm²)
        m_eff: Effective mass (m_e units)

    Returns:
        Emission rate (s⁻¹)
    """
    v_th = thermal_velocity(T, m_eff)
    N_c = effective_density_of_states(T, m_eff)
    E_a_J = E_a * q  # Convert eV to Joules
    return sigma * v_th * N_c * np.exp(-E_a_J / (k_B * T))


def junction_capacitance(V_bias, V_bi, N_doping, eps_r, area):
    """
    Calculate one-sided abrupt junction capacitance (F).

    C = A × sqrt(q × ε × N / (2 × V_total))

    Parameters:
        V_bias: Applied bias (V), negative for reverse bias
        V_bi: Built-in potential (V)
        N_doping: Doping concentration (cm⁻³)
        eps_r: Relative permittivity
        area: Junction area (cm²)

    Returns:
        Capacitance (F)
    """
    eps = eps_r * eps_0
    N_doping_SI = N_doping * 1e6  # Convert to m⁻³
    V_total = V_bi - V_bias

    C_per_area = np.sqrt(q * eps * N_doping_SI / (2 * abs(V_total)))  # F/m²
    C_per_area_cm2 = C_per_area * 1e-4  # F/cm²

    return C_per_area_cm2 * area


def dlts_signal(T, E_a, sigma, m_eff, N_trap, N_doping, C_junction,
                rate_window, peak_width=0.5):
    """
    Calculate DLTS signal amplitude ΔC (F).

    Signal peaks when emission rate matches the rate window frequency.
    Gaussian peak shape: exp(-[ln(e_n/f)]² / (2σ²))

    Parameters:
        T: Temperature (K) - scalar or array
        E_a: Activation energy (eV)
        sigma: Capture cross-section (cm²)
        m_eff: Effective mass (m_e units)
        N_trap: Trap concentration (cm⁻³)
        N_doping: Background doping (cm⁻³)
        C_junction: Junction capacitance (F)
        rate_window: DLTS rate window (Hz)
        peak_width: Gaussian peak width parameter

    Returns:
        DLTS signal ΔC (F)
    """
    e_n = emission_rate(T, E_a, sigma, m_eff)

    # Gaussian peak factor (peaks when e_n = rate_window)
    peak_factor = np.exp(-((np.log(e_n / rate_window))**2) / (2 * peak_width**2))

    # Signal amplitude proportional to trap concentration
    delta_C_C = N_trap / (2 * N_doping)

    return delta_C_C * peak_factor * C_junction


def get_fitting_range(E_a):
    """
    Determine appropriate temperature range for Arrhenius fitting.

    Returns temperature mask based on activation energy.
    Uses wider ranges centered around the DLTS peak region.
    """
    if E_a < 0.1:
        return (100, 220)  # Shallow level
    elif E_a < 0.3:
        return (120, 250)  # Intermediate-shallow
    elif E_a < 0.45:
        return (180, 320)  # Intermediate
    elif E_a < 0.55:
        return (200, 350)  # Deep
    else:
        return (250, 380)  # Very deep


def capacitance_transient(t, T, E_a, sigma, m_eff, N_trap, N_doping, C0):
    """
    Calculate capacitance transient C(t) after filling pulse.

    C(t) = C0 + ΔC × exp(-e_n × t)

    Parameters:
        t: Time array (s)
        T: Temperature (K)
        E_a: Activation energy (eV)
        sigma: Capture cross-section (cm²)
        m_eff: Effective mass (m_e units)
        N_trap: Trap concentration (cm⁻³)
        N_doping: Background doping (cm⁻³)
        C0: Steady-state capacitance (F)

    Returns:
        C(t): Capacitance vs time (F)
    """
    e_n = emission_rate(T, E_a, sigma, m_eff)
    delta_C = C0 * N_trap / (2 * N_doping)  # Capacitance change amplitude

    return C0 + delta_C * np.exp(-e_n * t)


# ======================== CALCULATIONS ========================

# Temperature array
T_range = np.linspace(T_min, T_max, T_points)
inv_T = 1000.0 / T_range  # For Arrhenius plots

# Calculate emission rates for all traps
emission_rates = [emission_rate(T_range, *trap[:3]) for trap in traps]

# Calculate junction capacitance
C_junction = junction_capacitance(V_reverse, V_bi, N_doping, eps_r, junction_area)

print(f"\nJunction capacitance at V = {V_reverse}V: C = {C_junction*1e12:.2f} pF")

# Predict DLTS peak temperatures
print(f"\nPredicted DLTS peak temperatures ({single_rate_window} Hz):")
for i, trap in enumerate(traps):
    peak_temp = T_range[np.argmin(np.abs(emission_rates[i] - single_rate_window))]
    print(f"  {trap[4]}: {peak_temp:.0f} K")

# ======================== PLOT 1: EMISSION RATE VS TEMPERATURE ========================
print("\nGenerating plots...")

fig1, ax1 = plt.subplots(figsize=(12, 8))

# Plot emission rates
for i, trap in enumerate(traps):
    E_a, sigma, m_eff, N_trap, name, color = trap
    ax1.semilogy(T_range, emission_rates[i], linewidth=3, color=color,
                 label=f'{name}\nσ = {sigma:.0e} cm²')

# Highlight typical DLTS rate window range
ax1.axhspan(1e2, 1e4, alpha=0.15, color='yellow',
            label='Typical DLTS\nrate window')

# Mark characteristic temperatures at specific emission rates
for i, trap in enumerate(traps):
    color = trap[5]
    for rate in [1e2, 1e3, 1e4]:
        idx = np.argmin(np.abs(emission_rates[i] - rate))
        if emission_rates[i][idx] > 1e-10:
            ax1.plot(T_range[idx], rate, 'o', color=color,
                    markersize=8, alpha=0.7)
            if rate == 1e3:  # Label only at 1 kHz
                ax1.text(T_range[idx], rate*2, f'{T_range[idx]:.0f}K',
                        ha='center', fontsize=9, color=color, fontweight='bold')

ax1.set_xlabel('Temperature (K)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Emission Rate $e_n$ (s$^{-1}$)', fontsize=14, fontweight='bold')
ax1.set_title('Emission Rate vs Temperature\nMultiple Deep Levels',
              fontsize=16, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.grid(True, alpha=0.3, which='both')
ax1.set_xlim([T_min, T_max])
ax1.set_ylim([1e-5, 1e12])

plt.tight_layout()
plt.savefig('emission_rate_vs_temperature.png', dpi=300, bbox_inches='tight')
print("  Saved: emission_rate_vs_temperature.png")

# ======================== PLOT 2: ARRHENIUS PLOT ========================

fig2, ax2 = plt.subplots(figsize=(12, 8))

extracted_energies = []

for i, trap in enumerate(traps):
    E_a, sigma, m_eff, N_trap, name, color = trap
    ln_e_T2 = np.log(emission_rates[i] / T_range**2)

    # Plot Arrhenius curve
    ax2.plot(inv_T, ln_e_T2, linewidth=3, color=color,
             label=f'{name}: $E_a$ = {E_a:.3f} eV')

    # Linear fit in appropriate temperature range
    T_min_fit, T_max_fit = get_fitting_range(E_a)
    mask = (T_range >= T_min_fit) & (T_range <= T_max_fit)

    coeffs = np.polyfit(inv_T[mask], ln_e_T2[mask], 1)
    fit_line = np.poly1d(coeffs)
    ax2.plot(inv_T[mask], fit_line(inv_T[mask]), '--',
             linewidth=2, color=color, alpha=0.6)

    # Extract activation energy from slope
    # Since x-axis is 1000/T, slope = -E_a/(k_B × 1000)
    # Therefore: E_a = -slope × k_B × 1000
    E_a_extracted = -coeffs[0] * k_B * 1000 / q  # Convert to eV
    extracted_energies.append(E_a_extracted)

# Add results text box
info_text = 'Extracted $E_a$ from slopes:\n'
for i, trap in enumerate(traps):
    E_a = trap[0]
    name = trap[4].split('(')[0].strip()
    error = abs(extracted_energies[i] - E_a) / E_a * 100
    info_text += f'{name}: {extracted_energies[i]:.3f} eV ({error:.1f}%)\n'

ax2.text(0.05, 0.95, info_text, transform=ax2.transAxes,
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

ax2.set_xlabel('1000/T (K$^{-1}$)', fontsize=14, fontweight='bold')
ax2.set_ylabel('ln($e_n$/T$^2$) (s$^{-1}$K$^{-2}$)', fontsize=14, fontweight='bold')
ax2.set_title('Arrhenius Plot\nMultiple Deep Levels',
              fontsize=16, fontweight='bold')
ax2.legend(fontsize=11, loc='best')
ax2.grid(True, alpha=0.3)
ax2.invert_xaxis()  # Higher temperature on left

plt.tight_layout()
plt.savefig('arrhenius_plot.png', dpi=300, bbox_inches='tight')
print("  Saved: arrhenius_plot.png")

# ======================== PLOT 3: CAPACITANCE-DLTS SPECTRUM ========================

fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(14, 14))

# Calculate DLTS signals
signal_total = np.zeros_like(T_range)
individual_signals = []
peak_positions = []

for trap in traps:
    E_a, sigma, m_eff, N_trap, name, color = trap
    signal = dlts_signal(T_range, E_a, sigma, m_eff, N_trap, N_doping,
                        C_junction, single_rate_window, dlts_peak_width)
    signal_total += signal
    individual_signals.append(signal)

    # Find peak position
    peak_idx = np.argmax(signal)
    peak_positions.append((T_range[peak_idx], signal[peak_idx]))

# Top panel: DLTS spectrum
ax3a.plot(T_range, signal_total * 1e12, linewidth=4, color='black',
          label=f'Total @ {single_rate_window} Hz', zorder=10)

for i, trap in enumerate(traps):
    color, name = trap[5], trap[4]
    ax3a.plot(T_range, individual_signals[i] * 1e12, '--',
             linewidth=2.5, color=color, alpha=0.8, label=name)

    # Mark peak
    T_peak, signal_peak = peak_positions[i]
    ax3a.plot(T_peak, signal_peak * 1e12, 'o', color=color,
             markersize=10, alpha=0.9, zorder=5)
    ax3a.text(T_peak, signal_peak * 1e12 * 1.15, f'{T_peak:.0f}K',
             ha='center', fontsize=9, color=color, fontweight='bold')

ax3a.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax3a.set_xlabel('Temperature (K)', fontsize=13, fontweight='bold')
ax3a.set_ylabel('DLTS Signal ΔC (pF)', fontsize=13, fontweight='bold')
ax3a.set_title(f'Capacitance-DLTS Spectrum @ {single_rate_window} Hz\n'
               'Multiple Deep Levels', fontsize=15, fontweight='bold')
ax3a.legend(fontsize=10, loc='best')
ax3a.grid(True, alpha=0.3)
ax3a.set_xlim([T_min, T_max])

# Add measurement parameters
params_text = (f'$N_d$ = {N_doping:.0e} cm$^{{-3}}$\n'
               f'$V_r$ = {V_reverse} V\n'
               f'Rate = {single_rate_window} Hz')
ax3a.text(0.98, 0.97, params_text, transform=ax3a.transAxes,
          fontsize=10, verticalalignment='top', horizontalalignment='right',
          bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# Bottom panel: Arrhenius plot with measurement points marked
for i, trap in enumerate(traps):
    E_a, sigma, m_eff, N_trap, name, color = trap
    ln_e_T2 = np.log(emission_rates[i] / T_range**2)

    ax3b.plot(inv_T, ln_e_T2, linewidth=3, color=color,
             label=f'{name}: $E_a$ = {E_a:.3f} eV')

    # Mark measurement point (where e_n = rate_window)
    idx_measurement = np.argmin(np.abs(emission_rates[i] - single_rate_window))
    ax3b.plot(inv_T[idx_measurement], ln_e_T2[idx_measurement], 'o',
             color=color, markersize=12, markeredgewidth=2,
             markeredgecolor='black', zorder=10)

    # Add fitting line
    T_min_fit, T_max_fit = get_fitting_range(E_a)
    mask = (T_range >= T_min_fit) & (T_range <= T_max_fit)
    coeffs = np.polyfit(inv_T[mask], ln_e_T2[mask], 1)
    fit_line = np.poly1d(coeffs)
    ax3b.plot(inv_T[mask], fit_line(inv_T[mask]), '--',
             linewidth=2, color=color, alpha=0.6)

ax3b.set_xlabel('1000/T (K$^{-1}$)', fontsize=13, fontweight='bold')
ax3b.set_ylabel('ln($e_n$/T$^2$) (s$^{-1}$K$^{-2}$)', fontsize=13, fontweight='bold')
ax3b.set_title('Arrhenius Plot: Theoretical Emission Rates\n'
               '(Markers show DLTS measurement points)',
               fontsize=15, fontweight='bold')
ax3b.legend(fontsize=10, loc='best')
ax3b.grid(True, alpha=0.3)
ax3b.invert_xaxis()

plt.tight_layout()
plt.savefig('capacitance_dlts_spectra.png', dpi=300, bbox_inches='tight')
print("  Saved: capacitance_dlts_spectra.png")

# ======================== PLOT 4: PEAK TEMPERATURE VS RATE WINDOW ========================

fig4, ax4 = plt.subplots(figsize=(12, 8))

# Define rate window range: 0.1 Hz to 100 kHz
rate_windows_scan = np.logspace(-1, 5, 100)  # 0.1 to 100,000 Hz

# For each trap, find peak temperature at each rate window
for i, trap in enumerate(traps):
    E_a, sigma, m_eff, N_trap, name, color = trap
    peak_temps = []

    for rate_win in rate_windows_scan:
        # Find temperature where emission rate equals rate window
        idx_peak = np.argmin(np.abs(emission_rates[i] - rate_win))
        peak_temps.append(T_range[idx_peak])

    # Plot peak temperature vs rate window
    ax4.semilogx(rate_windows_scan, peak_temps, linewidth=3,
                 color=color, label=name, marker='o', markersize=4,
                 markevery=10)

    # Mark the current measurement rate window
    idx_current = np.argmin(np.abs(rate_windows_scan - single_rate_window))
    ax4.plot(single_rate_window, peak_temps[idx_current], 'o',
             color=color, markersize=12, markeredgewidth=2,
             markeredgecolor='black', zorder=10)

# Add vertical line for current rate window
ax4.axvline(x=single_rate_window, color='red', linestyle='--',
            linewidth=2, alpha=0.5,
            label=f'Current rate: {single_rate_window} Hz')

# Highlight typical DLTS measurement range
ax4.axvspan(10, 10000, alpha=0.1, color='yellow',
            label='Typical DLTS range')

ax4.set_xlabel('Rate Window (Hz)', fontsize=14, fontweight='bold')
ax4.set_ylabel('Peak Temperature (K)', fontsize=14, fontweight='bold')
ax4.set_title('DLTS Peak Temperature vs Rate Window\n'
              'Temperature where e_n = Rate Window',
              fontsize=16, fontweight='bold')
ax4.legend(fontsize=11, loc='best')
ax4.grid(True, alpha=0.3, which='both')
ax4.set_xlim([0.1, 1e5])
ax4.set_ylim([T_min, T_max])

plt.tight_layout()
plt.savefig('peak_temperature_vs_rate_window.png', dpi=300, bbox_inches='tight')
print("  Saved: peak_temperature_vs_rate_window.png")

# ======================== PLOT 5: CAPACITANCE TRANSIENTS ========================

fig5, axes = plt.subplots(len(traps), 1, figsize=(14, 5*len(traps)))
if len(traps) == 1:
    axes = [axes]

# Time array from 1 µs to 10 s (logarithmic)
t_array = np.logspace(-6, 1, 1000)  # seconds

for idx, trap in enumerate(traps):
    E_a, sigma, m_eff, N_trap, name, color = trap
    ax = axes[idx]

    # Get peak temperature for this trap at current rate window
    T_peak = peak_positions[idx][0]

    # Find temperatures for half-maximum points
    # Half-maximum is where DLTS signal is 50% of peak
    peak_signal = individual_signals[idx].max()
    half_max_signal = peak_signal / 2

    # Find indices where signal crosses half maximum
    half_max_indices = np.where(individual_signals[idx] >= half_max_signal)[0]
    if len(half_max_indices) > 0:
        T_half_low = T_range[half_max_indices[0]]
        T_half_high = T_range[half_max_indices[-1]]
    else:
        T_half_low = T_peak - 20
        T_half_high = T_peak + 20

    # Find temperature between this peak and next peak (if exists)
    if idx < len(traps) - 1:
        T_next_peak = peak_positions[idx+1][0]
        T_between = (T_peak + T_next_peak) / 2
    else:
        T_between = T_peak + 50  # Just beyond this peak

    # Plot transients at different temperatures
    temperatures_to_plot = [
        (T_half_low, f'T = {T_half_low:.0f} K (Half-max low)', 'blue', '--'),
        (T_peak, f'T = {T_peak:.0f} K (Peak)', color, '-'),
        (T_half_high, f'T = {T_half_high:.0f} K (Half-max high)', 'orange', '--'),
        (T_between, f'T = {T_between:.0f} K (Between peaks)', 'gray', ':'),
    ]

    for T_sample, label, plot_color, linestyle in temperatures_to_plot:
        C_t = capacitance_transient(t_array, T_sample, E_a, sigma, m_eff,
                                    N_trap, N_doping, C_junction)
        ax.semilogx(t_array * 1e3, C_t * 1e12, linewidth=2.5,
                   color=plot_color, linestyle=linestyle, label=label)

    # Mark characteristic time constant at peak (τ = 1/e_n)
    e_n_peak = emission_rate(T_peak, E_a, sigma, m_eff)
    tau_peak = 1 / e_n_peak if e_n_peak > 0 else np.inf
    if tau_peak < 10:  # Only mark if within plot range
        ax.axvline(x=tau_peak * 1e3, color=color, linestyle=':',
                  linewidth=2, alpha=0.5, label=f'τ = {tau_peak*1e3:.2f} ms')

    ax.set_xlabel('Time (ms)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Capacitance (pF)', fontsize=13, fontweight='bold')
    ax.set_title(f'Capacitance Transient: {name}\n'
                f'E_a = {E_a:.2f} eV, σ = {sigma:.0e} cm²',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best', ncol=2)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim([t_array[0]*1e3, t_array[-1]*1e3])

    # Add info box
    info_box = (f'Rate window: {single_rate_window} Hz\n'
               f'Peak T: {T_peak:.1f} K\n'
               f'e_n(peak): {e_n_peak:.2e} s⁻¹\n'
               f'τ(peak): {tau_peak*1e3:.2f} ms')
    ax.text(0.02, 0.98, info_box, transform=ax.transAxes,
           fontsize=9, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('capacitance_transients.png', dpi=300, bbox_inches='tight')
print("  Saved: capacitance_transients.png")

# ======================== SUMMARY OUTPUT ========================
print("\n" + "="*70)
print("SUMMARY OF RESULTS")
print("="*70)

print(f"\n{len(traps)} Deep Levels Analyzed:")
for i, trap in enumerate(traps, 1):
    E_a, sigma, m_eff, N_trap, name, color = trap

    print(f"\n{i}. {name}")
    print(f"  Input: E_a = {E_a:.3f} eV, σ = {sigma:.2e} cm², "
          f"N_trap = {N_trap:.2e} cm⁻³")

    print(f"  Emission Rates:")
    print(f"    At  77K: e_n = {emission_rate(77, E_a, sigma, m_eff):.2e} s⁻¹")
    print(f"    At 200K: e_n = {emission_rate(200, E_a, sigma, m_eff):.2e} s⁻¹")
    print(f"    At 300K: e_n = {emission_rate(300, E_a, sigma, m_eff):.2e} s⁻¹")
    print(f"    At 400K: e_n = {emission_rate(400, E_a, sigma, m_eff):.2e} s⁻¹")

    T_peak, signal_peak = peak_positions[i-1]
    print(f"  DLTS Peak at {single_rate_window} Hz:")
    print(f"    Temperature: {T_peak:.1f} K")
    print(f"    Signal: {signal_peak*1e12:.2f} pF")

    error = abs(extracted_energies[i-1] - E_a) / E_a * 100
    print(f"  Extracted Activation Energy:")
    print(f"    From Arrhenius plot: {extracted_energies[i-1]:.3f} eV "
          f"(error: {error:.1f}%)")

print("\n" + "="*70)
print("Analysis complete! All plots saved.")
print("="*70)

# Display all plots
plt.show()
