# DLTFS_calc

Deep Level Transient Fourier Spectroscopy (DLTFS) Calculator for III-V semiconductor heterostructures.

## Overview

This project provides computational tools for analyzing deep level defects in semiconductor heterostructures using Deep Level Transient Spectroscopy (DLTS). It specifically models an **Al/Al₀.₄₈In₀.₅₂As/InP** heterostructure with:

- Aluminum (Al) Schottky contact
- Fe-doped Al₀.₄₈In₀.₅₂As layer (p-type, semi-insulating)
- S-doped InP substrate (n-type)

## Features

### Band Structure Analysis
- Temperature-dependent band gap calculation using Varshni equation
- Anderson model for heterojunction band alignment
- Band offset calculations (conduction and valence band)
- Schottky barrier height at metal-semiconductor interface

### Depletion Region Calculations
- Built-in potential for p-n heterojunction
- Depletion width in both semiconductor layers
- Maximum electric field at junction
- Voltage-dependent depletion width under bias

### Deep Level Analysis
- Emission rate vs. temperature calculations
- Arrhenius plot generation for activation energy extraction
- Support for multiple deep levels:
  - S donor in InP (shallow, ~7 meV)
  - Fe acceptor in AlInAs (deep, ~0.4 eV)

### DLTS Simulation
- Capacitance-DLTS spectrum simulation
- Multiple rate window analysis
- Peak temperature vs. rate window plots
- Capacitance transient calculations
- Arrhenius analysis for parameter extraction

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete heterostructure simulation with band diagrams and DLTS analysis |
| `dlts_analysis.py` | Modular DLTS analysis tool for multiple arbitrary traps |
| `dlts_analysis.ipynb` | Jupyter notebook version for interactive analysis |

## Installation

### Requirements
- Python 3.8+
- NumPy
- Matplotlib

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/DLTFS_calc.git
cd DLTFS_calc

# Install dependencies
pip install numpy matplotlib
```

## Usage

### Full Heterostructure Simulation
```bash
python main.py
```

This generates:
1. Band diagrams (before contact, equilibrium, under bias)
2. Emission rate vs. temperature plots
3. Arrhenius plots with linear fitting
4. DLTS spectra at multiple rate windows

### Custom DLTS Analysis
```bash
python dlts_analysis.py
```

Edit the `traps_input` list in `dlts_analysis.py` to define your own deep levels:

```python
traps_input = [
    # (E_a [eV], sigma [cm²], m_eff [m_e], N_trap [cm⁻³], label, color)
    (0.25, 1e-14, 0.45, 8e14, "Trap A", "green"),
    (0.4, 1e-12, 0.45, 1e15, "Fe in AlInAs", "purple"),
    (0.6, 1e-13, 0.45, 5e14, "Trap B", "red"),
]
```

## Physical Model

### Band Gap Calculation
The Al_xIn_(1-x)As band gap is calculated using the Varshni equation with bowing parameter:

```
E_g(x,T) = x·E_g(AlAs) + (1-x)·E_g(InAs) - C·x·(1-x) - α·T²/(T+β)
```

where C = 0.70 eV is the bowing parameter.

### Emission Rate
Carrier emission from deep levels follows the Arrhenius relation:

```
e_n = σ × v_th × N_c × exp(-E_a / k_B·T)
```

where:
- σ: capture cross-section
- v_th: thermal velocity
- N_c: effective density of states
- E_a: activation energy
- k_B: Boltzmann constant
- T: temperature

### DLTS Signal
The DLTS signal peaks when the emission rate matches the rate window frequency:

```
ΔC/C = (N_trap / 2N_doping) × exp(-[ln(e_n/f)]² / 2σ_peak²)
```

## Output Plots

The simulation generates the following plots:

1. **Band Diagrams**: Energy vs. position showing conduction band, valence band, Fermi level, and deep levels
2. **Emission Rate vs. Temperature**: Semi-log plot of emission rates
3. **Arrhenius Plot**: ln(e_n/T²) vs. 1000/T for activation energy extraction
4. **DLTS Spectra**: ΔC vs. temperature at various rate windows
5. **Peak Temperature vs. Rate Window**: Shows how DLTS peak shifts with measurement frequency
6. **Capacitance Transients**: C(t) curves at different temperatures

## Parameters

### Default Material Parameters

| Parameter | InP (n-type) | Al₀.₄₈In₀.₅₂As (p-type) |
|-----------|--------------|-------------------------|
| Band gap | 1.344 eV | 1.46 eV (calculated) |
| Electron affinity | 4.38 eV | 4.23 eV |
| Relative permittivity | 12.5 | 12.5 |
| Doping | 5×10¹⁶ cm⁻³ (S) | 1×10¹⁵ cm⁻³ (Fe) |

### Deep Level Parameters

| Level | Type | Activation Energy | Cross-section |
|-------|------|-------------------|---------------|
| S in InP | Shallow donor | 7 meV | 10⁻¹⁵ cm² |
| Fe in AlInAs | Deep acceptor | 0.4 eV | 10⁻¹⁴ cm² |

## References

1. Varshni, Y.P. (1967). "Temperature dependence of the energy gap in semiconductors." *Physica*, 34(1), 149-154.
2. Lang, D.V. (1974). "Deep-level transient spectroscopy: A new method to characterize traps in semiconductors." *J. Appl. Phys.*, 45, 3023.
3. Blood, P. & Orton, J.W. (1992). *The Electrical Characterization of Semiconductors: Majority Carriers and Electron States*. Academic Press.

## License

MIT License

## Contributing

Contributions are welcome. Please open an issue or submit a pull request.
