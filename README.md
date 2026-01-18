# Zero-Coupon Curve Construction & OIS Interpolation

## Project Overview
This project implements an **Industry-Grade OIS Discount Curve Bootstrapper** in Python. It goes beyond standard textbook implementations by including a **Risk Engine (DV01/Jacobian)** and **Curve Smoothness Metrics**, making it suitable for professional quantitative finance applications.

## Key Features
1.  **Object-Oriented Design**:
    *   Clean `Instrument` hierarchy (`Deposit`, `OISSwap`) for extensibility.
    *   Modular `OISCurveBootstrapper` class.

2.  **Advanced Interpolation**:
    *   **Cubic Spline on Log-Discount Factors**: Ensures $C^2$ continuity (smooth forward rates) and avoids negative forward rates in typical market conditions.

3.  **Risk Engine (The "Jacobian")**:
    *   Automated **DV01 Sensitivity Analysis**.
    *   Calculates the impact of a 1bp shift in *each* input instrument on *each* point of the curve.
    *   Demonstrates "Diagonal Dominance" for checking curve stability.

4.  **Stability Metrics**:
    *   **Roughness Score**: Quantifies the "energy" of the curve (integral of squared second derivative) to detect arbitrageable kinks.

## Usage
Run the main script to see the Bootstrapping, Stability Analysis, and Risk Report:

```bash
python main.py
```

## Sample Output
```text
[STEP 3] Running Automated DV01 Engine (Grid Sensitivities)

Input Inst      | Impact @ 1.0Y | Impact @ 2.0Y | Impact @ 5.0Y | Impact @ 10.0Y
--------------------------------------------------------------------------------
Swap 1Y         |  +1.00 bp *  |      .       |      .       |      .       | 
Swap 5Y         |      .       |      .       |  +1.04 bp *  |      .       | 
```

## Files
*   `ois_bootstrapper.py`: Core logic for bootstrapping and risk.
*   `main.py`: Driver script with market data and reporting.
*   `results.txt`: Output log of a successful run.
