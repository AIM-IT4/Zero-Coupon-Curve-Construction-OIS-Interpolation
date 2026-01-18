from ois_bootstrapper import OISCurveBootstrapper, Deposit, OISSwap
import numpy as np

def main():
    print("==========================================================================")
    print("   Industry-Grade Project 1: OIS Curve Construction & Risk Analysis")
    print("==========================================================================")
    
    # --- 1. Define Market Instruments (OOP Style) ---
    instruments = [
        Deposit("Dep 1D", 1, 0.0050),
        Deposit("Dep 1W", 7, 0.0051),
        Deposit("Dep 1M", 30, 0.0052),
        OISSwap("Swap 3M", 0.25, 0.0055),
        OISSwap("Swap 6M", 0.50, 0.0060),
        OISSwap("Swap 1Y", 1.00, 0.0070),
        OISSwap("Swap 2Y", 2.00, 0.0085),
        OISSwap("Swap 5Y", 5.00, 0.0120),
        OISSwap("Swap 10Y", 10.0, 0.0150),
    ]
    
    # --- 2. Initialize and Bootstrap ---
    print("\n[STEP 1] Bootstrapping Curve with Cubic Spline Interpolation...")
    engine = OISCurveBootstrapper(instruments)
    engine.bootstrap()
    
    print(f"{'Maturity':<10} {'Zero Rate':<15} {'Discount Factor':<15}")
    print("-" * 40)
    for inst in instruments:
        zero = engine.get_zero_rate(inst.maturity)
        df = engine.get_discount_factor(inst.maturity)
        print(f"{inst.maturity:<10.4f} {zero:<15.4%} {df:<15.6f}")

    # --- 3. Stability Analysis ---
    print("\n[STEP 2] Curve Stability Analysis")
    roughness = engine.calculate_roughness()
    print(f"-> Curve Roughness Score (2nd Derivative Energy): {roughness:.4f}")
    if roughness < 0.1:
        print("-> STATUS: EXCELLENT (Very Smooth)")
    elif roughness < 1.0:
        print("-> STATUS: GOOD (Acceptable)")
    else:
        print("-> STATUS: WARNING (Jagged/Arbitrageable)")

    # --- 4. Sensitivity / Risk Engine (The Novelty) ---
    print("\n[STEP 3] Running Automated DV01 Engine (Grid Sensitivities)")
    print("   * Shows change in Zero Rate (bp) for a 1bp parallel shift in input quote *")
    
    jacobian = engine.calculate_dv01()
    
    # Print Jacobian Matrix
    headers = [1.0, 2.0, 5.0, 10.0]
    col_width = 12
    
    # Header Row
    header_str = f"{'Input Inst':<15} | " + " | ".join([f"Impact @ {y}Y".center(col_width) for y in headers])
    print("\n" + header_str)
    print("-" * len(header_str))
    
    for name, impacts in jacobian.items():
        row_str = f"{name:<15} | "
        for y in headers:
            val = impacts.get(y, 0.0)
            # Format: Highlight significant impacts
            val_str = f"{val:+.2f} bp"
            if abs(val) > 0.9: val_str += " *" # Direct impact
            elif abs(val) > 0.1: val_str += "  " # Ripple effect
            else: val_str = "." # Negligible
            
            row_str += val_str.center(col_width) + " | "
        print(row_str)

    print("\n[INTERPRETATION]")
    print("1. Diagonal Dominance: Notice how 'Swap 5Y' mostly impacts the 5Y point (approx +1.00 bp).")
    print("2. Pollution/Ripple: 'Swap 5Y' also slightly pulls the 10Y point due to spline tension.")
    print("3. Local vs Global: Short-term rates decay quickly; Long-term rates affect the whole tail.")

if __name__ == "__main__":
    main()
