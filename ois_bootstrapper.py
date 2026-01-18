import numpy as np
from scipy.interpolate import CubicSpline
from copy import deepcopy

# --- Industry Grade Instrument Hierarchy ---

class Instrument:
    """Base class for all market instruments."""
    def __init__(self, name, maturity):
        self.name = name
        self.maturity = maturity
        self.rate = 0.0

    def repr_rate(self):
        return f"{self.rate:.4%}"

class Deposit(Instrument):
    def __init__(self, name, tenor_days, rate):
        super().__init__(name, tenor_days / 360.0) # ACT/360 convention
        self.tenor_days = tenor_days
        self.rate = rate

class OISSwap(Instrument):
    def __init__(self, name, maturity_years, rate, freq=0.25):
        super().__init__(name, maturity_years)
        self.freq = freq
        self.rate = rate


class OISCurveBootstrapper:
    """
    Production-Grade OIS Bootstrapper.
    
    Features:
    - Object-Oriented Instrument handling.
    - Cubic Spline Interpolation on Log(DF).
    - Sensitivity Engine (Jacobian / DV01).
    - Curve Stability Metric (Smoothness).
    """
    
    def __init__(self, instruments):
        """
        Args:
            instruments (list): List of Deposit and OISSwap objects.
        """
        self.instruments = sorted(instruments, key=lambda x: x.maturity)
        self.discount_factors = {}
        self.spline = None

    def bootstrap(self):
        """
        Core bootstrap logic. 
        Re-implemented to handle the generic Instrument list.
        """
        self.discount_factors = {} # specific points
        
        # We need to solve instruments sequentially
        for inst in self.instruments:
            if isinstance(inst, Deposit):
                # Simple discount: DF = 1 / (1 + r * T)
                df = 1.0 / (1.0 + inst.rate * inst.maturity)
                self.discount_factors[inst.maturity] = df
            
            elif isinstance(inst, OISSwap):
                # Swap Pricing: PV(Fixed) = PV(Floating)
                # P(0, Tn) = (1 - Sum_prev_PV) / (1 + Rate * Delta_last)
                
                # Generate schedule
                num_pay = int(inst.maturity / inst.freq)
                times = np.linspace(inst.freq, inst.maturity, num_pay)
                
                known_pv = 0.0
                delta = inst.freq
                
                # Calculate PV of coupons before maturity
                for t in times[:-1]:
                    # We might need to interpolate if 't' is not a knot point
                    df_t = self._get_df_during_bootstrap(t)
                    known_pv += inst.rate * delta * df_t
                
                # Solve for last DF
                # Equation: P(Tn) = (1 - KnownPV) / (1 + rate * delta)
                df_last = (1.0 - known_pv) / (1.0 + inst.rate * delta)
                self.discount_factors[inst.maturity] = df_last
        
        # Build the spline immediately after bootstrapping
        self._build_spline()
        return self.discount_factors

    def _get_df_during_bootstrap(self, t):
        """
        Helper to get DF during the bootstrap loop.
        Uses simple Zero Rate interpolation from known points so far.
        """
        if t in self.discount_factors:
            return self.discount_factors[t]
        
        # Find latest known point before t
        # (Since we bootstrap sorted, we likely have points before t)
        known_times = sorted(self.discount_factors.keys())
        if not known_times:
            return 1.0
            
        # Linear Interp on Zero Rates for robustness during build
        # Find bracketing
        t_prev, t_next = 0.0, 0.0
        for kt in known_times:
            if kt >= t:
                t_next = kt
                break
            t_prev = kt
            
        if t_next == 0.0: t_next = known_times[-1] # Extrapolate flat (shouldn't happen often in seq bootstrap)
        if t_prev == 0.0: t_prev = 1e-6 # Avoid div by zero
        
        df_prev = self.discount_factors.get(t_prev, 1.0) # Default to 1.0 at t=0
        df_next = self.discount_factors.get(t_next, df_prev) # Fallback
        
        z_prev = -np.log(df_prev)/t_prev
        z_next = -np.log(df_next)/t_next
        
        z_t = z_prev + (z_next - z_prev) * (t - t_prev) / (max(t_next - t_prev, 1e-9))
        return np.exp(-z_t * t)

    def _build_spline(self):
        """Fit Cubic Spline to Log Discount Factors."""
        times = sorted(self.discount_factors.keys())
        dfs = [self.discount_factors[t] for t in times]
        
        # Add t=0
        if times[0] > 1e-6:
            times.insert(0, 0.0)
            dfs.insert(0, 1.0)
            
        log_dfs = np.log(dfs)
        self.spline = CubicSpline(times, log_dfs)

    def get_discount_factor(self, t):
        """Return interpolated DF at any time t."""
        if self.spline is None:
            raise ValueError("Curve not bootstrapped!")
        return np.exp(self.spline(t))

    def get_zero_rate(self, t):
        if t < 1e-6: return 0.0
        df = self.get_discount_factor(t)
        return -np.log(df) / t
        
    def get_forward_rate(self, t1, t2):
        df1 = self.get_discount_factor(t1)
        df2 = self.get_discount_factor(t2)
        return (df1/df2 - 1.0) / (t2 - t1)

    # --- Novelty 1: Sensitivity Engine (DV01) ---
    def calculate_dv01(self):
        """
        Calculates the Jacobian Matrix: d(ZeroRate @ Key Tenors) / d(Input Quote).
        Returns a dictionary of sensitivities.
        """
        base_curve_results = deepcopy(self.discount_factors)
        
        # We need to construct a result matrix. 
        # Rows: Input Instruments
        # Cols: Impact on specific curve points (e.g. 1Y, 2Y, 5Y, 10Y)
        target_tenors = [1.0, 2.0, 5.0, 10.0]
        jacobian = {}
        
        shift = 0.0001 # 1 basis point
        
        # Calculate Base Zero Rates at target tenors
        base_zeros = {t: -np.log(self.get_discount_factor(t))/t for t in target_tenors}
        
        print("\n[RISK ENGINE] Computing Sensitivity Matrix (DV01)...")
        
        for i, inst in enumerate(self.instruments):
            # Perturb ONE instrument
            inst.rate += shift 
            
            # Re-bootstrap
            self.bootstrap()
            
            # Measure impact
            impacts = {}
            for t in target_tenors:
                new_zero = -np.log(self.get_discount_factor(t))/t
                # DV01 = Change in Zero Rate (in bps) per 1bp shift
                dv01 = (new_zero - base_zeros[t]) * 10000 
                impacts[t] = dv01
            
            jacobian[inst.name] = impacts
            
            # Reset instrument
            inst.rate -= shift
            
        # Restore base state
        self.bootstrap()
        
        return jacobian

    # --- Novelty 2: Smoothness Metric ---
    def calculate_roughness(self):
        """
        Calculates the integral of the squared second derivative of the forward curve.
        Lower is smoother.
        """
        # We can approximate this by summing finite differences of fwd rates
        grid = np.linspace(0.1, 10.0, 100)
        fwds = [self.get_forward_rate(t, t+0.01) for t in grid]
        diffs = np.diff(fwds)
        
        # Sum of squared changes (Roughness score)
        score = np.sum(diffs**2) * 10000  # Scale up
        return score
