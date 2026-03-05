"""
Voltage→RPM→Thrust lookup utilities for TP37 vertical propulsors (static).

Step 1 (safe): provide generic 1D LUT + a PropulsorChain that composes
V→RPM and RPM→Thrust tables（纯静态查表，无一阶惯性/滞后）。
This file does NOT modify TP37 yet. It can be imported or executed to
sanity‑check interpolation against the provided tables.

Next steps (separate patches):
- Add a thin ThrustersLUT wrapper compatible with existing Thrusters.map_actions
- Add Hydra switches in TP37_task to swap in LUT path
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple, Optional
import csv

import torch


class Lut1D:
    """Monotonic 1D lookup with piecewise‑linear interpolation and clamping.

    - Stores data on a target device (CPU by default).
    - Accepts floats or torch.Tensor as query; returns tensor on same device.
    - If data is not strictly monotonic in x, enforces monotonicity by a
      cumulative max step (safe for mild measurement noise).
    """

    def __init__(
        self,
        x: Iterable[float],
        y: Iterable[float],
        device: Optional[torch.device] = None,
        enforce_monotonic: bool = True,
    ) -> None:
        xd = torch.as_tensor(list(x), dtype=torch.float32, device=device)
        yd = torch.as_tensor(list(y), dtype=torch.float32, device=device)
        if xd.numel() != yd.numel():
            raise ValueError("x and y must have same length")
        # sort by x ascending
        order = torch.argsort(xd)
        xd = xd[order]
        yd = yd[order]
        if enforce_monotonic and xd.numel() >= 2:
            # collapse equal/descending segments conservatively
            xd = torch.maximum(xd, torch.minimum(xd, xd.cummax(dim=0).values))
        self.x = xd
        self.y = yd
        self.device = self.x.device

    @staticmethod
    def from_csv(
        path: str,
        x_col: str,
        y_col: str,
        *,
        device: Optional[torch.device] = None,
        x_scale: float = 1.0,
        y_scale: float = 1.0,
        enforce_monotonic: bool = True,
    ) -> "Lut1D":
        xs: list[float] = []
        ys: list[float] = []
        with open(path, "r", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                if not row:
                    continue
                try:
                    xs.append(float(row[x_col]) * x_scale)
                    ys.append(float(row[y_col]) * y_scale)
                except Exception:
                    # skip invalid rows quietly
                    continue
        return Lut1D(xs, ys, device=device, enforce_monotonic=enforce_monotonic)

    def __call__(self, xq: torch.Tensor | float) -> torch.Tensor:
        if not torch.is_tensor(xq):
            xq = torch.tensor(xq, dtype=torch.float32, device=self.device)
        else:
            xq = xq.to(dtype=torch.float32, device=self.device)

        # clamp to table bounds
        xq_clamped = torch.clamp(xq, self.x[0], self.x[-1])
        # vectorized searchsorted
        idx = torch.searchsorted(self.x, xq_clamped)
        idx = torch.clamp(idx, 1, self.x.numel() - 1)
        x0 = self.x[idx - 1]
        x1 = self.x[idx]
        y0 = self.y[idx - 1]
        y1 = self.y[idx]
        t = (xq_clamped - x0) / torch.clamp(x1 - x0, min=1e-12)
        yq = y0 + t * (y1 - y0)
        return yq


@dataclass
class PropulsorChain:
    """Compose V→RPM and RPM→Thrust（静态查表，不含惯性）。"""

    v2rpm: Lut1D
    rpm2thrust: Lut1D
    device: Optional[torch.device] = None

    def __post_init__(self) -> None:
        self.device = self.device or self.v2rpm.device

    @staticmethod
    def from_tables(
        device: Optional[torch.device] = None,
    ) -> "PropulsorChain":
        """Build from the provided sample tables in the prompt.

        Tables (ascending):
        - RPM → Thrust(N)
        - Volt(V) → RPM
        """
        # RPM → Thrust (N)
        rpm = [
            1250, 2500, 3750, 5000, 6250, 7500, 8750, 10000, 11250, 12500, 13800,
        ]
        thrust = [
            1.54e-5, 9.47e-5, 2.52e-4, 4.90e-4, 8.03e-4,
            1.192e-3, 1.66e-3, 2.19e-3, 2.81e-3, 3.504e-3, 4.10e-3,
        ]
        rpm2t = Lut1D(rpm, thrust, device=device)

        # Volt → RPM
        volt = [2.10, 2.00, 1.75, 1.50, 1.25, 1.00, 0.75, 0.50]
        rpm_v = [13800, 12736, 11901, 10354, 8891.2, 7232.1, 4879.5, 3840]
        # Ensure ascending in x for LUT: sort by volt ascending
        # Lut1D sorts internally, so we can pass as is
        v2rpm = Lut1D(volt, rpm_v, device=device)
        # Note: PropulsorChain does not have a 'tau' parameter; return without it
        return PropulsorChain(v2rpm=v2rpm, rpm2thrust=rpm2t, device=device)

    def thrust_from_voltage(self, v_eff: torch.Tensor | float, dt: float = 0.0) -> torch.Tensor:
        """Return thrust (N) from effective voltage (V) via static LUT chain."""
        if not torch.is_tensor(v_eff):
            v_eff = torch.tensor(v_eff, dtype=torch.float32, device=self.device)
        else:
            v_eff = v_eff.to(dtype=torch.float32, device=self.device)

        rpm_now = self.v2rpm(v_eff)
        thrust = self.rpm2thrust(rpm_now)
        return thrust


if __name__ == "__main__":
    # Minimal self‑check: print a few interpolation samples
    dev = torch.device("cpu")
    chain = PropulsorChain.from_tables(device=dev)
    print("Volt  → RPM (interp):")
    for v in [2.1, 2.0, 1.5, 1.0, 0.6, 0.5, 0.4]:
        rpm = float(chain.v2rpm(v).item())
        tN = float(chain.rpm2thrust(rpm).item())
        print(f"  {v:4.2f} V -> {rpm:7.1f} rpm -> {tN:.6e} N")
    print("\nStatic thrust at 1.50 V:")
    print(float(chain.thrust_from_voltage(1.50).item()))
    # No dynamic response demo since we use static LUTs only.


# ----------------- ThrustersLUT (vertical pair only) -----------------
class ThrustersLUT:
    """Action→Voltage→Thrust using LUTs (two vertical pitch propulsors).

    - Computes effective voltage per side: V_eff = clamp(s_tot · (V0 ± k·a), 0, V_nom)
      where s_tot = s_env · s_boost. Voltage can be quantized to hardware steps
      (default 2.1V/100) before thrust lookup.
    - Compatible with existing Thrusters.map_actions(actions)->(left,right).
    """

    def __init__(
        self,
        *,
        device: torch.device,
        base_left: float,
        base_right: float,
        v_nom: float = 2.1,
        volt_action_gain: Optional[float] = 0.5,
        v2t_csv: Optional[str] = None,
        v2omega_csv: Optional[str] = None,
        omega2t_csv: Optional[str] = None,
        max_thrust: float = 0.0035,
        # Voltage quantization (hardware resolution), e.g. 2.1V/100=0.021V
        enable_quantization: bool = True,
        quant_steps: int = 100,
        # Optional per-step slew limit on final effective voltage (Volts per env-step)
        enable_slew_limit: bool = False,
        max_dV_per_step: float = 0.2,
        # Optional quantization hysteresis (Schmitt) to reduce boundary chatter
        enable_quant_hysteresis: bool = False,
        quant_hyst_half_step: float = 0.5,
    ) -> None:
        self.device = device
        self.v_nom = float(v_nom)
        self.k = float(volt_action_gain) if volt_action_gain is not None else 0.5
        self.max_thrust = float(max_thrust)
        # Separate environment degradation and boost factors
        self.s_env_L = 1.0
        self.s_env_R = 1.0
        self.s_boost_L = 1.0
        self.s_boost_R = 1.0
        # Back-compat total scale cache (only used if set_voltage_scale is called)
        self._scale_L_tot = 1.0
        self._scale_R_tot = 1.0
        self._last_VL = None
        self._last_VR = None
        # Efficiency (η) per side: scalar defaults; optional per-env tensors
        self._eta_L_scalar = 1.0
        self._eta_R_scalar = 1.0
        self._eta_L_t = None
        self._eta_R_t = None
        # Quantization
        self.enable_quant = bool(enable_quantization)
        self.quant_steps = max(1, int(quant_steps))
        self.v_step = (self.v_nom / self.quant_steps) if self.enable_quant else None
        # Slew limit configuration
        self.enable_slew_limit = bool(enable_slew_limit)
        self.max_dV_per_step = float(max(0.0, max_dV_per_step))
        # Quantization hysteresis configuration (disabled by default)
        self.enable_quant_hysteresis = bool(enable_quant_hysteresis)
        self.quant_hyst_half = float(max(0.0, quant_hyst_half_step))

        # Build mapping chain (prefer two-table if provided; else single; else built-in)
        if v2t_csv:
            self.v2t = Lut1D.from_csv(v2t_csv, x_col='volt', y_col='thrust_N', device=device)
            self.chain = None
            self._V_to_T = lambda v: self.v2t(v)
        else:
            if v2omega_csv and omega2t_csv:
                v2rpm = Lut1D.from_csv(v2omega_csv, x_col='volt', y_col='rpm', device=device)
                rpm2t = Lut1D.from_csv(omega2t_csv, x_col='rpm', y_col='thrust_N', device=device)
            else:
                chain = PropulsorChain.from_tables(device=device)
                v2rpm, rpm2t = chain.v2rpm, chain.rpm2thrust
            self.chain = PropulsorChain(v2rpm=v2rpm, rpm2thrust=rpm2t, device=device)
            self.v2t = None
            self._V_to_T = lambda v: self.chain.thrust_from_voltage(v)

        # Invert baseline voltages from baseline thrusts to preserve zero-torque baseline when a=0
        self.V0_L = self._invert_v_from_thrust(float(base_left))
        self.V0_R = self._invert_v_from_thrust(float(base_right))

    # ---- public helpers ----
    def set_voltage_scale(self, sL: float, sR: float) -> None:
        """Backward-compatible setter for total scale (s_tot per side).

        Sets internal cache used in map_actions if env/boost are not set explicitly.
        """
        self._scale_L_tot = float(max(0.0, sL))
        self._scale_R_tot = float(max(0.0, sR))

    def set_env_scale(self, sL_env: float, sR_env: float) -> None:
        self.s_env_L = float(max(0.0, sL_env))
        self.s_env_R = float(max(0.0, sR_env))

    def set_boost_scale(self, sL_boost: float, sR_boost: float) -> None:
        self.s_boost_L = float(max(0.0, sL_boost))
        self.s_boost_R = float(max(0.0, sR_boost))

    # Per-env (vector) scaling setters. When set, these take precedence over
    # scalar scales if their batch size matches the incoming action batch size.
    def set_env_scale_tensor(self, sL_env: torch.Tensor, sR_env: torch.Tensor) -> None:
        self._s_env_L_t = sL_env.detach().to(device=self.device, dtype=torch.float32).clone()
        self._s_env_R_t = sR_env.detach().to(device=self.device, dtype=torch.float32).clone()

    def set_boost_scale_tensor(self, sL_boost: torch.Tensor, sR_boost: torch.Tensor) -> None:
        self._s_boost_L_t = sL_boost.detach().to(device=self.device, dtype=torch.float32).clone()
        self._s_boost_R_t = sR_boost.detach().to(device=self.device, dtype=torch.float32).clone()

    # Efficiency (η) setters: scalar & per-env tensor
    def set_efficiency_scale(self, etaL: float, etaR: float) -> None:
        self._eta_L_scalar = float(max(0.0, etaL))
        self._eta_R_scalar = float(max(0.0, etaR))

    def set_efficiency_tensor(self, etaL: torch.Tensor, etaR: torch.Tensor) -> None:
        self._eta_L_t = etaL.detach().to(device=self.device, dtype=torch.float32).clone()
        self._eta_R_t = etaR.detach().to(device=self.device, dtype=torch.float32).clone()

    def get_voltage_pct(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._last_VL is None or self._last_VR is None:
            return torch.zeros(1, device=self.device), torch.zeros(1, device=self.device)
        pL = torch.clamp(self._last_VL / self.v_nom, 0.0, 1.0)
        pR = torch.clamp(self._last_VR / self.v_nom, 0.0, 1.0)
        return pL, pR

    def get_scales(self) -> Tuple[float, float, float, float, float, float]:
        """Return (s_env_L, s_boost_L, s_tot_L, s_env_R, s_boost_R, s_tot_R) using scalar values.

        Note: For per-env (vector) scales, prefer get_voltage_pct() for runtime signals
        and manage tensors via the set_*_tensor APIs.
        """
        s_tot_L = float(max(0.0, self.s_env_L * self.s_boost_L))
        s_tot_R = float(max(0.0, self.s_env_R * self.s_boost_R))
        return self.s_env_L, self.s_boost_L, s_tot_L, self.s_env_R, self.s_boost_R, s_tot_R

    # Compatibility torque helper (same signature as in basic Thrusters)
    @staticmethod
    def rxF_pitch_torque(
        left_thrust: torch.Tensor,
        right_thrust: torch.Tensor,
        left_pos_b: torch.Tensor,
        right_pos_b: torch.Tensor,
    ) -> torch.Tensor:
        lx = left_pos_b[:, 0]
        rx = right_pos_b[:, 0]
        tau_y = (-lx * left_thrust) + (-rx * right_thrust)
        return tau_y

    # ---- core API ----
    def map_actions(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = actions.view(-1).to(dtype=torch.float32, device=self.device)
        n = a.numel()
        # differential control around baseline (a in [-1,1])
        V_cmd_L = torch.full((n,), self.V0_L, device=self.device) + self.k * a
        V_cmd_R = torch.full((n,), self.V0_R, device=self.device) - self.k * a
        # total scale = env * boost, vectorized if per-env tensors were set
        s_tot_L, s_tot_R = self._current_total_scales(n)
        V_eff_L = s_tot_L * V_cmd_L
        V_eff_R = s_tot_R * V_cmd_R
        # quantize (optional) with optional hysteresis, then clamp to [0, V_nom]
        if self.enable_quant and (self.v_step is not None):
            # fractional step indices
            sL = torch.clamp(V_eff_L / self.v_step, 0.0, float(self.quant_steps))
            sR = torch.clamp(V_eff_R / self.v_step, 0.0, float(self.quant_steps))
            if self.enable_quant_hysteresis and hasattr(self, '_last_step_L') and (self._last_step_L is not None) and (self._last_step_L.numel() == n):
                keepL = torch.abs(sL - self._last_step_L) < self.quant_hyst_half
                stepL = torch.where(keepL, self._last_step_L, torch.round(sL))
            else:
                stepL = torch.round(sL)
            if self.enable_quant_hysteresis and hasattr(self, '_last_step_R') and (self._last_step_R is not None) and (self._last_step_R.numel() == n):
                keepR = torch.abs(sR - self._last_step_R) < self.quant_hyst_half
                stepR = torch.where(keepR, self._last_step_R, torch.round(sR))
            else:
                stepR = torch.round(sR)
            stepL = torch.clamp(stepL, 0.0, float(self.quant_steps))
            stepR = torch.clamp(stepR, 0.0, float(self.quant_steps))
            V_eff_L = stepL * self.v_step
            V_eff_R = stepR * self.v_step
        V_eff_L = torch.clamp(V_eff_L, 0.0, self.v_nom)
        V_eff_R = torch.clamp(V_eff_R, 0.0, self.v_nom)
        # Optional per-step slew limit on final effective voltage (skip per-env on first call)
        if self.enable_slew_limit and (self._last_VL is not None) and (self._last_VR is not None) and self.max_dV_per_step > 0.0:
            try:
                if self._last_VL.numel() == n and self._last_VR.numel() == n:
                    # Per-env: if previous is NaN (e.g., just reset), skip clamping for that env
                    prevL = torch.nan_to_num(self._last_VL, nan=V_eff_L)
                    prevR = torch.nan_to_num(self._last_VR, nan=V_eff_R)
                    lowerL = prevL - self.max_dV_per_step
                    upperL = prevL + self.max_dV_per_step
                    lowerR = prevR - self.max_dV_per_step
                    upperR = prevR + self.max_dV_per_step
                    V_eff_L = torch.max(lowerL, torch.min(upperL, V_eff_L))
                    V_eff_R = torch.max(lowerR, torch.min(upperR, V_eff_R))
            except Exception:
                pass
        # Cache for next step and for get_voltage_pct()
        self._last_VL = V_eff_L.clone()
        self._last_VR = V_eff_R.clone()
        if self.enable_quant and (self.v_step is not None):
            # cache last step indices for hysteresis
            if 'stepL' in locals():
                self._last_step_L = stepL.clone()
            else:
                self._last_step_L = torch.round(torch.clamp(V_eff_L / self.v_step, 0.0, float(self.quant_steps)))
            if 'stepR' in locals():
                self._last_step_R = stepR.clone()
            else:
                self._last_step_R = torch.round(torch.clamp(V_eff_R / self.v_step, 0.0, float(self.quant_steps)))
        # lookup thrust
        T_L = self._V_to_T(V_eff_L)
        T_R = self._V_to_T(V_eff_R)
        # apply efficiency η per side (vector if provided, else scalar)
        if self._eta_L_t is not None and self._eta_L_t.numel() == n:
            etaL = torch.clamp(self._eta_L_t, 0.0, 1.0)
        else:
            etaL = torch.full((n,), float(max(0.0, min(1.0, self._eta_L_scalar))), device=self.device, dtype=torch.float32)
        if self._eta_R_t is not None and self._eta_R_t.numel() == n:
            etaR = torch.clamp(self._eta_R_t, 0.0, 1.0)
        else:
            etaR = torch.full((n,), float(max(0.0, min(1.0, self._eta_R_scalar))), device=self.device, dtype=torch.float32)
        T_L = etaL * T_L
        T_R = etaR * T_R
        T_L = torch.clamp(T_L, 0.0, self.max_thrust)
        T_R = torch.clamp(T_R, 0.0, self.max_thrust)
        return T_L, T_R

    # Clear internal state for a subset of envs (per-episode reset)
    def clear_env_state(self, env_ids: torch.Tensor) -> None:
        try:
            if self._last_VL is not None and self._last_VL.numel() >= env_ids.numel():
                self._last_VL[env_ids] = float('nan')
            if self._last_VR is not None and self._last_VR.numel() >= env_ids.numel():
                self._last_VR[env_ids] = float('nan')
            if hasattr(self, '_last_step_L') and (self._last_step_L is not None) and self._last_step_L.numel() >= env_ids.numel():
                self._last_step_L[env_ids] = -1.0
            if hasattr(self, '_last_step_R') and (self._last_step_R is not None) and self._last_step_R.numel() >= env_ids.numel():
                self._last_step_R[env_ids] = -1.0
        except Exception:
            pass

    # ---- helpers ----
    def _current_total_scales(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-env total scales s_tot = s_env * s_boost as tensors of shape (n,).

        Supports any combination of scalar/tensor inputs: if a tensor isn't provided
        for one factor, its scalar value is broadcast.
        """
        # Compose left side
        s_env_L_vec = None
        s_boost_L_vec = None
        if hasattr(self, '_s_env_L_t') and self._s_env_L_t is not None and self._s_env_L_t.numel() == n:
            s_env_L_vec = self._s_env_L_t.to(self.device)
        if hasattr(self, '_s_boost_L_t') and self._s_boost_L_t is not None and self._s_boost_L_t.numel() == n:
            s_boost_L_vec = self._s_boost_L_t.to(self.device)
        if s_env_L_vec is None:
            s_env_L_vec = torch.full((n,), float(self.s_env_L), device=self.device, dtype=torch.float32)
        if s_boost_L_vec is None:
            s_boost_L_vec = torch.full((n,), float(self.s_boost_L), device=self.device, dtype=torch.float32)
        sL_vec = torch.clamp(s_env_L_vec * s_boost_L_vec, min=0.0)

        # Compose right side
        s_env_R_vec = None
        s_boost_R_vec = None
        if hasattr(self, '_s_env_R_t') and self._s_env_R_t is not None and self._s_env_R_t.numel() == n:
            s_env_R_vec = self._s_env_R_t.to(self.device)
        if hasattr(self, '_s_boost_R_t') and self._s_boost_R_t is not None and self._s_boost_R_t.numel() == n:
            s_boost_R_vec = self._s_boost_R_t.to(self.device)
        if s_env_R_vec is None:
            s_env_R_vec = torch.full((n,), float(self.s_env_R), device=self.device, dtype=torch.float32)
        if s_boost_R_vec is None:
            s_boost_R_vec = torch.full((n,), float(self.s_boost_R), device=self.device, dtype=torch.float32)
        sR_vec = torch.clamp(s_env_R_vec * s_boost_R_vec, min=0.0)

        return sL_vec, sR_vec

    # ---- internal ----
    def _invert_v_from_thrust(self, target_T: float, tol: float = 1e-7, iters: int = 50) -> float:
        lo, hi = 0.0, self.v_nom
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            Tm = float(self._V_to_T(torch.tensor(mid, device=self.device)).item())
            if Tm < target_T:
                lo = mid
            else:
                hi = mid
            if abs(hi - lo) < tol:
                break
        return 0.5 * (lo + hi)
