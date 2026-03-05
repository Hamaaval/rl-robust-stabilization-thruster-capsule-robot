"""
TP37 X 向来流随机化（Small/Large 档，量化采样）。

说明：
- 每个 episode 为每个环境采样一个“机体系 X 方向的常值来流”（可选自适应上限）；
- 量化步长默认 0.002 m/s（0.2 cm/s），范围默认 Small：±0.02 m/s；
- 自适应上限用于确保 |vx_rel| 不超过 CFD 查表域（默认 0.06 m/s）。
"""

from typing import Optional, Tuple

import math
import torch


class XFlowRandomizer:
    def __init__(
        self,
        device: torch.device,
        max_base: float = 0.02,        # ±0.02 m/s (Small)
        quant_step: float = 0.002,     # 0.2 cm/s
        adaptive_cap: bool = True,
        safety_margin: float = 0.005,  # m/s
        cfd_surge_max: float = 0.06,
        cfd_other_max: float = 0.15,
    ) -> None:
        self.device = device
        self.max_base = float(max_base)
        self.quant_step = float(quant_step)
        self.adaptive_cap = bool(adaptive_cap)
        self.safety_margin = float(safety_margin)
        self._CFD_SURGE_MAX = float(cfd_surge_max)
        self._CFD_OTHER_MAX = float(cfd_other_max)
        # per-env body-fixed X flow (m/s)
        self.body_x = None  # lazily allocated by reset

    def ensure_capacity(self, num_envs: int) -> None:
        if self.body_x is None or self.body_x.numel() != num_envs:
            self.body_x = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        n_total = int(self.body_x.numel())
        if n_total == 0:
            return
        n = len(env_ids)
        amp = torch.rand((n,), device=self.device) * self.max_base
        if self.quant_step > 0.0:
            q = torch.tensor(self.quant_step, device=self.device)
            amp = torch.round(amp / q) * q
        amp = torch.clamp(amp, 0.0, self.max_base)
        sgn = torch.where(torch.rand((n,), device=self.device) < 0.5,
                          torch.tensor(-1.0, device=self.device),
                          torch.tensor(+1.0, device=self.device))
        self.body_x[env_ids] = sgn * amp

    def effective_flow_x(self, vx_body: float, env_index: int) -> float:
        """返回本步用于计算的有效来流（可能会因表域约束被临时缩小）。"""
        fx = float(self.body_x[env_index]) if self.body_x is not None else 0.0
        if self.adaptive_cap:
            adapt_max = max(0.0, self._CFD_SURGE_MAX - abs(vx_body) - self.safety_margin)
            cap = min(self.max_base, adapt_max)
            if cap < abs(fx):
                fx = math.copysign(cap, fx)
        return fx

    # 工具：相对速度 clamp（集中管理上限）
    def clamp_rel(self, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
        vx_c = max(-self._CFD_SURGE_MAX, min(self._CFD_SURGE_MAX, vx))
        vy_c = max(-self._CFD_OTHER_MAX, min(self._CFD_OTHER_MAX, vy))
        vz_c = max(-self._CFD_OTHER_MAX, min(self._CFD_OTHER_MAX, vz))
        return vx_c, vy_c, vz_c
