"""
TP37 推进器模块（动作映射 + r×F 工具）。

包含：
- 1 维 pitch 动作 → （左/右）推力的映射与限幅；
- r×F 力矩计算工具（仅 Z 向推力对俯仰 τy 的贡献：τy = -x·Fz）。

说明：
- 本模块不直接调用 gym 接口，便于在单元测试中独立验证；
- 任务中由 TP37_task 统一收集并一次性 apply 力/矩。
"""

from typing import Tuple

import torch


class Thrusters:
    def __init__(
        self,
        device: torch.device,
        base_left: float,
        base_right: float,
        max_thrust: float,
        pitch_gain: float = 0.0012,  # ±1.2 mN, same as zx1
    ) -> None:
        self.device = device
        self.base_left = float(base_left)
        self.base_right = float(base_right)
        self.max_thrust = float(max_thrust)
        self.pitch_gain = float(pitch_gain)

    # -------- 动作→推力映射 --------
    def map_actions(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map 1D pitch action to (left,right) thrust with clamp.

        actions: shape (N,1) or (N,), values in [-1,1]
        returns: (left_thrust, right_thrust) tensors of shape (N,)
        """
        a = actions.view(-1)
        pitch_thrust = a * self.pitch_gain  # ±1.2 mN
        left = torch.clamp(pitch_thrust + self._const(self.base_left, a), 0.0, self.max_thrust)
        right = torch.clamp(-pitch_thrust + self._const(self.base_right, a), 0.0, self.max_thrust)
        return left, right

    # -------- r×F 力矩工具 --------
    @staticmethod
    def rxF_pitch_torque(
        left_thrust: torch.Tensor,
        right_thrust: torch.Tensor,
        left_pos_b: torch.Tensor,
        right_pos_b: torch.Tensor,
    ) -> torch.Tensor:
        """计算两侧推进器对俯仰轴的力矩贡献（单位：N·m）。

        公式：τy = -x · Fz（每个推进器的力臂只取 x 分量，推力沿 +Z）。
        参数形状：
          - left_thrust/right_thrust: (N,)
          - left_pos_b/right_pos_b: (N,3) 体坐标力臂 [x,y,z]
        返回：
          - tau_y: (N,)
        """
        lx = left_pos_b[:, 0]
        rx = right_pos_b[:, 0]
        tau_y = (-lx * left_thrust) + (-rx * right_thrust)
        return tau_y

    # -------- utils --------
    def _const(self, v: float, like: torch.Tensor) -> torch.Tensor:
        return torch.full_like(like, float(v), device=self.device, dtype=like.dtype)
