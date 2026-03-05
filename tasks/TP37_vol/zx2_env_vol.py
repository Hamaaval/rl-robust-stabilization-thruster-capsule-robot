"""
中文版说明（模块容器/胶水层）：

- 本文件提供一个“轻量胶水层”，用于在任务类（VecTask 的子类）中统一
  管理与调用 TP37 的各个子模块（流体水动力、推进器、随机化等）。
- 不直接创建环境，也不依赖资产加载逻辑；只提供最少的帮助方法，便于
  在 reset/step 中接线（更易读、易维护、可单元测试）。

推荐用法：
- 在你的任务 __init__ 中实例化 ZX2EnvModules，把必要参数（浮力/力臂/DR 范围
  等）传入；
- 在 reset/step 函数中分别调用 com_dr / flow_dr / hydrodynamics / thrusters 的
  方法，完成“质心随机化→相对速度入模→推力映射与 r×F”的流程。
"""

from typing import Tuple, Optional

import torch

# Local modules (see sibling packages)
from .physics.hydrodynamics import Hydrodynamics
from .actuation.thrusters import Thrusters
from .dr.com_dr import COMRandomizer
from .dr.flow_dr import XFlowRandomizer


class ZX2EnvModules:
    """模块容器：把 TP37 的各子模块集中管理，便于在任务类中调用。

    设计目标：
    - 统一创建 Hydrodynamics / Thrusters / COMRandomizer / XFlowRandomizer；
    - 暴露少量 helper，降低在任务类里到处 import 的复杂度。
    """

    def __init__(
        self,
        device: torch.device,
        buoyancy_force: float,
        bg_distance: float,
        gravity_force: float,
        # Thrusters
        base_left_thrust: float,
        base_right_thrust: float,
        max_thrust: float,
        # DR ranges
        dz_range_m: float = 1.0e-3,  # ±1 mm
        dz_quant_m: float = 1.0e-4,  # 0.1 mm
        # X-flow small preset
        xflow_max_base: float = 0.02,  # ±0.02 m/s
        xflow_quant_step: float = 0.002,  # 0.2 cm/s
        xflow_adaptive_cap: bool = True,
        xflow_safety_margin: float = 0.005,  # m/s
    ) -> None:
        self.device = device

        # 核心物理：流体水动力（CFD 查表/插值）
        self.hydro = Hydrodynamics(
            device=device,
            buoyancy_force=buoyancy_force,
            bg_distance=bg_distance,
            gravity_force=gravity_force,
        )

        # 执行器：推进器推力映射与 r×F 工具
        self.thrusters = Thrusters(
            device=device,
            base_left=base_left_thrust,
            base_right=base_right_thrust,
            max_thrust=max_thrust,
        )

        # 随机化模块（DR）
        self.com_dr = COMRandomizer(
            device=device,
            dz_range=dz_range_m,
            dz_quant=dz_quant_m,
        )
        self.flow_dr = XFlowRandomizer(
            device=device,
            max_base=xflow_max_base,
            quant_step=xflow_quant_step,
            adaptive_cap=xflow_adaptive_cap,
            safety_margin=xflow_safety_margin,
        )

    # --------- 胶水方法（可按需使用） ---------
    def compute_forces(
        self,
        roll_deg: float,
        pitch_deg: float,
        wx: float,
        wy: float,
        wz: float,
        vx_body: float,
        vy_body: float,
        vz_body: float,
        flow_x: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """使用“相对速度”计算水动力（力/力矩）。

        这里只考虑 X 向来流（与现有脚本一致）。如果要扩展 Y/Z 来流，
        可以在此统一构造 v_rel 再传给 hydrodynamics。
        """
        # 相对速度（vx_rel = vx_body - flow_x）
        vx_rel = vx_body - flow_x
        return self.hydro.compute_forces(
            roll_deg, pitch_deg, wx, wy, wz, vx_rel, vy_body, vz_body
        )

    def map_actions_to_thrust(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """将 1 维 pitch 动作映射为（左、右）推进器推力并进行限幅。"""
        return self.thrusters.map_actions(actions)
