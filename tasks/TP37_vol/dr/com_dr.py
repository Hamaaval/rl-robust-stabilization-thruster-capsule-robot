"""
TP37 质心随机化（仅 dz）与惯量更新工具。

说明：
- 将“仅 z 轴方向的 COM 偏移”打包为可复用模块；
- 通过平行轴定理对惯量进行近似更新，并同步推进器力臂与 BG 距离；
- 需要调用者传入 gym 句柄与相关张量。
"""

from typing import Tuple

import torch


class COMRandomizer:
    def __init__(self, device: torch.device, dz_range: float = 1.0e-3, dz_quant: float = 1.0e-4) -> None:
        self.device = device
        self.dz_range = float(dz_range)
        self.dz_quant = float(dz_quant)

    def sample_delta(self, n: int) -> torch.Tensor:
        """采样 Δcom=[dx,0,dz]，其中 dx=0，dz ∈ [−dz_range, +dz_range]，并按 dz_quant 量化。"""
        dx = torch.zeros(n, device=self.device)
        dz = (torch.rand(n, device=self.device) * 2 - 1) * self.dz_range
        if self.dz_quant > 0.0:
            q = torch.tensor(self.dz_quant, device=self.device)
            dz = torch.round(dz / q) * q
        return torch.stack([dx, torch.zeros_like(dx), dz], dim=1)  # (n,3)

    def apply(
        self,
        gym,
        env,
        actor_handle,
        env_ids: torch.Tensor,
        d: torch.Tensor,
        com_base: torch.Tensor,
        left_pos_nominal: torch.Tensor,
        right_pos_nominal: torch.Tensor,
        r_cob_nominal: torch.Tensor,
        left_pos_b: torch.Tensor,
        right_pos_b: torch.Tensor,
        r_cob: torch.Tensor,
        bg_distance_e: torch.Tensor,
    ) -> None:
        """把 Δcom 应用到引擎刚体，更新惯量（平行轴定理）、力臂与 BG 距离。

        与 zx 系列中的 _dr_randomize_com_and_inertia 一致，但依赖以参数形式
        明确传入，保持模块可独立复用。
        """
        for k, env_id in enumerate(env_ids):
            act = actor_handle[env_id]
            rb = gym.get_actor_rigid_body_properties(env[env_id], act)
            names = gym.get_actor_rigid_body_names(env[env_id], act)
            try:
                base_idx = names.index("base_link")
            except ValueError:
                base_idx = 0
            p = rb[base_idx]

            dx_r, dy_r, dz_r = map(float, d[k].tolist())
            m = float(p.mass)

            # 目标 COM（相对于名义值 com_base 的偏移）
            target_x = float(com_base[0].item() + dx_r)
            target_y = float(com_base[1].item() + dy_r)
            target_z = float(com_base[2].item() + dz_r)

            # 平行轴定理所需的位移量（从旧 COM 到新 COM）
            ddx = target_x - float(p.com.x)
            ddy = target_y - float(p.com.y)
            ddz = target_z - float(p.com.z)

            # 写回新的 COM
            p.com.x = target_x
            p.com.y = target_y
            p.com.z = target_z

            # 对角惯量近似更新（平行轴定理）
            p.inertia.x = max(1e-9, p.inertia.x - m * (ddy * ddy + ddz * ddz))
            p.inertia.y = max(1e-9, p.inertia.y - m * (ddx * ddx + ddz * ddz))
            p.inertia.z = max(1e-9, p.inertia.z - m * (ddx * ddx + ddy * ddy))

            rb[base_idx] = p
            gym.set_actor_rigid_body_properties(env[env_id], act, rb, recomputeInertia=False)

        # 同步推进器力臂（关于新 COM）与 BG 距离数组
        left_pos_b[env_ids] = left_pos_nominal[env_ids] - d
        right_pos_b[env_ids] = right_pos_nominal[env_ids] - d
        r_cob[env_ids] = r_cob_nominal[env_ids] - d
        bg_distance_e[env_ids] = r_cob[env_ids, 2]
