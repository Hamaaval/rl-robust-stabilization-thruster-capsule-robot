"""
TP37 流体水动力模块（独立版）。

说明（中文）：
- 该文件内置了完整的 FluidDynamicsModel 实现（CFD 查表与插值），
  与原 zx 系列的行为一致，但不依赖 zx1/zx2 脚本，便于 TP37 独立使用；
- 对外提供 Hydrodynamics 包装类，使任务代码可以用清爽的接口调用。
"""

from typing import Tuple

import math
import torch


class FluidDynamicsModel:
    """流体动力学模型（基于 CFD 拟合表）

    主要职责：
    - 根据相对速度/角速度与姿态，查表计算 Fx/Fy/Fz 与 Tz，以及恢复力矩 Tx/Ty；
    - 保留少量线性阻尼/附加质量简化项，帮助数值稳定。
    """

    def __init__(self, device, buoyancy_force, BG_distance, gravity_force):
        self.device = device
        self.buoyancy_force = buoyancy_force
        self.gravity_force = gravity_force
        self.BG_distance = BG_distance
        # x 向 BG 偏置（COB 相对 COM 的 x 分量，单位：m）。
        # 缺省为 0，由任务在每步根据 r_cob[:,0] 写入。
        self.BG_offset_x = 0.0

        # 附加质量参数（简化常量，保持与原脚本一致）
        self.m11 = 3.5e-4
        self.m22 = 3.5e-3
        self.m33 = 3.5e-3
        self.I44 = 0.0
        self.I55 = 3.71e-7
        self.I66 = 3.71e-7

        # yaw 阻尼扰矩表
        self.wz_data = torch.tensor([-30, -20, -10, 0, 10, 20, 30], device=self.device)
        self.tz_data = torch.tensor([1.06e-7, 6.12e-8, 4.49e-8, 0.0, -2.85e-8, -4.35e-8, -5.12e-8], device=self.device)

        # 线性阻尼与开关（可按需调整）
        self.roll_damping_coeff = 1.0e-6
        self.yaw_damping_coeff = 1.0e-6
        self.ca_linear_scale = 0.0
        self.zero_small_torques = True
        self.small_torque_threshold = 1e-9
        self.step_count = 0

    # ---------- 插值/坐标工具 ----------
    def _interp1d_spline(self, x, x_data, y_data):
        if isinstance(x, torch.Tensor):
            x_val = x.item() if x.numel() == 1 else float(x)
        else:
            x_val = float(x)
        try:
            idx = torch.searchsorted(x_data, x_val)
            idx = torch.clamp(idx, 1, len(x_data) - 1)
            x1, x2 = x_data[idx - 1], x_data[idx]
            y1, y2 = y_data[idx - 1], y_data[idx]
            t = (x_val - x1) / (x2 - x1 + 1e-12)
            val = y1 + t * (y2 - y1)
        except Exception:
            val = 0.0
        # 阻力方向修正：确保阻力与速度方向相反（数值安全）
        if x_val > 0 and isinstance(val, torch.Tensor) and val.item() > 0:
            val = -abs(val)
        elif x_val < 0 and isinstance(val, torch.Tensor) and val.item() < 0:
            val = abs(val)
        return torch.as_tensor(val, device=x_data.device, dtype=x_data.dtype)

    def _interp2d_spline(self, x, y, x_data, y_data, table):
        if isinstance(x, torch.Tensor):
            x_val = x.item() if x.numel() == 1 else float(x)
        else:
            x_val = float(x)
        if isinstance(y, torch.Tensor):
            y_val = y.item() if y.numel() == 1 else float(y)
        else:
            y_val = float(y)
        try:
            xi = torch.searchsorted(x_data, x_val)
            yi = torch.searchsorted(y_data, y_val)
            xi = torch.clamp(xi, 1, len(x_data) - 1)
            yi = torch.clamp(yi, 1, len(y_data) - 1)
            q00 = table[yi - 1, xi - 1]
            q01 = table[yi - 1, xi]
            q10 = table[yi, xi - 1]
            q11 = table[yi, xi]
            x0, x1 = x_data[xi - 1], x_data[xi]
            y0, y1 = y_data[yi - 1], y_data[yi]
            a = (x_val - x0) / (x1 - x0 + 1e-12)
            b = (y_val - y0) / (y1 - y0 + 1e-12)
            q0 = q00 + a * (q01 - q00)
            q1 = q10 + a * (q11 - q10)
            res = q0 + b * (q1 - q0)
            return torch.as_tensor(res, device=table.device, dtype=table.dtype)
        except Exception:
            return torch.tensor(0.0, device=table.device, dtype=table.dtype)

    def quaternion_to_rotation_matrix(self, qw, qx, qy, qz):
        n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if n > 0:
            qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
        R = torch.tensor([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ], device=self.device, dtype=torch.float32)
        return R

    def world_to_body_velocity(self, vx, vy, vz, qx, qy, qz, qw):
        R = self.quaternion_to_rotation_matrix(qw, qx, qy, qz)
        v_world = torch.tensor([vx, vy, vz], device=self.device, dtype=torch.float32)
        v_body = torch.matmul(R.T, v_world)
        return v_body[0].item(), v_body[1].item(), v_body[2].item()

    # ---------- 主计算流程 ----------
    def compute_restoring_moments(self, roll_deg, pitch_deg):
        """恢复力矩（简化）：

        - 俯仰：按推导公式补齐 x 分量：
            Ty = -B * (dx * cos(pitch) + dz * sin(pitch))
          其中 dx 为 r_BG.x（COB 相对 COM 的 x），dz 为 BG_distance。
        - 滚转：保持原小角近似（只使用 dz 项）：
            Tx =  B * dz * sin(roll)

        说明：这里的符号与工程坐标约定匹配；若 dx=0 时退化为原有 Ty≈B*dz*sin(pitch) 的相反号，
        属于坐标约定差异。在任务层通过实际表现验证“纠偏方向”即可。
        """
        roll_rad = torch.deg2rad(roll_deg)
        pitch_rad = torch.deg2rad(pitch_deg)
        B = torch.tensor(float(self.buoyancy_force), device=self.device, dtype=torch.float32)
        dz = torch.tensor(float(self.BG_distance), device=self.device, dtype=torch.float32)
        dx = torch.tensor(float(self.BG_offset_x), device=self.device, dtype=torch.float32)

        # Roll（保留原 dz-only 小角近似）
        Tx_rest = B * dz * torch.sin(roll_rad)
        # Pitch（补齐 dx 项）
        Ty_rest = -B * (dx * torch.cos(pitch_rad) + dz * torch.sin(pitch_rad))
        return Tx_rest, Ty_rest

    def compute_forces(self, roll_deg, pitch_deg, wx, wy, wz, vx, vy, vz):
        # 限幅与输入安全
        roll_deg = torch.clamp(roll_deg, -90.0, 90.0)
        pitch_deg = torch.clamp(pitch_deg, -90.0, 90.0)
        wx = torch.clamp(wx, -100.0, 100.0)
        wy = torch.clamp(wy, -100.0, 100.0)
        wz = torch.clamp(wz, -100.0, 100.0)
        vx = torch.clamp(vx, -10.0, 10.0)
        vy = torch.clamp(vy, -10.0, 10.0)
        vz = torch.clamp(vz, -10.0, 10.0)

        # 恢复力矩
        Tx_restoring, Ty_restoring = self.compute_restoring_moments(roll_deg, pitch_deg)

        # 附加质量/科氏（简化）：可通过 ca_linear_scale 逐步放开耦合
        Ca = torch.zeros(6, 6, device=self.device)
        Ca[0, 1] = self.ca_linear_scale * (-self.m33 * vz)
        Ca[0, 2] = self.ca_linear_scale * (self.m22 * vy)
        Ca[1, 0] = self.ca_linear_scale * (self.m33 * vz)
        Ca[1, 2] = self.ca_linear_scale * (-self.m11 * vx)
        Ca[2, 0] = self.ca_linear_scale * (-self.m22 * vy)
        Ca[2, 1] = self.ca_linear_scale * (self.m11 * vx)
        nu = torch.tensor([vx, vy, vz, wx, wy, wz], device=self.device)
        tau_added = -torch.matmul(Ca, nu)
        Fx_add, Fy_add, Fz_add, Tx_add, Ty_add, Tz_add = tau_added

        # Heave Fz(vz)：一维奇对称表（反对称构造）
        vz_data_pos = torch.tensor([0.01, 0.03, 0.06, 0.09, 0.12, 0.15], device=self.device)
        fz_data_pos = torch.tensor([2.09e-5, 1.37e-4, 4.70e-4, 9.84e-4, 1.672e-3, 2.54e-3], device=self.device)
        vz_data = torch.cat([-torch.flip(vz_data_pos, [0]), torch.tensor([0.0], device=self.device), vz_data_pos])
        fz_data = torch.cat([torch.flip(fz_data_pos, [0]), torch.tensor([0.0], device=self.device), -fz_data_pos])
        vz_safe = torch.clamp(vz, vz_data.min(), vz_data.max())
        Fz_drag = self._interp1d_spline(vz_safe, vz_data, fz_data)

        # Surge Fx(vx, pitch)：二维表（按 pitch 行构造，速度方向奇对称）
        vx_pos = torch.tensor([0.02, 0.04, 0.06], device=self.device)
        pitch_list = torch.tensor([-10, -5, 5, 10], device=self.device)
        vx_data = torch.cat([-torch.flip(vx_pos, [0]), torch.tensor([0.0], device=self.device), vx_pos])
        f_p5 = torch.tensor([2.93e-5, 8.60e-5, 1.66e-4], device=self.device)
        f_n5 = torch.tensor([3.10e-5, 8.48e-5, 1.63e-4], device=self.device)
        f_p10 = torch.tensor([3.42e-5, 9.84e-5, 2.06e-4], device=self.device)
        f_n10 = torch.tensor([3.54e-5, 1.61e-4, 2.05e-4], device=self.device)
        Fx_table = torch.stack([
            torch.cat([torch.flip(f_n10, [0]), torch.tensor([0.0], device=self.device), -f_n10]),
            torch.cat([torch.flip(f_n5, [0]), torch.tensor([0.0], device=self.device), -f_n5]),
            torch.cat([torch.flip(f_p5, [0]), torch.tensor([0.0], device=self.device), -f_p5]),
            torch.cat([torch.flip(f_p10, [0]), torch.tensor([0.0], device=self.device), -f_p10]),
        ])
        vx_safe = torch.clamp(vx, vx_data.min(), vx_data.max())
        pitch_deg_safe = torch.clamp(pitch_deg, pitch_list.min(), pitch_list.max())
        if torch.abs(vx_safe) < 1e-10:
            Fx_drag = torch.tensor(0.0, device=self.device)
        else:
            Fx_drag = self._interp2d_spline(vx_safe, pitch_deg_safe, vx_data, pitch_list, Fx_table)

        # Lateral Fy(vy)：一维奇对称表
        vy_data_pos = torch.tensor([0.01, 0.03, 0.06, 0.09, 0.12, 0.15], device=self.device)
        fy_data_pos = torch.tensor([2.09e-5, 1.37e-4, 4.70e-4, 9.84e-4, 1.672e-3, 2.54e-3], device=self.device)
        vy_data = torch.cat([-torch.flip(vy_data_pos, [0]), torch.tensor([0.0], device=self.device), vy_data_pos])
        fy_data = torch.cat([torch.flip(fy_data_pos, [0]), torch.tensor([0.0], device=self.device), -fy_data_pos])
        vy_safe = torch.clamp(vy, vy_data.min(), vy_data.max())
        Fy_drag = self._interp1d_spline(vy_safe, vy_data, fy_data)

        # 偏航阻力矩 Tz(wz)：一维表 + 线性阻尼
        wz_deg_safe = torch.clamp(torch.rad2deg(wz), self.wz_data.min(), self.wz_data.max())
        Tz_drag_table = self._interp1d_spline(wz_deg_safe, self.wz_data, self.tz_data)
        Tz_damping = -self.yaw_damping_coeff * wz
        Tz_drag = Tz_drag_table + Tz_damping

        # Roll 线性阻尼（抑制滚转漂移）
        Tx_drag = -self.roll_damping_coeff * wx

        # 合力/合力矩叠加（阻力 + 附加质量 + 恢复力矩）
        Fx = Fx_drag + Fx_add
        Fy = Fy_drag + Fy_add
        Fz = Fz_drag + Fz_add
        Tx = Tx_drag + Tx_add + Tx_restoring
        Ty = Ty_restoring + Ty_add
        Tz = Tz_drag + Tz_add

        # Clamp extremes
        Fx = torch.clamp(Fx, -10.0, 10.0)
        Fy = torch.clamp(Fy, -10.0, 10.0)
        Fz = torch.clamp(Fz, -10.0, 10.0)
        Tx = torch.clamp(Tx, -1.0, 1.0)
        Ty = torch.clamp(Ty, -1.0, 1.0)
        Tz = torch.clamp(Tz, -1.0, 1.0)

        if getattr(self, 'zero_small_torques', False):
            thr = self.small_torque_threshold
            Tx = torch.where(torch.abs(Tx) < thr, torch.zeros_like(Tx), Tx)
            Tz = torch.where(torch.abs(Tz) < thr, torch.zeros_like(Tz), Tz)

        return Fx, Fy, Fz, Tx, Ty, Tz


# Public class used by zx2 env glue
class Hydrodynamics:
    def __init__(self, device: torch.device, buoyancy_force: float, bg_distance: float, gravity_force: float) -> None:
        self._impl = FluidDynamicsModel(device, buoyancy_force, bg_distance, gravity_force)
        self.device = device

    @property
    def BG_distance(self) -> float:
        return float(self._impl.BG_distance)

    @BG_distance.setter
    def BG_distance(self, val: float) -> None:
        self._impl.BG_distance = val

    @property
    def BG_offset_x(self) -> float:
        return float(self._impl.BG_offset_x)

    @BG_offset_x.setter
    def BG_offset_x(self, val: float) -> None:
        self._impl.BG_offset_x = val

    def compute_forces(
        self,
        roll_deg: float,
        pitch_deg: float,
        wx: float,
        wy: float,
        wz: float,
        vx: float,
        vy: float,
        vz: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self._impl.device
        return self._impl.compute_forces(
            torch.tensor(roll_deg, device=d),
            torch.tensor(pitch_deg, device=d),
            torch.tensor(wx, device=d),
            torch.tensor(wy, device=d),
            torch.tensor(wz, device=d),
            torch.tensor(vx, device=d),
            torch.tensor(vy, device=d),
            torch.tensor(vz, device=d),
        )
