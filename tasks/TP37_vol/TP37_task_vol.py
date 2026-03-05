"""
TP37 任务入口（VecTask）：中文说明

目的：
- 在不改变 zx2 观测/动作维度（obs=11，act=1）的前提下，把单脚本逻辑拆为
  可维护的模块（流体/推进器/随机化），并在此文件中完成“胶水式接线”。

本文件包含：
- create_sim/_create_envs：资产加载与环境创建（URDF 路径可由 cfg 覆盖）；
- reset_idx：X 向来流 DR 与 COM dz DR（平行轴定理）；
- pre_physics_step：动作→推力、相对速度→水动力、推进器 r×F 叠加、一次性施力；
- compute_observations/compute_reward：与 zx2 一致的观测与奖励结构；
- generate_targets/update_dynamic_targets：与 zx2 一致的前进↔后退周期。
"""

from typing import Tuple

import os
import math
import numpy as np
import torch
import csv
from datetime import datetime

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgymenvs.tasks.base.vec_task import VecTask

from .zx2_env_vol import ZX2EnvModules


class TP37Task(VecTask):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        # TP37_vol 始终使用 LUT；观测维度固定 11（用左右电压百分比替换原 thrust 两维）
        cfg["env"]["numObservations"] = 11
        # 动作：a（快差动）+ bL/bR（慢升压），共 3 维
        cfg["env"]["numActions"] = 3
        # 确保基类能够访问到 cfg，并设置每回合步数
        self.cfg = cfg
        # 任务级 DR 配置（与 humanoid 等任务保持一致的接口）
        task_cfg = self.cfg.get("task", {})
        self.randomize = bool(task_cfg.get("randomize", False))
        self.randomization_params = task_cfg.get("randomization_params", None)
        # 先按配置赋值；稍后在 super().__init__ 返回后再用新周期（36s）覆盖
        self.max_episode_length = int(self.cfg["env"].get("episodeLength", 2520))
        super().__init__(self.cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)

        # 若开启 randomize，则在仿真初始化完成后先应用一次 DR，
        # 这样每次独立运行（不同 seed）都能得到不同的物理/观测扰动。
        if getattr(self, "randomize", False) and self.randomization_params is not None:
            try:
                self.apply_randomizations(self.randomization_params)
            except Exception:
                pass

        # Example physical parameters; wire from cfg as you migrate
        def _num(v, default):
            # 允许 "a*b" 简单乘法表达式或纯数字字符串
            if isinstance(v, (float, int)):
                return float(v)
            if isinstance(v, str):
                s = v.strip()
                try:
                    return float(s)
                except Exception:
                    pass
                if "*" in s:
                    try:
                        prod = 1.0
                        for tok in s.split("*"):
                            prod *= float(tok.strip())
                        return prod
                    except Exception:
                        return float(default)
                return float(default)
            return float(default)

        env_cfg = cfg.get("env", {})
        buoyancy = _num(env_cfg.get("buoyancy", 0.03), 0.03)
        bg_dist = _num(env_cfg.get("bgDistance", 0.002), 0.002)
        gravity_force = _num(env_cfg.get("gravityForce", 0.00349850 * 9.81), 0.00349850 * 9.81)
        base_left = _num(env_cfg.get("baseLeftThrust", 0.00227340), 0.00227340)
        base_right = _num(env_cfg.get("baseRightThrust", 0.00204689), 0.00204689)
        max_thrust = _num(env_cfg.get("maxThrust", 0.0035), 0.0035)
        # 效率 DR（η）与 s_boost（慢升压）参数
        self.eff_small_min = float(_num(env_cfg.get("effSmallMin", 0.9), 0.9))
        self.eff_dr_mode = str(env_cfg.get("effDRMode", "both_rand")).lower()  # single | both | both_rand
        # 混合概率：优先按 effSingleProb 混合 single 与 both_rand；不在 (0,1) 内则按 effDRMode
        try:
            self.eff_single_prob = float(env_cfg.get("effSingleProb", 0.6))
        except Exception:
            self.eff_single_prob = 0.6
        self.sboost_tau = float(_num(env_cfg.get("sBoostTauSec", 1.0), 1.0))   # 约 1 Hz
        self.sboost_rate = float(_num(env_cfg.get("sBoostRateLimit", 0.1), 0.1))  # /s
        self.sboost_cap_small = float(_num(env_cfg.get("sBoostMaxSmall", 1.18), 1.18))
        # LUT 参数（TP37_vol 始终生效）
        self.volt_vnom = float(_num(env_cfg.get("vNom", 2.1), 2.1))
        self.volt_action_gain = float(_num(env_cfg.get("voltActionGain", 0.5), 0.5))
        self.volt_v2t_csv = env_cfg.get("v2tCSV", "")
        self.volt_v2omega_csv = env_cfg.get("v2omegaCSV", "")
        self.volt_omega2t_csv = env_cfg.get("omega2tCSV", "")
        self.quant_steps = int(env_cfg.get("quantSteps", 100))
        # 可选：快通道 EMA 滤波（秒），0 表示关闭
        self.action_lpf_tau = float(_num(env_cfg.get("actionLpfTauSec", 0.0), 0.0))
        # 可选：最终电压每步限幅（V/步），需显式开启
        self.enable_volt_slew = bool(env_cfg.get("enableVoltSlewLimit", False))
        self.volt_max_step = float(_num(env_cfg.get("voltMaxStep", 0.2), 0.2))
        # 可选：量化滞回开关与阈值（半档），降低量化边界抖动；默认关闭
        self.enable_quant_hyst = bool(env_cfg.get("enableQuantHysteresis", False))
        self.quant_hyst_half = float(_num(env_cfg.get("quantHystHalfStep", 0.5), 0.5))
        # 可选：0°附近过零小死区，仅在最敏感段抑制抖动；默认关闭
        self.enable_zero_cross_gate = bool(env_cfg.get("enableZeroCrossGate", False))
        self.zero_gate_pitch_deg = float(_num(env_cfg.get("zeroGatePitchDeg", 1.0), 1.0))
        self.zero_gate_action_eps = float(_num(env_cfg.get("zeroGateActionEps", 0.02), 0.02))
        # 量化滞回未启用（保留原始量化行为）
        # 测试/分析用：可关闭 DR 的两个开关（默认 False，不影响训练）
        self.disable_flow_dr = bool(env_cfg.get("disableFlowDR", False))
        self.disable_com_dr = bool(env_cfg.get("disableCOMDR", False))
        # 测试用：固定 DR 值的开关（仅当你显式设置时生效）
        self.use_test_dr = bool(env_cfg.get("useTestDR", False))
        self.test_flow_x = float(_num(env_cfg.get("testFlowX", 0.0), 0.0))
        # 测试 COM 偏置：支持显式 dx（mm）与绝对 BG 距离 Z（mm）；未指定 Z 时退回 testCOMdz（米）
        self.test_dx_m = float(_num(env_cfg.get("testDXMm", 0.0), 0.0)) * 1.0e-3
        self.test_Z_m = float(_num(env_cfg.get("testZMm", 0.0), 0.0)) * 1.0e-3
        self.test_com_dz = float(_num(env_cfg.get("testCOMdz", 0.0), 0.0))
        # 测试效率：可固定左右推进器效率（0–1）
        self.use_test_eff = bool(env_cfg.get("useTestEff", False))
        self.test_eta_l = float(_num(env_cfg.get("testEtaL", 1.0), 1.0))
        self.test_eta_r = float(_num(env_cfg.get("testEtaR", 1.0), 1.0))

        # dx/dz 倒三角 small DR 配置（默认关闭，以便与旧逻辑兼容）
        self.dxdz_triangle_enable = bool(env_cfg.get("enableTriangleDXDZ", False))
        self.dxdz_triangle_angle_deg = float(_num(env_cfg.get("dxdzTriangleAngleDeg", 10.0), 10.0))  # 顶角，总角度
        self.dxdz_dz_top_mm = float(_num(env_cfg.get("dxdzDzTopMm", 0.0), 0.0))   # mm
        self.dxdz_dz_bot_mm = float(_num(env_cfg.get("dxdzDzBotMm", 4.0), 4.0))   # mm
        self.dxdz_dx_quant_mm = float(_num(env_cfg.get("dxdzDxQuantMm", 0.05), 0.05))  # mm
        self.dxdz_dz_quant_mm = float(_num(env_cfg.get("dxdzDzQuantMm", 0.10), 0.10))  # mm

        # 手动目标开关（不影响默认训练/评测逻辑）
        # targetMode: cycle(默认，36s 固定曲线) | constant | schedule | sine
        self.target_mode = str(env_cfg.get("targetMode", "cycle")).lower()
        self.target_const_deg = float(_num(env_cfg.get("targetConstantDeg", 0.0), 0.0))
        self.target_sched_str = str(env_cfg.get("targetSchedule", ""))
        self.target_clamp_deg = float(_num(env_cfg.get("targetClampDeg", 6.0), 6.0))
        # 正弦目标参数（当 targetMode=sine 时生效）
        self.target_sine_amp_deg = float(_num(env_cfg.get("targetSineAmpDeg", 4.0), 4.0))
        self.target_sine_period_sec = float(_num(env_cfg.get("targetSinePeriodSec", 8.0), 8.0))
        # 可选：自定义总时长（秒），便于做 32s（4 个周期）之类的测试
        self.target_duration_sec = float(_num(env_cfg.get("targetDurationSec", 0.0), 0.0))
        # 解析 schedule（deg@time,deg@time...），time 单位：秒；按时间升序保存
        self._target_sched_pts = []
        if self.target_mode == "schedule" and self.target_sched_str:
            try:
                pts = []
                for tok in self.target_sched_str.split(','):
                    tok = tok.strip()
                    if not tok:
                        continue
                    if '@' in tok:
                        a, b = tok.split('@', 1)
                        deg = float(_num(a, 0.0))
                        tsec = float(_num(b, 0.0))
                        pts.append((max(0.0, tsec), deg))
                    else:
                        # 仅角度则默认 t=0
                        deg = float(_num(tok, 0.0))
                        pts.append((0.0, deg))
                if not pts:
                    pts = [(0.0, self.target_const_deg)]
                pts.sort(key=lambda x: x[0])
                if pts[0][0] > 0.0:
                    pts = [(0.0, pts[0][1])] + pts
                self._target_sched_pts = pts
            except Exception:
                self._target_sched_pts = [(0.0, self.target_const_deg)]

        # TP37 modules container
        self.tp = ZX2EnvModules(
            device=self.device,
            buoyancy_force=buoyancy,
            bg_distance=bg_dist,
            gravity_force=gravity_force,
            base_left_thrust=base_left,
            base_right_thrust=base_right,
            max_thrust=max_thrust,
        )

        # 始终使用基于 LUT 的推进器映射（电压→转速→推力）
        try:
            from .actuation.propulsor_lut import ThrustersLUT
            self.tp.thrusters = ThrustersLUT(
                device=self.device,
                base_left=base_left,
                base_right=base_right,
                v_nom=self.volt_vnom,
                volt_action_gain=self.volt_action_gain,
                v2t_csv=self.volt_v2t_csv if self.volt_v2t_csv else None,
                v2omega_csv=self.volt_v2omega_csv if self.volt_v2omega_csv else None,
                omega2t_csv=self.volt_omega2t_csv if self.volt_omega2t_csv else None,
                max_thrust=max_thrust,
                quant_steps=self.quant_steps,
                enable_slew_limit=self.enable_volt_slew,
                max_dV_per_step=self.volt_max_step,
                enable_quant_hysteresis=self.enable_quant_hyst,
                quant_hyst_half_step=self.quant_hyst_half,
            )
        except Exception:
            pass

        # 保存重力/浮力到任务实例（用于施加到 forces）
        self.gravity_force = gravity_force
        self.buoyancy_force = buoyancy

        # 单环境测试日志（目标/实际/误差/速度）
        self.log_follow_error = bool(env_cfg.get("logFollowError", False))
        self._fe_enabled = bool(self.log_follow_error and int(self.num_envs) == 1)
        self._fe_f = None
        self._fe_w = None
        if self._fe_enabled:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            # 将日志固定保存到 tasks/TP37/error 目录下
            _this_dir = os.path.dirname(os.path.abspath(__file__))
            _err_dir = os.path.join(_this_dir, "error")
            try:
                os.makedirs(_err_dir, exist_ok=True)
            except Exception:
                pass
            self._fe_path = os.path.join(_err_dir, f"follow_error_{ts}.csv")
            try:
                self._fe_f = open(self._fe_path, "w", newline="")
                self._fe_w = csv.writer(self._fe_f)
                self._fe_w.writerow([
                    "step", "time_s",
                    "target_pitch_deg", "current_pitch_deg", "pitch_error_deg",
                    "vx_world", "vy_world", "vz_world", "speed_world",
                    "last_a",
                    "left_thrust_N", "right_thrust_N",
                    "volt_pct_l", "volt_pct_r",
                    "V_cmd_L_V", "V_cmd_R_V",
                    "s_boost_L", "s_boost_R",
                    "V_eff_L_V", "V_eff_R_V",
                ])
            except Exception:
                self._fe_enabled = False

        # Buffers expected by VecTask
        self.obs_buf = torch.zeros((self.num_envs, 11), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.progress_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Action cache（a, bL, bR）
        self.last_actions = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)

        # Per-env flow buffer (Small preset by default)
        self.tp.flow_dr.ensure_capacity(self.num_envs)
        env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if not self.disable_flow_dr:
            if self.use_test_dr:
                # 固定来流：将 body_x 置为 test_flow_x（按 CFD 表域夹紧）
                cmax = float(self.tp.flow_dr._CFD_SURGE_MAX) if hasattr(self.tp.flow_dr, "_CFD_SURGE_MAX") else 0.06
                fx = max(-cmax, min(cmax, self.test_flow_x))
                self.tp.flow_dr.body_x[:] = fx
            else:
                self.tp.flow_dr.reset(env_ids)

        # Simplified per-env COM/BG tracking（独立于引擎，保持模块接线）
        self.left_pos_b = torch.tensor([0.006633, 0.0, 0.00237], device=self.device).repeat(self.num_envs, 1)
        self.right_pos_b = torch.tensor([-0.007367, 0.0, 0.002376], device=self.device).repeat(self.num_envs, 1)
        self.r_cob_nominal = torch.tensor([0.0, 0.0, bg_dist], device=self.device).repeat(self.num_envs, 1)
        self.r_cob = self.r_cob_nominal.clone()
        self.BG_distance_e = self.r_cob[:, 2].clone()

        # Force/torque buffers（若无实体 actor，后续会跳过 apply）
        self.forces = None
        self.torques = None

        # Pitch tracking state (match zx2 semantics)
        self.dt = float(cfg.get("env", {}).get("dt", 1.0/70.0))
        self.step_count = 0
        self.target_pitch = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self.current_pitch = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self.pitch_error_integral = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self.prev_error = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # IMU/accel buffers
        self.prev_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.prev_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.prev_lin_accel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.prev_ang_accel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.stagnation_counter = torch.zeros((self.num_envs,), device=self.device, dtype=torch.int32)
        self.stagnation_steps_threshold = int(8.0 / self.dt)
        self.eps_lin_accel = 1e-3
        self.eps_ang_accel = 1e-4

        # Store last commanded thrusts for obs (match zx2 fields)
        self.current_left_thrust = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.current_right_thrust = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.net_downward_force = float(cfg.get("env", {}).get("netDownwardForce", 0.00432029))
        # 电压观测缓存：TP37_vol 始终维护并用于 obs[5],[6]
        self.volt_pct_l = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.volt_pct_r = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        # s_boost（每 env、每侧）：只升压；η（效率 DR）
        self.s_boost_L = torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)
        self.s_boost_R = torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)
        self.eta_L = torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)
        self.eta_R = torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)

        # 动态目标（与 zx2 一致的前进/后退周期）
        self.target_timer = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self.generate_targets()

        # Nominal positions and COM base (for COM DR apply)
        self.com_base = torch.tensor([0.0, 0.0, -0.002], device=self.device)
        self.left_pos_nominal = torch.tensor([0.006633, 0.0, 0.00237], device=self.device).repeat(self.num_envs, 1)
        self.right_pos_nominal = torch.tensor([-0.007367, 0.0, 0.002376], device=self.device).repeat(self.num_envs, 1)

        # ------- 在 sim 准备完成后获取 GPU 状态张量 -------
        # 注意：VecTask.__init__ 在调用本构造之后会执行 self.gym.prepare_sim(self.sim)，
        # 所以此处获取状态张量是安全的。
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.initial_root_states = self.root_states.clone()
        self.initial_root_states[:, 7:13] = 0
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)

        # 将回合长度与新的目标周期对齐（36s@70Hz≈2520步）。
        # 使用当前 dt 计算，避免硬编码。
        if self.dt > 0:
            # 若用户通过 targetDurationSec 指定总时长，则用它覆盖默认 36s；否则保持 36s
            try:
                dur_sec = float(self.target_duration_sec)
            except Exception:
                dur_sec = 0.0
            if dur_sec > 0.0:
                self.max_episode_length = int(round(dur_sec / self.dt))
            else:
                self.max_episode_length = int(round(36.0 / self.dt))

        # 调整相机到合适距离，便于看到紧凑网格内的机器人
        viewer = getattr(self, 'viewer', None)
        if viewer is not None:
            spacing = float(self.cfg["env"].get('envSpacing', 0.5))
            num_per_row = int(np.sqrt(self.num_envs)) if self.num_envs > 0 else 1
            total_size = max(1.0, num_per_row * spacing)
            cam_pos = gymapi.Vec3(total_size * 1.2, total_size * 1.2, total_size * 1.0)
            cam_target = gymapi.Vec3(total_size * 0.5, total_size * 0.5, 0.0)
            try:
                self.gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)
            except Exception:
                pass

    # -------------- VecTask hooks --------------
    def pre_physics_step(self, actions: torch.Tensor):
        # Cache actions (a, bL, bR)
        acts = actions.clone().to(self.device)
        self.last_actions = acts
        # 0) 慢通道：将 bL/bR（[-1,1]）映射为只升压的 s_boost 目标，并以 1 Hz（τ≈1s）+ 斜率限制更新
        try:
            a = acts[:, 0].view(-1)
            bL = acts[:, 1].view(-1)
            bR = acts[:, 2].view(-1)
        except Exception:
            a = acts.view(-1)
            bL = torch.zeros_like(a)
            bR = torch.zeros_like(a)
        # 可选：对快通道 a 做 EMA 滤波（仅用于执行，默认关闭，τ=action_lpf_tau 秒）
        a_eff = a
        try:
            if getattr(self, 'action_lpf_tau', 0.0) > 1e-9:
                if not hasattr(self, 'a_lpf') or self.a_lpf is None or self.a_lpf.numel() != a.numel():
                    self.a_lpf = torch.zeros_like(a)
                tau = float(max(1e-6, self.action_lpf_tau))
                alpha = float(min(1.0, max(0.0, self.dt / tau)))
                self.a_lpf = (1.0 - alpha) * self.a_lpf + alpha * a
                a_eff = self.a_lpf
        except Exception:
            a_eff = a
        # 可选：0°附近过零小死区（仅在最敏感段抑制抖动）
        try:
            if getattr(self, 'enable_zero_cross_gate', False):
                pitch_deg = self.current_pitch[:, 0] if hasattr(self, 'current_pitch') else torch.zeros_like(a_eff)
                gate = (torch.abs(pitch_deg) <= float(self.zero_gate_pitch_deg)) & (torch.abs(a_eff) <= float(self.zero_gate_action_eps))
                a_eff = torch.where(gate, torch.zeros_like(a_eff), a_eff)
        except Exception:
            pass
        # 未使用动作死区（保留原始行为）
        # 动态每侧安全上界（来自 V_eff<=V_nom 约束）：s_hi = V_nom / (V0 + k)
        s_hi_L = float(self.volt_vnom / (getattr(self.tp.thrusters, 'V0_L', 1.0) + self.volt_action_gain))
        s_hi_R = float(self.volt_vnom / (getattr(self.tp.thrusters, 'V0_R', 1.0) + self.volt_action_gain))
        # 每 env 上限（只受电压上界和统一 cap 约束）
        s_boost_max_L = torch.clamp(torch.tensor(min(self.sboost_cap_small, s_hi_L), device=self.device), min=1.0)
        s_boost_max_R = torch.clamp(torch.tensor(min(self.sboost_cap_small, s_hi_R), device=self.device), min=1.0)
        s_boost_max_L = torch.clamp(s_boost_max_L, min=1.0)
        s_boost_max_R = torch.clamp(s_boost_max_R, min=1.0)
        # 线性只升压映射：u=(b+1)/2 ∈ [0,1]；s_boost_tgt = 1 + u·(s_max-1)
        uL = torch.clamp((bL + 1.0) * 0.5, 0.0, 1.0)
        uR = torch.clamp((bR + 1.0) * 0.5, 0.0, 1.0)
        s_boost_tgt_L = 1.0 + uL * (s_boost_max_L - 1.0)
        s_boost_tgt_R = 1.0 + uR * (s_boost_max_R - 1.0)
        # 一阶低通（τ≈1s）+ 斜率限制（/s）
        alpha = float(min(1.0, max(0.0, self.dt / max(1e-6, self.sboost_tau))))
        sL_new = self.s_boost_L + alpha * (s_boost_tgt_L - self.s_boost_L)
        sR_new = self.s_boost_R + alpha * (s_boost_tgt_R - self.s_boost_R)
        max_step = float(self.sboost_rate * self.dt)
        self.s_boost_L = self.s_boost_L + torch.clamp(sL_new - self.s_boost_L, -max_step, max_step)
        self.s_boost_R = self.s_boost_R + torch.clamp(sR_new - self.s_boost_R, -max_step, max_step)
        # 传入推进器（每 env）：只设置 s_boost 与 η（效率）
        try:
            if hasattr(self.tp.thrusters, 'set_boost_scale_tensor'):
                self.tp.thrusters.set_boost_scale_tensor(self.s_boost_L, self.s_boost_R)
            if hasattr(self.tp.thrusters, 'set_efficiency_tensor'):
                self.tp.thrusters.set_efficiency_tensor(self.eta_L, self.eta_R)
        except Exception:
            pass

        # 1) 快通道 a → 差动电压 → 推力
        left_cmd, right_cmd = self.tp.map_actions_to_thrust(a_eff)
        self.current_left_thrust = left_cmd.detach()
        self.current_right_thrust = right_cmd.detach()

        # 更新电压百分比观测（量化与夹紧后的值）
        try:
            if hasattr(self.tp.thrusters, 'get_voltage_pct'):
                pL, pR = self.tp.thrusters.get_voltage_pct()
                if pL.numel() == self.num_envs:
                    self.volt_pct_l = pL.detach()
                    self.volt_pct_r = pR.detach()
                else:
                    self.volt_pct_l[:] = float(pL.flatten()[0].item())
                    self.volt_pct_r[:] = float(pR.flatten()[0].item())
        except Exception:
            pass

        # 准备施力缓冲（若有 actor）
        if not hasattr(self, 'num_bodies') or self.num_bodies == 0:
            return
        if self.forces is None:
            self.forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float32)
            self.torques = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float32)
        else:
            self.forces.zero_()
            self.torques.zero_()

        # 2) 逐 env 读取姿态/速度，计算相对速度并调用水动力
        # 期望 root_states 的结构: [x,y,z, qx,qy,qz,qw, vx,vy,vz, wx,wy,wz]
        if not hasattr(self, 'root_states'):
            return

        for i in range(self.num_envs):
            qx = float(self.root_states[i, 3].item())
            qy = float(self.root_states[i, 4].item())
            qz = float(self.root_states[i, 5].item())
            qw = float(self.root_states[i, 6].item())
            vx = float(self.root_states[i, 7].item())
            vy = float(self.root_states[i, 8].item())
            vz = float(self.root_states[i, 9].item())
            wx = float(self.root_states[i, 10].item())
            wy = float(self.root_states[i, 11].item())
            wz = float(self.root_states[i, 12].item())

            # 0) 将重力/浮力（世界）旋到本体并累加（与 UnderwaterRobot 对齐）
            try:
                n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
                if n > 0:
                    qw_n, qx_n, qy_n, qz_n = qw/n, qx/n, qy/n, qz/n
                else:
                    qw_n, qx_n, qy_n, qz_n = qw, qx, qy, qz
                R = torch.tensor([
                    [1-2*(qy_n*qy_n+qz_n*qz_n), 2*(qx_n*qy_n-qw_n*qz_n), 2*(qx_n*qz_n+qw_n*qy_n)],
                    [2*(qx_n*qy_n+qw_n*qz_n), 1-2*(qx_n*qx_n+qz_n*qz_n), 2*(qy_n*qz_n-qw_n*qx_n)],
                    [2*(qx_n*qz_n-qw_n*qy_n), 2*(qy_n*qz_n+qw_n*qx_n), 1-2*(qx_n*qx_n+qy_n*qy_n)],
                ], device=self.device, dtype=torch.float32)
                g_world = torch.tensor([0.0, 0.0, -float(getattr(self, 'gravity_force', 0.0))], device=self.device, dtype=torch.float32)
                b_world = torch.tensor([0.0, 0.0,  float(getattr(self, 'buoyancy_force', 0.0))], device=self.device, dtype=torch.float32)
                g_local = torch.matmul(R.T, g_world)
                b_local = torch.matmul(R.T, b_world)
                self.forces[i, 0, :] += g_local
                self.forces[i, 0, :] += b_local
            except Exception:
                pass

            # 世界→本体速度
            vx_body, vy_body, vz_body = self._world_to_body_velocity(vx, vy, vz, qx, qy, qz, qw)

            # 世界→本体角速度（与线速度语义一致，供水动力使用）
            wx_body, wy_body, wz_body = self._world_to_body_velocity(wx, wy, wz, qx, qy, qz, qw)

            # 本步有效来流（Small 档）；如禁用，则置 0
            if self.disable_flow_dr:
                flow_x = 0.0
            elif self.use_test_dr:
                flow_x = self.test_flow_x
            else:
                flow_x = self.tp.flow_dr.effective_flow_x(vx_body, i)

            # 本环境 BG 距离用于恢复力矩
            self.tp.hydro.BG_distance = float(self.BG_distance_e[i].item())

            # 3) 计算水动力（Fx..Tz）
            Fx, Fy, Fz, Tx, Ty, Tz = self.tp.compute_forces(
                roll_deg=0.0,  # 如需可从姿态解算获得
                pitch_deg=self._pitch_from_quat(qx, qy, qz, qw),
                wx=wx_body, wy=wy_body, wz=wz_body,
                vx_body=vx_body, vy_body=vy_body, vz_body=vz_body,
                flow_x=flow_x,
            )

            # 4) 推进器 r×F 俯仰力矩
            tau_y_thr = self.tp.thrusters.rxF_pitch_torque(
                left_cmd.view(-1)[i:i+1], right_cmd.view(-1)[i:i+1],
                self.left_pos_b[i:i+1, :], self.right_pos_b[i:i+1, :],
            ).view(())

            # 累积（局部坐标）——保持张量在相同设备上，避免将 CUDA tensor 转为 Python float
            self.forces[i, 0, 0] += Fx
            self.forces[i, 0, 1] += Fy
            # 垂直方向合力：水动力 Fz + 左右推进器推力（还原为之前逻辑）
            self.forces[i, 0, 2] += Fz + left_cmd[i] + right_cmd[i]
            self.torques[i, 0, 0] += Tx
            self.torques[i, 0, 1] += Ty + tau_y_thr
            self.torques[i, 0, 2] += Tz

        # 5) 一次性施力（若 gym 存在）
        try:
            self.gym.apply_rigid_body_force_tensors(
                self.sim,
                gymtorch.unwrap_tensor(self.forces),
                gymtorch.unwrap_tensor(self.torques),
                gymapi.LOCAL_SPACE,
            )
        except Exception:
            pass
        self.step_count += 1

    def post_physics_step(self):
        self.progress_buf += 1
        env_ids = torch.where(self.reset_buf > 0.0)[0]
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        # 更新周期性目标
        self.update_dynamic_targets()
        self.compute_observations()
        self.compute_reward(self.rew_buf)

        # 单环境测试CSV日志（仅在显式开启时）
        if self._fe_enabled:
            try:
                i = 0
                # 时间与步数
                t = float(self.step_count * max(self.dt, 1e-6))
                # 目标/实际/误差（度）
                tgt = float(self.target_pitch[i, 0].item()) if hasattr(self, 'target_pitch') else 0.0
                cur = float(self.current_pitch[i, 0].item()) if hasattr(self, 'current_pitch') else 0.0
                err = tgt - cur
                # 世界速度
                vx = float(self.root_states[i, 7].item()) if hasattr(self, 'root_states') else 0.0
                vy = float(self.root_states[i, 8].item()) if hasattr(self, 'root_states') else 0.0
                vz = float(self.root_states[i, 9].item()) if hasattr(self, 'root_states') else 0.0
                spd = float(math.sqrt(vx*vx + vy*vy + vz*vz))
                # 动作/推力/电压/升压
                act = float(self.last_actions[i, 0].item()) if hasattr(self, 'last_actions') else 0.0
                lt = float(self.current_left_thrust[i].item()) if hasattr(self, 'current_left_thrust') else 0.0
                rt = float(self.current_right_thrust[i].item()) if hasattr(self, 'current_right_thrust') else 0.0
                vpL = float(self.volt_pct_l[i].item()) if hasattr(self, 'volt_pct_l') else 0.0
                vpR = float(self.volt_pct_r[i].item()) if hasattr(self, 'volt_pct_r') else 0.0
                # 计算控制电压（基线±k·a）
                try:
                    V0_L = float(getattr(self.tp.thrusters, 'V0_L', 0.0))
                    V0_R = float(getattr(self.tp.thrusters, 'V0_R', 0.0))
                except Exception:
                    V0_L, V0_R = 0.0, 0.0
                k = float(getattr(self, 'volt_action_gain', 0.5))
                V_cmd_L = V0_L + k * act
                V_cmd_R = V0_R - k * act
                # s_boost（每 env）与 V_eff（量化后百分比·V_nom）
                sBL = float(self.s_boost_L[i].item()) if hasattr(self, 's_boost_L') else 1.0
                sBR = float(self.s_boost_R[i].item()) if hasattr(self, 's_boost_R') else 1.0
                V_eff_L = vpL * float(getattr(self, 'volt_vnom', 2.1))
                V_eff_R = vpR * float(getattr(self, 'volt_vnom', 2.1))
                self._fe_w.writerow([
                    int(self.step_count), t,
                    tgt, cur, err,
                    vx, vy, vz, spd,
                    act,
                    lt, rt,
                    vpL, vpR,
                    V_cmd_L, V_cmd_R,
                    sBL, sBR,
                    V_eff_L, V_eff_R,
                ])
                if (self.step_count % 100) == 0:
                    self._fe_f.flush()
            except Exception:
                pass

    def reset_idx(self, env_ids: torch.Tensor):
        # 若启用 task-level DR，则在 reset 时调用 VecTask.apply_randomizations，
        # 以便在多 episode 情况下定期刷新随机参数。
        if getattr(self, "randomize", False) and self.randomization_params is not None:
            try:
                self.apply_randomizations(self.randomization_params)
            except Exception:
                pass

        # Reset flow/COM DR for these envs（按开关控制）
        if env_ids.numel() > 0:
            # 来流 DR：按开关/固定值
            if not self.disable_flow_dr:
                if self.use_test_dr:
                    cmax = float(self.tp.flow_dr._CFD_SURGE_MAX) if hasattr(self.tp.flow_dr, "_CFD_SURGE_MAX") else 0.06
                    fx = max(-cmax, min(cmax, self.test_flow_x))
                    try:
                        self.tp.flow_dr.body_x[env_ids] = fx
                    except Exception:
                        pass
                else:
                    self.tp.flow_dr.reset(env_ids)
            # COM DR：按开关/固定值
            if not self.disable_com_dr:
                if self.use_test_dr:
                    n = len(env_ids)
                    d = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
                    # dx：若指定则使用（米）
                    if abs(float(self.test_dx_m)) > 0.0:
                        d[:, 0] = float(self.test_dx_m)
                    # dz：若指定绝对 BG 距离 Z（米），由名义 Z 回算偏移；否则退回 testCOMdz 偏移量
                    if float(self.test_Z_m) > 0.0:
                        z_nom = self.r_cob_nominal[env_ids, 2]
                        d[:, 2] = z_nom - float(self.test_Z_m)
                    else:
                        d[:, 2] = float(self.test_com_dz)
                else:
                    # 若启用倒三角采样，则用 (dx,dz) 倒三角区域采样；否则退回 dz 小扰动
                    if getattr(self, 'dxdz_triangle_enable', False):
                        d = self._sample_triangle_dxdz(env_ids)
                    else:
                        d = self.tp.com_dr.sample_delta(len(env_ids))
                try:
                    self.tp.com_dr.apply(
                        self.gym,
                        self.envs,
                        self.robot_handles,
                        env_ids,
                        d,
                        self.com_base,
                        self.left_pos_nominal,
                        self.right_pos_nominal,
                        self.r_cob_nominal,
                        self.left_pos_b,
                        self.right_pos_b,
                        self.r_cob,
                        self.BG_distance_e,
                    )
                except Exception:
                    # 回退到本地数组更新（无引擎句柄时）
                    self.r_cob[env_ids] = self.r_cob_nominal[env_ids] - d
                    self.BG_distance_e[env_ids] = self.r_cob[env_ids, 2]
            # 复位这些环境的 root state（位置/姿态/速度），确保可见的“重置”生效
            try:
                self.root_states[env_ids] = self.initial_root_states[env_ids]
                env_ids_int32 = env_ids.to(dtype=torch.int32)
                self.gym.set_actor_root_state_tensor_indexed(
                    self.sim,
                    gymtorch.unwrap_tensor(self.root_states),
                    gymtorch.unwrap_tensor(env_ids_int32),
                    len(env_ids_int32)
                )
            except Exception:
                pass

            # 清空观测相关积累量/缓存，避免旧值导致立即再触发终止
            self.pitch_error_integral[env_ids, 0] = 0.0
            self.prev_error[env_ids] = 0.0
            self.prev_lin_vel[env_ids, :] = 0.0
            self.prev_ang_vel[env_ids, :] = 0.0
            self.prev_lin_accel[env_ids, :] = 0.0
            self.prev_ang_accel[env_ids, :] = 0.0
            self.stagnation_counter[env_ids] = 0
            self.current_left_thrust[env_ids] = 0.0
            self.current_right_thrust[env_ids] = 0.0
            self.last_actions[env_ids, :] = 0.0
            # 可选：清理推进器内部量化/限幅的记忆，仅在相关开关启用时执行
            try:
                if (getattr(self, 'enable_volt_slew', False) or getattr(self, 'enable_quant_hyst', False)) and hasattr(self.tp.thrusters, 'clear_env_state'):
                    self.tp.thrusters.clear_env_state(env_ids)
            except Exception:
                pass
            # 未改动推进器内部记忆处理（保持原逻辑）
            # EMA 滤波状态复位（仅当启用时有效）
            try:
                if hasattr(self, 'a_lpf') and self.a_lpf is not None:
                    self.a_lpf[env_ids] = 0.0
            except Exception:
                pass
            # 清除推进器状态（当前未使用专门的清理逻辑）
            # Small DR：每回合同步采样效率 η；单桨（默认）或等比
            try:
                base = float(self.eff_small_min)
                rng = float(max(0.0, 1.0 - base))
                n = len(env_ids)
                # 通用随机源
                eta_any = torch.clamp(base + rng * torch.rand((n,), device=self.device), 0.0, 1.0)
                # 若显式测试效率，则直接赋值并跳过随机化
                if self.use_test_eff:
                    self.eta_L[env_ids] = float(self.test_eta_l)
                    self.eta_R[env_ids] = float(self.test_eta_r)
                # 混合策略：优先按 effSingleProb 混合 single 与 both_rand
                elif 0.0 < float(self.eff_single_prob) < 1.0:
                    singles = (torch.rand((n,), device=self.device) < float(self.eff_single_prob))
                    etaL_new = torch.ones((n,), device=self.device, dtype=torch.float32)
                    etaR_new = torch.ones((n,), device=self.device, dtype=torch.float32)
                    # 填充 single 部分（随机选侧）
                    side = (torch.rand((n,), device=self.device) < 0.5)
                    if singles.any():
                        idx = singles
                        eta_sel = eta_any[idx]
                        side_sel = side[idx]
                        etaL_new[idx] = torch.where(side_sel, eta_sel, torch.ones_like(eta_sel))
                        etaR_new[idx] = torch.where(side_sel, torch.ones_like(eta_sel), eta_sel)
                    # 填充 both_rand 部分（左右独立）
                    if (~singles).any():
                        idx = ~singles
                        etaL_new[idx] = torch.clamp(base + rng * torch.rand((int(idx.sum().item()),), device=self.device), 0.0, 1.0)
                        etaR_new[idx] = torch.clamp(base + rng * torch.rand((int(idx.sum().item()),), device=self.device), 0.0, 1.0)
                    self.eta_L[env_ids] = etaL_new
                    self.eta_R[env_ids] = etaR_new
                else:
                    # 按模式：both / both_rand / single
                    if self.eff_dr_mode == 'both':
                        self.eta_L[env_ids] = eta_any
                        self.eta_R[env_ids] = eta_any
                    elif self.eff_dr_mode == 'both_rand':
                        self.eta_L[env_ids] = torch.clamp(base + rng * torch.rand((n,), device=self.device), 0.0, 1.0)
                        self.eta_R[env_ids] = torch.clamp(base + rng * torch.rand((n,), device=self.device), 0.0, 1.0)
                    else:
                        side = (torch.rand((n,), device=self.device) < 0.5)
                        self.eta_L[env_ids] = torch.where(side, eta_any, torch.ones_like(eta_any))
                        self.eta_R[env_ids] = torch.where(side, torch.ones_like(eta_any), eta_any)
                # s_boost 初始为 1.0
                self.s_boost_L[env_ids] = 1.0
                self.s_boost_R[env_ids] = 1.0
            except Exception:
                pass

            # 重置该批环境的目标计时器，使新回合从 0° 段开始
            try:
                self.target_timer[env_ids, 0] = 0.0
            except Exception:
                pass
        # Clear progress & reset flags
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0

    # --------- dx/dz 倒三角采样（small DR，顶角角度控制）---------
    def _sample_triangle_dxdz(self, env_ids: torch.Tensor) -> torch.Tensor:
        """在倒三角区域内采样 (dx,dz)。

        设定：
        - 顶角（总角度）由 `self.dxdz_triangle_angle_deg` 控制（如 small=10° → 半角=5°）；
        - 竖轴区间为 [dxdz_dz_top_mm, dxdz_dz_bot_mm]（单位 mm，向下为正）；
        - 倒三角顶点位于 (dx=0, dz=dxdz_dz_bot_mm)。

        返回：形状 (N,3) 的 d 向量，其中 dy=0，dz 为 COM 偏移（而非 BG 距离）。
        """
        n = int(len(env_ids))
        dev = self.device
        if n == 0:
            return torch.zeros((0, 3), device=dev, dtype=torch.float32)

        # 角度与范围（米）
        half_angle_rad = math.radians(max(0.0, float(self.dxdz_triangle_angle_deg) / 2.0))
        dz_top_m = float(self.dxdz_dz_top_mm) * 1.0e-3
        dz_bot_m = float(self.dxdz_dz_bot_mm) * 1.0e-3
        if dz_bot_m < dz_top_m:
            dz_top_m, dz_bot_m = dz_bot_m, dz_top_m

        # 在 [dz_top, dz_bot] 均匀采样目标 BG 距离 Z（向下为正），并按量化步长取整
        Z = dz_top_m + (dz_bot_m - dz_top_m) * torch.rand((n,), device=dev)
        zq_mm = float(getattr(self, 'dxdz_dz_quant_mm', 0.0))
        if zq_mm > 0.0:
            zq = zq_mm * 1.0e-3
            Z = torch.round(Z / zq) * zq
            Z = torch.clamp(Z, dz_top_m, dz_bot_m)

        # 三角形边界：|dx| ≤ (dz_bot - Z) * tan(half_angle)
        span = torch.clamp(dz_bot_m - Z, min=0.0)
        dx_max = span * math.tan(half_angle_rad)

        # 采样 dx ∈ [−dx_max, +dx_max]
        u = torch.rand((n,), device=dev)
        dx = (u * 2.0 - 1.0) * dx_max

        # 可选量化（mm）
        if getattr(self, 'dxdz_dx_quant_mm', 0.0) > 0.0:
            q = float(self.dxdz_dx_quant_mm) * 1.0e-3
            if q > 0.0:
                dx = torch.round(dx / q) * q

        # 由 Z 回算 COM 偏移量 dz = z_nominal - Z
        z_nom = self.r_cob_nominal[env_ids, 2]
        dz = z_nom - Z

        d = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        d[:, 0] = dx
        d[:, 1] = 0.0
        d[:, 2] = dz
        return d

    # -------------- Obs/Reward --------------
    def compute_observations(self):
        # 刷新状态
        try:
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
        except Exception:
            pass

        # 姿态/速度
        angular_velocity = self.root_states[:, 10:13] if hasattr(self, 'root_states') else torch.zeros((self.num_envs,3), device=self.device)
        # 当前 pitch（deg）
        pitch_vals = []
        for i in range(self.num_envs):
            qx = float(self.root_states[i, 3].item()) if hasattr(self, 'root_states') else 0.0
            qy = float(self.root_states[i, 4].item()) if hasattr(self, 'root_states') else 0.0
            qz = float(self.root_states[i, 5].item()) if hasattr(self, 'root_states') else 0.0
            qw = float(self.root_states[i, 6].item()) if hasattr(self, 'root_states') else 1.0
            pitch_vals.append(self._pitch_from_quat(qx, qy, qz, qw))
        self.current_pitch[:, 0] = torch.tensor(pitch_vals, device=self.device, dtype=torch.float32)

        env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        pitch_error = self.target_pitch[env_ids, 0] - self.current_pitch[env_ids, 0]
        if self.step_count % 70 == 0:
            self.pitch_error_integral[env_ids, 0] *= 0.99
            self.pitch_error_integral[env_ids, 0] += pitch_error
            self.pitch_error_integral[env_ids, 0] = torch.clamp(self.pitch_error_integral[env_ids, 0], -200.0, 200.0)

        # 线/角加速度（差分）
        lin_vel = self.root_states[:, 7:10] if hasattr(self, 'root_states') else torch.zeros((self.num_envs,3), device=self.device)
        lin_accel = (lin_vel[env_ids] - self.prev_lin_vel[env_ids]) / max(self.dt, 1e-6)
        ang_accel = (angular_velocity[env_ids] - self.prev_ang_vel[env_ids]) / max(self.dt, 1e-6)
        self.prev_lin_vel[env_ids] = lin_vel[env_ids]
        self.prev_ang_vel[env_ids] = angular_velocity[env_ids]
        lin_accel_delta = torch.norm(lin_accel - self.prev_lin_accel[env_ids], dim=1)
        ang_accel_delta = torch.norm(ang_accel - self.prev_ang_accel[env_ids], dim=1)
        no_change = (lin_accel_delta < self.eps_lin_accel) & (ang_accel_delta < self.eps_ang_accel)
        self.stagnation_counter[env_ids] = torch.where(no_change, self.stagnation_counter[env_ids] + 1,
                                                       torch.zeros_like(self.stagnation_counter[env_ids]))
        self.prev_lin_accel[env_ids] = lin_accel
        self.prev_ang_accel[env_ids] = ang_accel
        stagnated = self.stagnation_counter[env_ids] >= self.stagnation_steps_threshold
        if stagnated.any():
            ids = env_ids[stagnated]
            self.reset_buf[ids] = 1

        # 计算用于观测的本体系俯仰角速度 wy，以及将线加速度旋到本体系（O1a，不去重力）
        wy_body_vals = []
        a_body_vals = []
        for i in range(self.num_envs):
            # 姿态矩阵（与 _world_to_body_velocity 一致）
            qx = float(self.root_states[i, 3].item()) if hasattr(self, 'root_states') else 0.0
            qy = float(self.root_states[i, 4].item()) if hasattr(self, 'root_states') else 0.0
            qz = float(self.root_states[i, 5].item()) if hasattr(self, 'root_states') else 0.0
            qw = float(self.root_states[i, 6].item()) if hasattr(self, 'root_states') else 1.0
            n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
            if n > 0:
                qw_n, qx_n, qy_n, qz_n = qw/n, qx/n, qy/n, qz/n
            else:
                qw_n, qx_n, qy_n, qz_n = qw, qx, qy, qz
            R = torch.tensor([
                [1-2*(qy_n*qy_n+qz_n*qz_n), 2*(qx_n*qy_n-qw_n*qz_n), 2*(qx_n*qz_n+qw_n*qy_n)],
                [2*(qx_n*qy_n+qw_n*qz_n), 1-2*(qx_n*qx_n+qz_n*qz_n), 2*(qy_n*qz_n-qw_n*qx_n)],
                [2*(qx_n*qz_n-qw_n*qy_n), 2*(qy_n*qz_n+qw_n*qx_n), 1-2*(qx_n*qx_n+qy_n*qy_n)],
            ], device=self.device, dtype=torch.float32)
            # 世界→本体角速度
            w_world = angular_velocity[i, :]
            w_body = torch.matmul(R.T, w_world)
            wy_body_vals.append(float(w_body[1].item()))
            # 世界→本体线加速度（O1a）
            a_w = lin_accel[i, :]
            a_b = torch.matmul(R.T, a_w)
            a_body_vals.append((float(a_b[0].item()), float(a_b[1].item()), float(a_b[2].item())))
        wy_body_tensor = torch.tensor(wy_body_vals, device=self.device, dtype=torch.float32)
        a_body_tensor = torch.tensor(a_body_vals, device=self.device, dtype=torch.float32)

        # 11-dim obs（将原推力两维替换为左右电压百分比）
        self.obs_buf[env_ids, 0] = self.target_pitch[env_ids, 0]
        self.obs_buf[env_ids, 1] = self.current_pitch[env_ids, 0]
        self.obs_buf[env_ids, 2] = pitch_error
        self.obs_buf[env_ids, 3] = self.pitch_error_integral[env_ids, 0]
        # 观测中的俯仰角速度：本体系 wy
        self.obs_buf[env_ids, 4] = wy_body_tensor[env_ids]
        self.obs_buf[env_ids, 5] = self.volt_pct_l[env_ids]
        self.obs_buf[env_ids, 6] = self.volt_pct_r[env_ids]
        # 线加速度：旋到本体系（O1a，不去重力）
        self.obs_buf[env_ids, 7] = a_body_tensor[env_ids, 0]
        self.obs_buf[env_ids, 8] = a_body_tensor[env_ids, 1]
        self.obs_buf[env_ids, 9] = a_body_tensor[env_ids, 2]
        self.obs_buf[env_ids, 10] = self.last_actions[env_ids, 0] if hasattr(self, 'last_actions') else 0.0
        return self.obs_buf

    def compute_reward(self, rewards: torch.Tensor):
        # Placeholder reward: keep zeros to preserve interface until zx2 reward is migrated
        # 复用 zx2 的奖励逻辑（JIT 函数在文件底部）
        # 需要从 root_states 读取特权量 vx_world, z_world, vz_world
        vx_world = self.root_states[:, 7] if hasattr(self, 'root_states') else torch.zeros(self.num_envs, device=self.device)
        z_world = self.root_states[:, 2] if hasattr(self, 'root_states') else torch.zeros(self.num_envs, device=self.device)
        vz_world = self.root_states[:, 9] if hasattr(self, 'root_states') else torch.zeros(self.num_envs, device=self.device)
        rew, reset = compute_tp37_reward(
            self.obs_buf,
            self.reset_buf,
            self.progress_buf,
            self.last_actions.view(self.num_envs, -1),
            self.target_pitch,
            torch.tensor(self.max_episode_length, device=self.device),
            self.prev_error,
            vx_world,
            z_world,
            vz_world,
        )
        self.rew_buf[:] = rew
        self.reset_buf[:] = reset
        self.prev_error = torch.abs(self.obs_buf[:, 2]).clone()
        return self.rew_buf

    # -------------- helpers --------------
    def _world_to_body_velocity(self, vx, vy, vz, qx, qy, qz, qw):
        # 归一化并构造旋转矩阵（与 zx 系列一致的 ZYX）
        n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
        if n > 0:
            qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
        R = torch.tensor([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)]
        ], device=self.device, dtype=torch.float32)
        v_world = torch.tensor([vx, vy, vz], device=self.device, dtype=torch.float32)
        v_body = torch.matmul(R.T, v_world)
        return float(v_body[0].item()), float(v_body[1].item()), float(v_body[2].item())

    def _pitch_from_quat(self, qx, qy, qz, qw):
        # Pitch (绕Y) asin(2*(w*y - x*z))
        s = 2*(qw*qy - qx*qz)
        s = max(-1.0, min(1.0, s))
        return math.degrees(math.asin(s))

    # -------------- targets (ported from zx2) --------------
    def generate_targets(self):
        """初始化前进后退训练模式的目标角度"""
        self.target_pitch.fill_(0.0)

    def update_dynamic_targets(self):
        """根据 targetMode 更新俯仰目标。

        - cycle: 保持原 36s 训练曲线（70Hz 分段），默认模式；
        - constant: 固定角度（deg）；
        - schedule: 使用 "deg@time,deg@time"（秒）分段常值；
        - sine: 使用 A*sin(2π t/T) 的正弦目标。
        """
        self.target_timer += 1

        mode = getattr(self, 'target_mode', 'cycle')
        clamp = float(getattr(self, 'target_clamp_deg', 6.0))

        if mode == 'constant':
            target_angle = float(getattr(self, 'target_const_deg', 0.0))
            self.target_pitch[:, 0] = target_angle
            self.target_pitch = torch.clamp(self.target_pitch, -abs(clamp), abs(clamp))
            return

        if mode == 'schedule':
            # 按 dt 推进的真实时间
            t_sec = float(self.target_timer[0, 0].item()) * max(self.dt, 1e-6)
            target_angle = self._schedule_value(t_sec)
            self.target_pitch[:, 0] = target_angle
            self.target_pitch = torch.clamp(self.target_pitch, -abs(clamp), abs(clamp))
            return

        if mode == 'sine':
            t_sec = float(self.target_timer[0, 0].item()) * max(self.dt, 1e-6)
            amp = float(getattr(self, 'target_sine_amp_deg', 4.0))
            period = float(max(1e-6, getattr(self, 'target_sine_period_sec', 8.0)))
            target_angle = amp * math.sin(2.0 * math.pi * (t_sec / period))
            self.target_pitch[:, 0] = target_angle
            self.target_pitch = torch.clamp(self.target_pitch, -abs(clamp), abs(clamp))
            return

        # 默认：保持原 36s 训练曲线（与 zx2 一致），70Hz 分段
        hz = 70.0
        # 每段时长（步）
        T0 = int(8.0 * hz)    # 0–8s 保持 0°
        T1 = int(3.0 * hz)    # 8–11s 上升到 +5°
        T2 = int(4.0 * hz)    # 11–15s 保持 +5°
        T3 = int(3.0 * hz)    # 15–18s 下降到 0°
        T4 = int(4.0 * hz)    # 18–22s 保持 0°
        T5 = int(3.0 * hz)    # 22–25s 下降到 −5°
        T6 = int(4.0 * hz)    # 25–29s 保持 −5°
        T7 = int(3.0 * hz)    # 29–32s 上升到 0°
        T8 = int(4.0 * hz)    # 32–36s 保持 0°
        total_steps = T0 + T1 + T2 + T3 + T4 + T5 + T6 + T7 + T8  # 2520 步 ≈ 36s

        cs = int(self.target_timer[0, 0].item() % total_steps)

        if cs < T0:
            target_angle = 0.0
        elif cs < T0 + T1:
            # 0 → +5°
            progress = (cs - T0) / float(T1)
            target_angle = 5.0 * progress
        elif cs < T0 + T1 + T2:
            target_angle = 5.0
        elif cs < T0 + T1 + T2 + T3:
            # +5° → 0°
            progress = (cs - (T0 + T1 + T2)) / float(T3)
            target_angle = 5.0 * (1.0 - progress)
        elif cs < T0 + T1 + T2 + T3 + T4:
            target_angle = 0.0
        elif cs < T0 + T1 + T2 + T3 + T4 + T5:
            # 0 → −5°
            progress = (cs - (T0 + T1 + T2 + T3 + T4)) / float(T5)
            target_angle = -5.0 * progress
        elif cs < T0 + T1 + T2 + T3 + T4 + T5 + T6:
            target_angle = -5.0
        elif cs < T0 + T1 + T2 + T3 + T4 + T5 + T6 + T7:
            # −5° → 0°
            progress = (cs - (T0 + T1 + T2 + T3 + T4 + T5 + T6)) / float(T7)
            target_angle = -5.0 * (1.0 - progress)
        else:
            target_angle = 0.0

        self.target_pitch[:, 0] = target_angle
        self.target_pitch = torch.clamp(self.target_pitch, -abs(clamp), abs(clamp))

    def _schedule_value(self, t_sec: float) -> float:
        """按分段常值 schedule 返回在 t_sec 时刻的目标角度（度）。"""
        pts = getattr(self, '_target_sched_pts', None)
        if not pts:
            return float(getattr(self, 'target_const_deg', 0.0))
        val = float(pts[0][1])
        for ts, deg in pts:
            if t_sec >= float(ts):
                val = float(deg)
            else:
                break
        return val

    # -------------- gym wiring --------------
    def create_sim(self):
        self.up_axis_idx = 2
        self.sim = super().create_sim(self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        spacing = self.cfg["env"].get('envSpacing', 0.5)
        self._create_envs(self.num_envs, spacing, int(np.sqrt(self.num_envs)))
        # 注意：GPU 状态张量在 __init__ 结尾处、prepare_sim 之后获取

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self, num_envs, spacing, num_per_row):
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        # 注意：本文件位于 tasks/TP37/ 下，相对仓库根目录需要上跳 3 层
        asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../assets')
        asset_file = "urdf/TP37robot/TP37robot_urdf.urdf"
        if "asset" in self.cfg.get("env", {}):
            asset_file = self.cfg["env"]["asset"].get("assetFileName", asset_file)
        asset_path = os.path.join(asset_root, asset_file)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = False
        asset_options.linear_damping = 0.1
        asset_options.angular_damping = 0.5
        asset_options.disable_gravity = True

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)

        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(0.0, 0.0, 0.60)
        start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        self.robot_handles = []
        self.envs = []
        for i in range(self.num_envs):
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)
            robot_handle = self.gym.create_actor(env_ptr, robot_asset, start_pose, "tp37", i, 1, 0)
            # 可选：着色
            try:
                for j in range(self.num_bodies):
                    self.gym.set_rigid_body_color(env_ptr, robot_handle, j, gymapi.MESH_VISUAL, gymapi.Vec3(0.3, 0.6, 0.9))
            except Exception:
                pass
            self.envs.append(env_ptr)
            self.robot_handles.append(robot_handle)


# ---------------- Reward (ported from zx2) ----------------
@torch.jit.script
def compute_tp37_reward(
    obs_buf: torch.Tensor,
    reset_buf: torch.Tensor,
    progress_buf: torch.Tensor,
    actions: torch.Tensor,
    target_pitch: torch.Tensor,
    max_episode_length: torch.Tensor,
    prev_error: torch.Tensor,
    vx_world: torch.Tensor,
    z_world: torch.Tensor,
    vz_world: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    target_pitch_o = obs_buf[:, 0]
    current_pitch = obs_buf[:, 1]
    pitch_error = obs_buf[:, 2]
    pitch_error_integral = obs_buf[:, 3]
    pitch_angular_velocity = obs_buf[:, 4]
    # In TP37_vol, obs[5]/[6] carry per-side voltage percentages (post-quantize & clamp)
    volt_pct_l = obs_buf[:, 5]
    volt_pct_r = obs_buf[:, 6]
    x_acceleration = obs_buf[:, 7]
    y_acceleration = obs_buf[:, 8]
    z_acceleration = obs_buf[:, 9]
    # Last differential voltage command (a in [-1,1])
    last_a = obs_buf[:, 10]

    error_magnitude = torch.abs(pitch_error)
    tracking_reward = 15.0 * torch.exp(- (error_magnitude / 2.0) ** 2)

    aligned_rate = torch.sign(pitch_error) * pitch_angular_velocity
    error_gate = (torch.abs(pitch_error) > 0.3).to(pitch_angular_velocity.dtype)
    pitch_change_reward = 5.0 * torch.clamp(aligned_rate * error_gate, 0.0, 1.0)

    target_direction = torch.sign(target_pitch_o)
    s = torch.clamp(1.0 - torch.abs(pitch_error) / 3.0, 0.0, 1.0)
    motion_alignment = x_acceleration * target_direction
    motion_reward = torch.clamp(motion_alignment * 5.0, -3.0, 3.0) * s

    v_cap = torch.tensor(0.04, device=vx_world.device)
    dir = target_direction
    speed_align = torch.tanh((vx_world * dir) / v_cap)
    motion_reward_vx = 20.0 * speed_align * s
    over = torch.relu(torch.abs(vx_world) - v_cap)
    over_pen = 200.0 * s * over * over

    z_safe = 0.25
    k_h = 60.0
    k_vz = 20.0
    alt_pen = k_h * torch.relu(torch.tensor(z_safe, device=z_world.device) - z_world)
    desc_pen = k_vz * torch.relu(torch.tensor(z_safe, device=vz_world.device) - z_world) * torch.relu(-vz_world)

    error_improve = prev_error - torch.abs(pitch_error)
    error_improve_bonus = 5.0 * torch.clamp(error_improve, 0.0, 5.0)

    total_reward = (tracking_reward + pitch_change_reward + motion_reward + motion_reward_vx + error_improve_bonus
                    - (alt_pen + desc_pen + over_pen))


    pitch_exceed = torch.abs(current_pitch) > 75.0
    time_exceed = progress_buf >= max_episode_length - 1
    tracking_failure = torch.abs(pitch_error) > 30.0
    integral_failure = torch.abs(pitch_error_integral) > 60.0
    done = pitch_exceed | time_exceed | tracking_failure | integral_failure
    reset = torch.where(done, torch.ones_like(reset_buf), reset_buf)
    return total_reward, reset
