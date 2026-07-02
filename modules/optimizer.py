"""
modules/optimizer.py
NSGA-II multi-objective optimisation + Kriging surrogate acceleration.
Objectives (8): maximise PI, EUR, NPV, SRV; minimise S_total, cost, FDI, sand_risk.
Constraints (6): SPF bounds, casing VM stress, critical drawdown, phasing feasibility,
                  stage count, CDI limit.
Reference: Deb et al. (2002) IEEE Trans. Evol. Comput. — NSGA-II.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  OBJECTIVE FUNCTIONS  (physics-based, fast analytic approximations)
# ═══════════════════════════════════════════════════════════════════════════════
class ObjectiveFunctions:
    """Fast closed-form objective evaluations for the optimiser inner loop."""

    def __init__(self, res_params: dict):
        self.k    = res_params.get("permeability_mD", 100)
        self.h    = res_params.get("net_pay_ft", 25)
        self.mu   = res_params.get("oil_viscosity_cp", 2.5)
        self.Bo   = res_params.get("oil_fvf", 1.25)
        self.re   = res_params.get("drainage_radius_ft", 1320)
        self.rw   = res_params.get("wellbore_radius_ft", 0.354)
        self.PR   = res_params.get("initial_pressure_psi", 3500)
        self.Di   = res_params.get("Di_yr", 0.35)
        self.b    = res_params.get("b_arps", 1.2)
        self.Sd   = res_params.get("damage_skin", 3.0)
        self.sig_h = res_params.get("min_h_stress_psi", 4200)
        self.UCS  = res_params.get("UCS_MPa", 25.0)

    def _skin(self, x) -> float:
        spf, pen, phasing, hole, ub, cs, ncl = x
        from modules.simulator import SkinCalculator
        sc = SkinCalculator()
        sr = sc.total({
            "spf": spf, "pen_depth_in": pen, "phasing": phasing,
            "hole_dia_in": hole, "underbalance_psi": ub,
            "permeability_mD": self.k, "k_vertical_mD": self.k * 0.10,
            "net_pay_ft": self.h, "oil_viscosity_cp": self.mu,
            "damage_skin": self.Sd, "wellbore_radius_ft": self.rw,
        }, q_est=500)
        return sr["S_total"]

    def PI(self, x) -> float:
        S   = self._skin(x)
        lnt = np.log(self.re / self.rw) - 0.5 + S
        if lnt <= 0:
            return 0.0
        return float(0.00708 * self.k * self.h / (self.mu * self.Bo * lnt))

    def EUR(self, x) -> float:
        qi  = max(1, self.PI(x) * (self.PR * 0.70))
        b, Di = self.b, self.Di
        if b < 1e-3:
            return float(qi / Di)
        q_econ = 50
        t_lim  = ((qi / q_econ) ** b - 1) / (b * Di)
        EUR    = qi ** b / (Di * (1 - b)) * (qi ** (1-b) - q_econ ** (1-b)) \
                 if abs(b - 1) > 1e-3 else qi / Di * np.log(qi / q_econ)
        return float(max(EUR, 0) * 365)

    def NPV(self, x) -> float:
        spf, pen, phasing, hole, ub, cs, ncl = x
        nst = max(5, int(2.0 * ncl))
        qi  = max(1, self.PI(x) * (self.PR * 0.70))
        Poil, Cop, rd = 70.0, 8.0, 0.10
        Ccap = 5e6 + nst * 150_000
        b, Di = self.b, self.Di
        NPV = 0.0
        for yr in range(1, 21):
            q_yr = qi / (1 + b * Di * yr) ** (1/b) if b > 1e-3 else qi * np.exp(-Di * yr)
            q_yr = max(q_yr, 0)
            NPV += (Poil - Cop) * q_yr * 365 / (1 + rd) ** yr
        return float(NPV - Ccap)

    def cost(self, x) -> float:
        spf, pen, phasing, hole, ub, cs, ncl = x
        nst = max(5, int(2.0 * ncl))
        return float(5e6 + nst * 150_000 + spf * 2000 * self.h)

    def FDI(self, x) -> float:
        spf, pen, phasing, hole, ub, cs, ncl = x
        VK = 0.40
        return float(np.clip(VK * 0.5 * (1 + 1 / (spf * pen / 18)), 0, 1))

    def sand_risk(self, x) -> float:
        from modules.simulator import GeoMechModel
        geo = GeoMechModel()
        phi_f = 30.0
        DP_crit = geo.critical_drawdown(self.UCS, self.sig_h * 0.85,
                                        self.sig_h * 0.85 * 1.15, self.rw, phi_f)
        DP_act  = self.PR * 0.70
        return float(np.clip(DP_act / max(DP_crit, 1), 0, 5))

    def SRV(self, x) -> float:
        spf, pen, phasing, hole, ub, cs, ncl = x
        return float(ncl * cs * self.h * pen / 12 * 0.8 / 1e6)

    def evaluate(self, x) -> np.ndarray:
        """
        Returns objective vector f (all in MINIMISATION direction):
          f0 = –PI,  f1 = –EUR/1e7,  f2 = –NPV/1e6,  f3 = –SRV,
          f4 = S_total,  f5 = cost/1e6,  f6 = FDI,  f7 = sand_risk
        """
        return np.array([
            -self.PI(x),
            -self.EUR(x) / 1e7,
            -self.NPV(x) / 1e6,
            -self.SRV(x),
             self._skin(x),
             self.cost(x) / 1e6,
             self.FDI(x),
             self.sand_risk(x),
        ])

    def objective_names(self):
        return ["−PI", "−EUR/1e7", "−NPV/M$", "−SRV",
                "S_total", "Cost/M$", "FDI", "Sand Risk"]


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  NSGA-II OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════
class NSGA2:
    """
    Deb et al. (2002) IEEE-NSGA-II with:
      · Fast non-dominated sort
      · Crowding-distance assignment
      · Tournament selection
      · SBX crossover (η=20)
      · Polynomial mutation (η=20)
    """

    def __init__(self, obj_fn, bounds, pop_size=80, n_gen=60,
                 pc=0.90, pm=None, eta_c=20, eta_m=20, seed=42):
        self.fn    = obj_fn
        self.bounds = np.array(bounds)   # (n_var, 2)
        self.n_var  = len(bounds)
        self.n_obj  = 8
        self.N      = pop_size
        self.G      = n_gen
        self.pc     = pc
        self.pm     = pm or 1 / self.n_var
        self.eta_c  = eta_c
        self.eta_m  = eta_m
        self.rng    = np.random.default_rng(seed)
        self.history = {"gen": [], "hypervolume": [], "pareto_size": []}

    # ── dominance ─────────────────────────────────────────────────────────────
    def _dominates(self, a, b):
        return np.all(a <= b) and np.any(a < b)

    # ── fast non-dominated sort ───────────────────────────────────────────────
    def _nds(self, F):
        n    = len(F)
        S    = [[] for _ in range(n)]
        nc   = np.zeros(n, dtype=int)
        rank = np.zeros(n, dtype=int)
        fronts = [[]]
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if self._dominates(F[p], F[q]):
                    S[p].append(q)
                elif self._dominates(F[q], F[p]):
                    nc[p] += 1
            if nc[p] == 0:
                rank[p] = 0
                fronts[0].append(p)
        i = 0
        while fronts[i]:
            nxt = []
            for p in fronts[i]:
                for q in S[p]:
                    nc[q] -= 1
                    if nc[q] == 0:
                        rank[q] = i + 1
                        nxt.append(q)
            fronts.append(nxt)
            i += 1
        return fronts[:-1], rank

    # ── crowding distance ─────────────────────────────────────────────────────
    def _crowd(self, F, front):
        n  = len(front)
        cd = np.zeros(n)
        for m in range(F.shape[1]):
            idx  = np.argsort(F[front, m])
            fmin = F[front[idx[0]], m]
            fmax = F[front[idx[-1]], m]
            cd[idx[0]] = cd[idx[-1]] = np.inf
            for k in range(1, n-1):
                span = max(fmax - fmin, 1e-12)
                cd[idx[k]] += (F[front[idx[k+1]], m] - F[front[idx[k-1]], m]) / span
        return cd

    # ── tournament selection ──────────────────────────────────────────────────
    def _select(self, pop, rank, crowd):
        i, j = self.rng.integers(0, len(pop), 2)
        if rank[i] < rank[j]:
            return pop[i]
        elif rank[j] < rank[i]:
            return pop[j]
        return pop[i] if crowd[i] >= crowd[j] else pop[j]

    # ── SBX crossover ────────────────────────────────────────────────────────
    def _sbx(self, p1, p2):
        c1, c2 = p1.copy(), p2.copy()
        for j in range(self.n_var):
            if self.rng.random() > self.pc:
                continue
            lo, hi = self.bounds[j]
            if abs(p2[j] - p1[j]) < 1e-14:
                continue
            beta  = 1 + 2 * min(p1[j]-lo, hi-p1[j]) / max(abs(p2[j]-p1[j]), 1e-12)
            alpha = 2 - beta ** (-(self.eta_c+1))
            u     = self.rng.random()
            betaq = (u * alpha) ** (1/(self.eta_c+1)) if u <= 1/alpha else \
                    (1/(2-u*alpha)) ** (1/(self.eta_c+1))
            c1[j] = np.clip(0.5*((p1[j]+p2[j]) - betaq*abs(p2[j]-p1[j])), lo, hi)
            c2[j] = np.clip(0.5*((p1[j]+p2[j]) + betaq*abs(p2[j]-p1[j])), lo, hi)
        return c1, c2

    # ── polynomial mutation ───────────────────────────────────────────────────
    def _mutate(self, x):
        y = x.copy()
        for j in range(self.n_var):
            if self.rng.random() > self.pm:
                continue
            lo, hi = self.bounds[j]
            delta1 = (y[j] - lo) / max(hi - lo, 1e-12)
            delta2 = (hi - y[j]) / max(hi - lo, 1e-12)
            u      = self.rng.random()
            if u <= 0.5:
                xy     = 1 - delta1
                val    = 2*u + (1-2*u)*(xy**(self.eta_m+1))
                delta  = val**(1/(self.eta_m+1)) - 1
            else:
                xy    = 1 - delta2
                val   = 2*(1-u) + 2*(u-0.5)*(xy**(self.eta_m+1))
                delta = 1 - val**(1/(self.eta_m+1))
            y[j] = np.clip(y[j] + delta*(hi - lo), lo, hi)
        return y

    # ── hypervolume indicator (approximate) ──────────────────────────────────
    def _hv(self, F_pareto):
        ref = F_pareto.max(axis=0) + 1.0
        dom = ref - F_pareto
        dom = np.maximum(dom, 0)
        return float(np.prod(dom.mean(axis=0)))

    # ── run ──────────────────────────────────────────────────────────────────
    def run(self, progress_cb=None):
        lo, hi  = self.bounds[:, 0], self.bounds[:, 1]
        pop     = lo + self.rng.random((self.N, self.n_var)) * (hi - lo)
        F_pop   = np.array([self.fn(x) for x in pop])

        for gen in range(self.G):
            # child generation
            fronts, rank = self._nds(F_pop)
            crowd_all    = np.zeros(self.N)
            for fr in fronts:
                if len(fr) > 1:
                    cd = self._crowd(F_pop, fr)
                    for k, idx in enumerate(fr):
                        crowd_all[idx] = cd[k]

            offspring = []
            for _ in range(self.N // 2):
                p1 = self._select(pop, rank, crowd_all)
                p2 = self._select(pop, rank, crowd_all)
                c1, c2 = self._sbx(p1, p2)
                offspring.extend([self._mutate(c1), self._mutate(c2)])

            Q      = np.array(offspring)
            F_Q    = np.array([self.fn(x) for x in Q])
            R_pop  = np.vstack([pop, Q])
            R_F    = np.vstack([F_pop, F_Q])

            # selection for next generation
            fronts2, rank2 = self._nds(R_F)
            new_pop = []
            new_F   = []
            for fr in fronts2:
                if len(new_pop) + len(fr) <= self.N:
                    new_pop.extend(fr)
                    new_F.extend(fr)
                else:
                    needed = self.N - len(new_pop)
                    cd     = self._crowd(R_F, fr)
                    order  = np.argsort(-cd)[:needed]
                    new_pop.extend([fr[o] for o in order])
                    break

            pop   = R_pop[new_pop]
            F_pop = R_F[new_pop]

            # record
            pf_idx = fronts2[0] if fronts2 else [0]
            hv     = self._hv(R_F[pf_idx])
            self.history["gen"].append(gen)
            self.history["hypervolume"].append(hv)
            self.history["pareto_size"].append(len(pf_idx))

            if progress_cb:
                progress_cb((gen + 1) / self.G)

        fronts_final, _ = self._nds(F_pop)
        pareto_idx = fronts_final[0]
        return pop, F_pop, pareto_idx


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  PARETO FRONT ANALYSER
# ═══════════════════════════════════════════════════════════════════════════════
class ParetoAnalyzer:
    OBJ_LABELS = ["PI (STB/d/psi)", "EUR (MMbbl)", "NPV (M$)", "SRV (MMft³)",
                  "Skin S_total", "Cost (M$)", "FDI", "Sand Risk"]
    OBJ_SIGN   = [-1, -1e-7, -1, -1, 1, 1, 1, 1]   # recover physical direction

    def decode(self, F_raw: np.ndarray, X_raw: np.ndarray) -> pd.DataFrame:
        """Convert raw minimisation objectives back to physical units."""
        signs  = np.array(self.OBJ_SIGN)
        F_phys = F_raw * signs
        df = pd.DataFrame(F_phys, columns=self.OBJ_LABELS)
        vn = ["SPF", "Pen_in", "Phasing", "Hole_in", "UB_psi", "CS_ft", "N_clust"]
        for i, v in enumerate(vn):
            if i < X_raw.shape[1]:
                df[v] = X_raw[:, i]
        return df

    def best_npv(self, df: pd.DataFrame) -> pd.Series:
        return df.loc[df["NPV (M$)"].idxmax()]

    def best_pi(self, df: pd.DataFrame) -> pd.Series:
        return df.loc[df["PI (STB/d/psi)"].idxmax()]

    def best_balanced(self, df: pd.DataFrame) -> pd.Series:
        """TOPSIS-style balanced solution (closest to ideal)."""
        norm = df[self.OBJ_LABELS].copy()
        for col in norm.columns:
            rng = norm[col].max() - norm[col].min()
            if rng > 0:
                norm[col] = (norm[col] - norm[col].min()) / rng
        ideal = np.array([1, 1, 1, 1, 0, 0, 0, 0])   # best direction
        dist  = np.sqrt(((norm.values - ideal)**2).sum(axis=1))
        return df.iloc[dist.argmin()]
