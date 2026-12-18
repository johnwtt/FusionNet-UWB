"""Shared sequential range update, used by Python trackers and Numba replay.
Rows: timestamp, anchor index, projected range (mm), robot_v, robot_deg.
IMU convention: theta = theta_sign * robot_deg + theta_offset.
"""
import math
import numpy as np


def event_update(x, P, Q, anchors, aid, distance, dt, v, theta,
                 mode, r, rv, rt, alpha, beta, kappa, bw, limits, adapt):
    n = len(x)
    dt = max(0.0, min(dt, 0.5))
    # SF-KF uses the extended Kalman prediction and scalar range Jacobian.
    if mode == 0:
        c, s = math.cos(x[3]), math.sin(x[3])
        F = np.eye(n)
        F[0, 2], F[1, 2] = c*dt, s*dt
        F[0, 3], F[1, 3] = -x[2]*s*dt, x[2]*c*dt
        x[0] += x[2]*c*dt
        x[1] += x[2]*s*dt
        P = F @ P @ F.T + Q
    else:
        lam = alpha**2 * (n+kappa)-n
        wm = np.full(2*n+1, 0.5/(n+lam))
        wc = wm.copy()
        wm[0] = lam/(n+lam)
        wc[0] = wm[0] + 1-alpha**2+beta
        L = np.linalg.cholesky((n+lam)*P)
        sp = np.empty((2*n+1, n))
        sp[0] = x
        for j in range(n):
            sp[j+1], sp[n+j+1] = x+L[:, j], x-L[:, j]
        for j in range(2*n+1):
            if mode == 4:
                sp[j, 0] += sp[j, 2]*dt
                sp[j, 1] += sp[j, 3]*dt
            elif n == 4:
                sp[j, 0] += sp[j, 2]*math.cos(sp[j, 3])*dt
                sp[j, 1] += sp[j, 2]*math.sin(sp[j, 3])*dt
        x = wm @ sp
        P = adapt*Q.copy()
        for j in range(2*n+1):
            dx = sp[j]-x
            P += wc[j]*np.outer(dx, dx)
    if mode <= 2:
        for index in range(2, 4):
            residual = v-x[2] if index == 2 else (theta-x[3]+math.pi)%(2*math.pi)-math.pi
            variance = rv if index == 2 else rt
            col = P[:, index].copy()
            gain = col/(P[index, index]+variance)
            x += gain*residual
            P -= np.outer(gain, col)
        x[3] = (x[3]+math.pi)%(2*math.pi)-math.pi
    ax, ay = anchors[aid]
    if mode == 0:
        zp = math.sqrt((x[0]-ax)**2+(x[1]-ay)**2)+1e-9
        h = np.zeros(n)
        h[0], h[1] = (x[0]-ax)/zp, (x[1]-ay)/zp
        cross = P @ h
        spread = h @ cross
    else:
        L = np.linalg.cholesky((n+lam)*((P+P.T)/2+np.eye(n)*1e-9))
        sp[0] = x
        for j in range(n):
            sp[j+1], sp[n+j+1] = x+L[:, j], x-L[:, j]
        z = np.empty(2*n+1)
        for j in range(2*n+1):
            z[j] = math.sqrt((sp[j, 0]-ax)**2+(sp[j, 1]-ay)**2)+1e-9
        zp = wm @ z
        cross, spread = np.zeros(n), 0.0
        for j in range(2*n+1):
            dz = z[j]-zp
            cross += wc[j]*(sp[j]-x)*dz
            spread += wc[j]*dz*dz
    residual = distance-zp
    base = x.copy()
    weight = 1.0
    total = max(1e-9, spread+r)
    for iteration in range(3 if mode == 2 or mode == 3 else 1):
        if mode == 2 or mode == 3:
            innovation = distance-(math.sqrt((x[0]-ax)**2+(x[1]-ay)**2)+1e-9)
            weight = max(math.exp(-innovation**2/(2*bw*bw)), 1e-4)
        total = max(1e-9, spread+r/weight)
        x = base+cross/total*residual
    P -= np.outer(cross, cross)/total
    P = (P+P.T)/2 + np.eye(n)*1e-9
    if (mode == 2 or mode == 3) and weight > 0.1:
        innovation = distance-(math.sqrt((x[0]-ax)**2+(x[1]-ay)**2)+1e-9)
        target = (innovation**2-r)/max(spread, 1e-9)
        adapt = 0.9*adapt+0.1*max(limits[0], min(target, limits[1]))
    return x, P, adapt


class EventTracker:
    """One step consumes exactly one anchor measurement; no four-range barrier."""
    def __init__(self, anchors, mode, q, r, rv=1., rt=1., alpha=1e-3,
                 beta=2., kappa=0., bw=1., limits=(1., 1.), sigma=30., window=10):
        self.anchors = np.asarray(anchors, dtype=float).copy()
        self.mode = mode
        self.r, self.rv, self.rt = r, rv, rt
        self.alpha, self.beta, self.kappa = alpha, beta, kappa
        self.bw, self.limits = bw, np.array(limits, dtype=float)
        self.sigma, self.window = sigma, max(1, int(window))
        self.Q = np.diag(q)
        n = len(q)
        self.x = np.zeros(n)
        self.x[:2] = self.anchors.mean(axis=0)
        self.P = np.diag([500.**2, 500.**2] + ([200.**2, math.radians(45)**2] if n == 4 else []))
        if mode == 4:
            self.P[3, 3] = 200.**2
        self._adapt_lam = 1.
        self.initialized = mode != -1
        self.ranges = np.full(len(anchors), np.nan)
        self.history = [[] for _ in anchors]

    def step(self, dt, anchor_index, distance, v_mm_s, theta_deg):
        aid = int(anchor_index)
        self.ranges[aid] = distance
        if self.mode == -1:
            if np.isfinite(self.ranges).all():
                a = 2*(self.anchors[1:]-self.anchors[0])
                b = self.ranges[0]**2-self.ranges[1:]**2 + (self.anchors[1:]**2).sum(axis=1)-(self.anchors[0]**2).sum()
                self.x[:2] = np.linalg.lstsq(a, b, rcond=None)[0]
                self.initialized = True
            return self.x[:2].copy() if self.initialized else np.full(2, np.nan)
        hist = self.history[aid]
        hist.append(float(distance))
        size = 3 if self.mode == 3 else self.window
        del hist[:-size]
        if self.mode == 3:
            weights = np.arange(1, len(hist)+1, dtype=float)
            distance = np.dot(weights, hist)/weights.sum()
        elif self.mode == 4:
            weights = np.exp(-np.arange(len(hist)-1, -1, -1, dtype=float)**2/(2*self.sigma**2))
            distance = np.dot(weights, hist)/weights.sum()
        self.x, self.P, self._adapt_lam = event_update(
            self.x, self.P, self.Q, self.anchors, aid, distance, dt, v_mm_s,
            math.radians(theta_deg), self.mode, self.r, self.rv, self.rt,
            self.alpha, self.beta, self.kappa, self.bw, self.limits, self._adapt_lam)
        return self.x[:2].copy()

    def step_with_lse(self, dt, anchor_index, distance, v_mm_s, theta_deg, lse_tracker):
        """Update the primary algorithm first, then an independent LSE reference.

        Both consume the same projected range event. LSE keeps its own latest
        ranges and returns NaNs until every anchor has been observed.
        """
        pos = self.step(dt, anchor_index, distance, v_mm_s, theta_deg)
        if lse_tracker is self:
            return pos, pos.copy()
        pos_lse = lse_tracker.step(dt, anchor_index, distance, v_mm_s, theta_deg)
        return pos, pos_lse

    def get_log_str(self):
        return f"[{self.label}] x={self.x[0]:.2f}  y={self.x[1]:.2f}"
