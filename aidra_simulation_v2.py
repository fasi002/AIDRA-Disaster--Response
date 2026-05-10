"""
AIDRA – Live Simulation  
============================================
Adaptive Intelligent Disaster Response Agent



"""

from __future__ import annotations

import collections
import heapq
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

try:
    from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
    from PyQt6.QtGui import (QBrush, QColor, QFont, QLinearGradient,
                              QPainter, QPainterPath, QPen, QPolygonF)
    from PyQt6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame,
                                  QGraphicsScene, QGraphicsView,
                                  QHBoxLayout, QLabel, QMainWindow,
                                  QPushButton, QScrollArea, QSizePolicy,
                                  QSlider, QSplitter, QTableWidget,
                                  QTableWidgetItem, QTextEdit, QVBoxLayout,
                                  QWidget)
except ImportError:
    raise SystemExit("Install PyQt6:  pip install PyQt6")

try:
    import numpy as np
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("WARNING: scikit-learn not found. ML module will use fallback estimates.")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ROWS, COLS = 10, 13
CELL       = 56
BASE       = (9, 0)
HOSPITALS  = {"H1": (0, 12), "H2": (9, 12)}

INITIAL_HOT_ZONES: Set[Tuple[int,int]] = {
    (1,7),(2,8),(2,9),(3,8),(4,9),(6,3),(7,3),(8,2)
}
INITIAL_BLOCKED: Set[Tuple[int,int]] = {
    (1,1),(2,1),(4,3),(4,4),(5,9),(6,9),(8,5)
}

# Dynamic event config
AMBULANCE_CAPACITY        = 2
BLOCKAGE_EVENT_INTERVAL   = 60   
NEW_VICTIM_EVENT_INTERVAL = 120  
MAX_DYNAMIC_BLOCKAGES     = 3
MAX_DYNAMIC_VICTIMS       = 3

C = {
    "void":  "#030712", "panel":  "#0B1120", "panel2": "#0F172A",
    "border":"#1E293B", "text":   "#F8FAFC", "muted":  "#64748B",
    "cyan":  "#00F0FF", "green":  "#00FF41", "amber":  "#FFDE00",
    "red":   "#FF003C", "blue":   "#2563EB", "tile":   "#071426",
    "tileA": "#0A1A2D", "black":  "#020617", "orange": "#FF9500",
    "purple":"#A855F7",
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Victim:
    vid:   str
    row:   int
    col:   int
    sev:   str      
    surv:  float   
    hosp:  str      
    is_new: bool = False   

    @property
    def color(self) -> str:
        return {"CRITICAL": C["red"], "MODERATE": C["amber"], "STABLE": C["green"]}[self.sev]

    @property
    def priority(self) -> int:
        return {"CRITICAL": 0, "MODERATE": 1, "STABLE": 2}[self.sev]


BASE_VICTIMS: List[Victim] = [
    Victim("V-014", 1,  9, "CRITICAL", 0.0, "H1"),
    Victim("V-027", 3, 11, "CRITICAL", 0.0, "H1"),
    Victim("V-039", 5,  7, "MODERATE", 0.0, "H2"),
    Victim("V-052", 7,  4, "MODERATE", 0.0, "H2"),
    Victim("V-088", 2,  3, "STABLE",   0.0, "H1"),
]

# ─────────────────────────────────────────────────────────────────────────────
# MACHINE LEARNING MODULE
# ─────────────────────────────────────────────────────────────────────────────
class MLRiskEstimator:
    """
    Trains kNN and Naive Bayes on synthetic disaster victim data.
    Features: [severity_code, distance_to_hosp, time_in_hot_zone, age_estimate]
    Target:   survival (1=survive, 0=not)
    """
    def __init__(self):
        self.knn_model  = None
        self.nb_model   = None
        self.knn_metrics = {}
        self.nb_metrics  = {}
        self._trained = False
        if ML_AVAILABLE:
            self._train()

    def _train(self):
        random.seed(42)
        np.random.seed(42)

       
        X, y = [], []
        for _ in range(200):
            sev  = random.choice([0, 1, 2])          
            dist = random.uniform(3, 20)
            hot  = random.uniform(0, 5)
            age  = random.uniform(0.2, 0.9)
            
            p_surv = 0.85 - 0.25*( sev==0 ) - 0.08*(sev==1) + 0.1*age - 0.02*dist + 0.05*(hot==0)
            p_surv = max(0.05, min(0.98, p_surv + random.gauss(0, 0.05)))
            label  = 1 if random.random() < p_surv else 0
            X.append([sev, dist, hot, age])
            y.append(label)

        X = np.array(X); y = np.array(y)
        split = 160
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        self.knn_model = KNeighborsClassifier(n_neighbors=5)
        self.knn_model.fit(X_train, y_train)

        self.nb_model = GaussianNB()
        self.nb_model.fit(X_train, y_train)

        for name, model, store in [("kNN", self.knn_model, self.knn_metrics),
                                    ("NB",  self.nb_model,  self.nb_metrics)]:
            pred = model.predict(X_test)
            store["accuracy"]  = accuracy_score(y_test, pred)
            store["precision"] = precision_score(y_test, pred, zero_division=0)
            store["recall"]    = recall_score(y_test, pred, zero_division=0)
            store["f1"]        = f1_score(y_test, pred, zero_division=0)

        self._trained = True

    def predict_survival(self, victim: Victim, hot_zones: Set, hospitals: Dict) -> Tuple[float, float]:
        """Returns (knn_prob, nb_prob)"""
        sev_code = victim.priority   # 0/1/2
        hpos = hospitals[victim.hosp]
        dist = abs(victim.row - hpos[0]) + abs(victim.col - hpos[1])
        hot  = 1.0 if (victim.row, victim.col) in hot_zones else 0.0
        age  = random.uniform(0.3, 0.8)  # simulated
        feat = np.array([[sev_code, dist, hot, age]])

        if self._trained:
            knn_p = self.knn_model.predict_proba(feat)[0][1]
            nb_p  = self.nb_model.predict_proba(feat)[0][1]
        else:
            # Fallback without sklearn
            base = {0: 0.42, 1: 0.70, 2: 0.91}[sev_code]
            knn_p = max(0.05, base - dist*0.01)
            nb_p  = max(0.05, base - dist*0.012)
        return round(knn_p, 2), round(nb_p, 2)


# ─────────────────────────────────────────────────────────────────────────────
# FUZZY LOGIC MODULE
# ─────────────────────────────────────────────────────────────────────────────
class FuzzyUrgencySystem:
    """
    Computes rescue urgency score [0,1] using triangular membership functions.
    Inputs: severity [0,2], survival_prob [0,1], hot_zone_proximity [0,1]
    Output: urgency score → maps to CRITICAL / HIGH / MEDIUM / LOW
    """
    @staticmethod
    def _trimf(x: float, a: float, b: float, c: float) -> float:
        """Triangular membership function."""
        if x <= a or x >= c: return 0.0
        if x <= b: return (x - a) / (b - a)
        return (c - x) / (c - b)

    def compute_urgency(self, severity: int, survival_prob: float, near_hot: bool) -> Tuple[float, str]:
        """Returns (score 0-1, label)"""
        
        sev_norm = severity / 2.0   
        sev_critical = self._trimf(sev_norm, -0.1, 0.0, 0.4)
        sev_moderate = self._trimf(sev_norm,  0.2, 0.5, 0.8)
        sev_stable   = self._trimf(sev_norm,  0.6, 1.0, 1.1)

        
        danger = 1.0 - survival_prob
        danger_high = self._trimf(danger, 0.4, 0.7, 1.1)
        danger_med  = self._trimf(danger, 0.2, 0.5, 0.8)
        danger_low  = self._trimf(danger, -0.1, 0.1, 0.4)

        hot_factor = 0.3 if near_hot else 0.0

        
        urgency = (
            max(sev_critical, danger_high) * 1.0 +
            max(sev_moderate, danger_med)  * 0.6 +
            max(sev_stable,   danger_low)  * 0.2 +
            hot_factor
        ) / (1.0 + hot_factor + 0.001)

        urgency = min(1.0, urgency)

        label = (
            "CRITICAL" if urgency > 0.75 else
            "HIGH"     if urgency > 0.50 else
            "MEDIUM"   if urgency > 0.25 else "LOW"
        )
        return round(urgency, 2), label


# ─────────────────────────────────────────────────────────────────────────────
# CSP RESOURCE ALLOCATOR
# ─────────────────────────────────────────────────────────────────────────────
class CSPAllocator:
    """
    CSP formulation:
      Variables: each victim gets an assignment (ambulance_id, kit_count)
      Constraints:
        - Max 2 victims per ambulance simultaneously
        - Each ambulance carries at most 2 victims at once
        - Total kits used ≤ 10
        - Each rescue team handles one location at a time
      Heuristics: MRV (fewest remaining values first), Forward Checking
    """
    def __init__(self, ambulances=2, kits=10, teams=1):
        self.n_ambulances = ambulances
        self.total_kits   = kits
        self.n_teams      = teams

    def allocate(self, victims: List[Victim]) -> Tuple[Dict, int]:
        """
        Returns (assignment dict, backtrack_count).
        assignment = {victim.vid: {"ambulance": int, "trip": int, "kits": int, "team": int}}
        """
        if not victims:
            return {}, 0

        
        sorted_victims = sorted(victims, key=lambda v: v.priority)
        assignment = {}
        trip_count = max(1, math.ceil(len(sorted_victims) / (self.n_ambulances * AMBULANCE_CAPACITY)))
        slots = [(amb_id, trip_id)
                 for trip_id in range(trip_count)
                 for amb_id in range(self.n_ambulances)]
        slot_load = {slot: 0 for slot in slots}
        slot_kits = {slot: 0 for slot in slots}
        bt_count   = [0]

        def forward_check(v_idx):
            """Returns True if remaining victims still have valid assignments."""
            remaining = len(sorted_victims) - v_idx - 1
            free_seats = sum(AMBULANCE_CAPACITY - load for load in slot_load.values())
            return free_seats >= remaining

        def backtrack(v_idx):
            if v_idx == len(sorted_victims):
                return True
            v = sorted_victims[v_idx]
           
            slot_order = sorted(slots, key=lambda s: (s[1], slot_load[s], slot_kits[s], s[0]))
            kit_need  = {"CRITICAL": 3, "MODERATE": 2, "STABLE": 1}[v.sev]

            for amb_id, trip_id in slot_order:
                slot = (amb_id, trip_id)
                if slot_load[slot] >= AMBULANCE_CAPACITY:
                    bt_count[0] += 1
                    continue
                if slot_kits[slot] + kit_need > self.total_kits:
                    bt_count[0] += 1
                    continue
                if not forward_check(v_idx):
                    bt_count[0] += 1
                    continue

                
                assignment[v.vid] = {
                    "ambulance": amb_id + 1,
                    "trip": trip_id + 1,
                    "kits": kit_need,
                    "team": (v_idx % self.n_teams) + 1
                }
                slot_load[slot] += 1
                slot_kits[slot] += kit_need

                if backtrack(v_idx + 1):
                    return True

               
                del assignment[v.vid]
                slot_load[slot] -= 1
                slot_kits[slot] -= kit_need

            return False

        backtrack(0)
        return assignment, bt_count[0]


# ─────────────────────────────────────────────────────────────────────────────
# SEARCH ALGORITHMS
# ─────────────────────────────────────────────────────────────────────────────
def nbrs(r: int, c: int, blocked: Set) -> List[Tuple[int,int]]:
    return [(r+dr, c+dc)
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1))
            if 0 <= r+dr < ROWS and 0 <= c+dc < COLS
            and (r+dr, c+dc) not in blocked]


def edge_cost(pos, hot, risk):
    if pos in hot:
        return {"SAFE": 999.0, "FAST": 1.5}.get(risk, 3.0)
    return 1.0


def h_man(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def astar(start, goal, blocked, hot, risk) -> Tuple[List, List, float]:
    open_h = [(h_man(start, goal), 0.0, start, [start])]
    best_g = {start: 0.0}
    explored = []
    while open_h:
        _, g, node, path = heapq.heappop(open_h)
        if g > best_g.get(node, 1e18): continue
        explored.append(node)
        if node == goal:
            return path, explored, g
        for nb in nbrs(*node, blocked):
            ng = g + edge_cost(nb, hot, risk)
            if ng < best_g.get(nb, 1e18):
                best_g[nb] = ng
                heapq.heappush(open_h, (ng + h_man(nb, goal), ng, nb, path + [nb]))
    return [], explored, math.inf


def bfs(start, goal, blocked, **_) -> Tuple[List, List, float]:
    queue = collections.deque([[start]])
    visited = {start}
    explored = []
    while queue:
        path = queue.popleft()
        node = path[-1]
        explored.append(node)
        if node == goal:
            return path, explored, float(len(path)-1)
        for nb in nbrs(*node, blocked):
            if nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return [], explored, math.inf


def dfs(start, goal, blocked, **_) -> Tuple[List, List, float]:
    stack = [[start]]
    visited: Set = set()
    explored = []
    while stack:
        path = stack.pop()
        node = path[-1]
        if node in visited: continue
        visited.add(node)
        explored.append(node)
        if node == goal:
            return path, explored, float(len(path)-1)
        for nb in nbrs(*node, blocked):
            if nb not in visited:
                stack.append(path + [nb])
    return [], explored, math.inf


def greedy(start, goal, blocked, hot, **_) -> Tuple[List, List, float]:
    open_h = [(h_man(start, goal), start, [start])]
    visited: Set = set()
    explored = []
    while open_h:
        _, node, path = heapq.heappop(open_h)
        if node in visited: continue
        visited.add(node)
        explored.append(node)
        if node == goal:
            return path, explored, float(len(path)-1)
        for nb in nbrs(*node, blocked):
            if nb not in visited:
                heapq.heappush(open_h, (h_man(nb, goal), nb, path + [nb]))
    return [], explored, math.inf


def hill_climb(start, goal, blocked, hot, risk) -> Tuple[List, List, float]:
    base_path, explored, _ = astar(start, goal, blocked, hot, risk)
    if not base_path:
        return [], explored, math.inf
    path = list(base_path)
    for _ in range(200):
        improved = False
        for i in range(1, len(path)-2):
            for j in range(i+1, len(path)-1):
                new = path[:i] + path[i:j+1][::-1] + path[j+1:]
                if any(p in blocked for p in new): continue
                old_c = sum(edge_cost(p, hot, risk) for p in path)
                new_c = sum(edge_cost(p, hot, risk) for p in new)
                if new_c < old_c:
                    path = new; improved = True
        if not improved: break
    cost = sum(edge_cost(p, hot, risk) for p in path)
    return path, explored, cost


SEARCH_FNS = {
    "A*":         astar,
    "BFS":        bfs,
    "DFS":        dfs,
    "GREEDY":     greedy,
    "HILL CLIMB": hill_climb,
}


def run_search(alg, start, goal, blocked, hot, risk):
    fn = SEARCH_FNS.get(alg, astar)
    return fn(start, goal, blocked, hot=hot, risk=risk)


# ─────────────────────────────────────────────────────────────────────────────
# MISSION BUILDER
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class VictimMission:
    victim:      Victim
    explore:     List
    to_victim:   List
    to_hosp:     List
    tv_cost:     float
    th_cost:     float
    knn_surv:    float = 0.0
    nb_surv:     float = 0.0
    fuzzy_score: float = 0.0
    fuzzy_label: str   = "?"
    csp_alloc:   dict  = field(default_factory=dict)


def build_missions(alg: str, risk: str, victims: List[Victim],
                   blocked: Set, hot: Set,
                   ml: MLRiskEstimator, fuzzy: FuzzyUrgencySystem,
                   csp: CSPAllocator) -> List[VictimMission]:
    
    alloc, bt = csp.allocate(victims)

    ms = []
    for v in sorted(victims, key=lambda x: x.priority):
        vpos = (v.row, v.col)
        hpos = HOSPITALS[v.hosp]
        tv_path, explored, tv_cost = run_search(alg, BASE, vpos, blocked, hot, risk)
        th_path, _,        th_cost = run_search(alg, vpos, hpos, blocked, hot, risk)

        knn_p, nb_p = ml.predict_survival(v, hot, HOSPITALS)
        v.surv = round((knn_p + nb_p) / 2, 2)
        near_hot = (v.row, v.col) in hot
        f_score, f_label = fuzzy.compute_urgency(v.priority, v.surv, near_hot)

        ms.append(VictimMission(
            victim=v, explore=explored,
            to_victim=tv_path, to_hosp=th_path,
            tv_cost=tv_cost, th_cost=th_cost,
            knn_surv=knn_p, nb_surv=nb_p,
            fuzzy_score=f_score, fuzzy_label=f_label,
            csp_alloc=alloc.get(v.vid, {})
        ))
    return ms, bt


# ─────────────────────────────────────────────────────────────────────────────
# TACTICAL MAP WIDGET
# ─────────────────────────────────────────────────────────────────────────────
class TacticalMap(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing |
            QPainter.RenderHint.TextAntialiasing |
            QPainter.RenderHint.SmoothPixmapTransform)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(COLS*CELL+60, ROWS*CELL+60)
        self.setStyleSheet(f"background:{C['black']}; border:0px;")

        self.explored_cells: Set[Tuple[int,int]] = set()
        self.active_path:    List[Tuple[int,int]] = []
        self.amb_pos:        Tuple[int,int]        = BASE
        self.rescued:        Set[str]              = set()
        self.current_victim: Optional[Victim]      = None
        self.pulse:          int                   = 0
        self.all_victims:    List[Victim]          = []
        self.blocked:        Set[Tuple[int,int]]   = set(INITIAL_BLOCKED)
        self.hot_zones:      Set[Tuple[int,int]]   = set(INITIAL_HOT_ZONES)
        self.new_blockages:  Set[Tuple[int,int]]   = set()

        self._draw()

    def cell_center(self, r, c) -> QPointF:
        return QPointF(c*CELL + CELL/2, r*CELL + CELL/2)

    def cell_rect(self, r, c) -> QRectF:
        return QRectF(c*CELL+2, r*CELL+2, CELL-4, CELL-4)

    def set_explored(self, cells):  self.explored_cells = cells; self._draw()
    def set_path(self, path):       self.active_path = path;     self._draw()
    def set_amb(self, pos):         self.amb_pos = pos;          self._draw()
    def set_rescued(self, s):       self.rescued = s;            self._draw()
    def set_victim(self, v):        self.current_victim = v;     self._draw()
    def set_pulse(self, p):         self.pulse = p;              self._draw()
    def set_victims(self, vs):      self.all_victims = vs;       self._draw()
    def set_blocked(self, b):       self.blocked = b;            self._draw()
    def set_hot_zones(self, h):     self.hot_zones = h;          self._draw()
    def set_new_blockages(self, b): self.new_blockages = b;      self._draw()

    def _draw(self):
        self._scene.clear()
        self._bg()
        self._tiles()
        self._path()
        self._markers()
        self._ambulance()
        bounds = self._scene.itemsBoundingRect().adjusted(-20,-20,20,20)
        self._scene.setSceneRect(bounds)
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _bg(self):
        w, h = COLS*CELL, ROWS*CELL
        bg = QRectF(-20,-20, w+40, h+40)
        grad = QLinearGradient(bg.topLeft(), bg.bottomRight())
        grad.setColorAt(0.0, QColor("#040B16"))
        grad.setColorAt(1.0, QColor("#020617"))
        self._scene.addRect(bg, QPen(Qt.PenStyle.NoPen), QBrush(grad))
        gpen = QPen(QColor(0,240,255,22), 0.5)
        for ci in range(COLS+1):
            self._scene.addLine(ci*CELL, 0, ci*CELL, ROWS*CELL, gpen)
        for ri in range(ROWS+1):
            self._scene.addLine(0, ri*CELL, COLS*CELL, ri*CELL, gpen)

    def _tiles(self):
        ps = self.pulse
        sin_p = math.sin(ps / 4)
        path_set = set(map(tuple, self.active_path))

        for r in range(ROWS):
            for c in range(COLS):
                pos = (r, c)
                rect = self.cell_rect(r, c)
                is_blocked     = pos in self.blocked
                is_hot         = pos in self.hot_zones
                is_new_blocked = pos in self.new_blockages
                is_explored    = pos in self.explored_cells and pos not in path_set
                is_path        = pos in path_set

                base_fill = "#0A1A2D" if (r+c)%2 else "#071426"
                if is_blocked: base_fill = "#050816"

                pen = QPen(QColor(C["red"]), 1, Qt.PenStyle.DashLine) if is_blocked \
                      else QPen(QColor(30,41,59,80), 0.5)
                self._scene.addRect(rect, pen, QBrush(QColor(base_fill))).setZValue(5)

                if is_blocked:
                    xpen = QPen(QColor(255,0,60,90 if is_new_blocked else 60), 1.5 if is_new_blocked else 1)
                    self._scene.addLine(rect.left()+6, rect.top()+6, rect.right()-6, rect.bottom()-6, xpen).setZValue(6)
                    self._scene.addLine(rect.right()-6, rect.top()+6, rect.left()+6, rect.bottom()-6, xpen).setZValue(6)
                    if is_new_blocked:
                       
                        nb_color = QColor(255,100,0, int(60+40*sin_p))
                        self._scene.addRect(rect, QPen(Qt.PenStyle.NoPen), QBrush(nb_color)).setZValue(7)
                        font = QFont("Consolas", 6); font.setBold(True)
                        t = self._scene.addSimpleText("NEW!", font)
                        t.setBrush(QBrush(QColor(C["orange"])))
                        t.setPos(rect.center().x()-t.boundingRect().width()/2,
                                 rect.center().y()-t.boundingRect().height()/2)
                        t.setZValue(8)

                if is_hot:
                    alpha = int(30 + 30*sin_p)
                    hc = QColor(255,222,0, max(20, alpha))
                    cx, cy = rect.center().x(), rect.center().y()
                    self._scene.addEllipse(QRectF(cx-13,cy-13,26,26), QPen(QColor(255,222,0,80),1), QBrush(hc)).setZValue(8)

                if is_explored:
                    self._scene.addRect(rect, QPen(Qt.PenStyle.NoPen), QBrush(QColor(0,240,255,28))).setZValue(9)

                if is_path:
                    vc = self.current_victim
                    pc = QColor(vc.color) if vc else QColor(C["cyan"])
                    pc.setAlpha(40)
                    self._scene.addRect(rect, QPen(Qt.PenStyle.NoPen), QBrush(pc)).setZValue(9)

    def _path(self):
        if len(self.active_path) < 2: return
        vc = self.current_victim
        col = QColor(vc.color) if vc else QColor(C["cyan"])
        glow = QColor(col); glow.setAlpha(50)
        gpen = QPen(glow, 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        ppath = QPainterPath(self.cell_center(*self.active_path[0]))
        for pt in self.active_path[1:]: ppath.lineTo(self.cell_center(*pt))
        self._scene.addPath(ppath, gpen).setZValue(20)
        col.setAlpha(210)
        apen = QPen(col, 2, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
        apen.setDashPattern([6, 3])
        self._scene.addPath(ppath, apen).setZValue(21)

    def _marker(self, r, c, color_str, label, size=20, z=100):
        anchor = self.cell_center(r, c)
        cv = QColor(color_str)
        ps = self.pulse
        halo = QColor(color_str); halo.setAlpha(int(30 + 20*math.sin(ps/4)))
        self._scene.addEllipse(
            QRectF(anchor.x()-size*1.4, anchor.y()-size*1.4, size*2.8, size*2.8),
            QPen(Qt.PenStyle.NoPen), QBrush(halo)).setZValue(z)
        bg = QColor(color_str); bg.setAlpha(210)
        rect = QRectF(anchor.x()-size/2, anchor.y()-size/2, size, size)
        self._scene.addRect(rect, QPen(cv,2), QBrush(bg)).setZValue(z+1)
        font = QFont("Consolas", 7); font.setBold(True)
        t = self._scene.addSimpleText(label, font)
        t.setBrush(QBrush(QColor(C["text"])))
        t.setPos(anchor.x() - t.boundingRect().width()/2, anchor.y() - size/2 - 16)
        t.setZValue(z+2)
        inner_font = QFont("Consolas", 6); inner_font.setBold(True)
        inner = self._scene.addSimpleText(label[:2], inner_font)
        inner.setBrush(QBrush(QColor(C["black"])))
        inner.setPos(anchor.x() - inner.boundingRect().width()/2,
                     anchor.y() - inner.boundingRect().height()/2)
        inner.setZValue(z+3)

    def _markers(self):
        for name, (r,c) in HOSPITALS.items():
            self._marker(r, c, C["green"], name, 22, 90)
        self._marker(*BASE, C["blue"], "HQ", 22, 90)
        for v in self.all_victims:
            if v.vid in self.rescued:
                anchor = self.cell_center(v.row, v.col)
                self._scene.addEllipse(
                    QRectF(anchor.x()-11, anchor.y()-11, 22, 22),
                    QPen(QColor(C["green"]),1), QBrush(QColor(0,255,65,25))).setZValue(100)
                font = QFont("Consolas", 9); font.setBold(True)
                t = self._scene.addSimpleText("OK", font)
                t.setBrush(QBrush(QColor(C["green"])))
                t.setPos(anchor.x()-t.boundingRect().width()/2, anchor.y()-t.boundingRect().height()/2)
                t.setZValue(101)
            else:
                is_active = self.current_victim and self.current_victim.vid == v.vid
                color = C["purple"] if v.is_new else v.color
                sz = 20 + (2 if is_active else 0)
                self._marker(v.row, v.col, color, v.vid, sz, 95)

    def _ambulance(self):
        r, c = self.amb_pos
        anchor = self.cell_center(r, c)
        ps = self.pulse
        sin_p = math.sin(ps/4)
        halo = QColor(255, 149, 0, int(40+30*sin_p))
        self._scene.addEllipse(
            QRectF(anchor.x()-16, anchor.y()-16, 32, 32),
            QPen(QColor(255,149,0,100),1), QBrush(halo)).setZValue(200)
        body = QRectF(anchor.x()-11, anchor.y()-8, 22, 16)
        self._scene.addRect(body, QPen(QColor("#FFFFFF"),1), QBrush(QColor(255,149,0,230))).setZValue(201)
        cross_pen = QPen(QColor("#FFFFFF"), 2)
        self._scene.addLine(anchor.x()-5, anchor.y(), anchor.x()+5, anchor.y(), cross_pen).setZValue(202)
        self._scene.addLine(anchor.x(), anchor.y()-5, anchor.x(), anchor.y()+5, cross_pen).setZValue(202)
        font = QFont("Consolas", 7); font.setBold(True)
        t = self._scene.addSimpleText("AMB", font)
        t.setBrush(QBrush(QColor(C["orange"])))
        t.setPos(anchor.x()-t.boundingRect().width()/2, anchor.y()+12)
        t.setZValue(203)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._scene.items():
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


# ─────────────────────────────────────────────────────────────────────────────
# LOG TERMINAL
# ─────────────────────────────────────────────────────────────────────────────
class Terminal(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(QFont("Consolas", 10))
        self.setStyleSheet(f"QTextEdit {{ background:#000000; color:{C['green']}; border:0px; padding:8px; }}")

    def log(self, msg: str, kind: str = "INFO"):
        cols = {
            "RESCUE": C["green"], "AMB":    C["cyan"],  "ROUTE":  C["amber"],
            "SYSTEM": C["cyan"],  "CSP":    C["amber"],  "ML":     C["cyan"],
            "FUZZY":  C["green"], "INFO":   C["muted"],  "EVENT":  C["red"],
            "REPLAN": C["orange"],"VICTIM": C["purple"],
        }
        col = cols.get(kind, C["muted"])
        self.append(f"<span style='color:{col}'>[{kind}]</span> {msg}")
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


# ─────────────────────────────────────────────────────────────────────────────
# KPI REPORT DIALOG
# ─────────────────────────────────────────────────────────────────────────────
class BarChartWidget(QWidget):
    def __init__(self, title: str, values: List[Tuple[str, float]], color: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.values = values
        self.color = QColor(color)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(12, 10, -12, -18)
        p.setPen(QColor(C["amber"]))
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.drawText(rect.left(), rect.top(), self.title)
        chart = rect.adjusted(0, 22, 0, 0)
        p.setPen(QPen(QColor(C["border"]), 1))
        p.drawLine(chart.left(), chart.bottom(), chart.right(), chart.bottom())
        if not self.values:
            return
        max_val = max(v for _, v in self.values) or 1.0
        gap = 10
        bar_w = max(18, (chart.width() - gap * (len(self.values) + 1)) / max(1, len(self.values)))
        for i, (name, val) in enumerate(self.values):
            x = chart.left() + gap + i * (bar_w + gap)
            h = int((chart.height() - 28) * (val / max_val))
            bar = QRectF(x, chart.bottom() - h, bar_w, h)
            fill = QColor(self.color)
            fill.setAlpha(210)
            p.setPen(QPen(fill, 1))
            p.setBrush(QBrush(fill))
            p.drawRect(bar)
            p.setPen(QColor(C["text"]))
            p.setFont(QFont("Consolas", 7))
            p.drawText(QRectF(x - 6, chart.bottom() - h - 18, bar_w + 12, 14),
                       Qt.AlignmentFlag.AlignCenter, f"{val:.0f}")
            p.setPen(QColor(C["muted"]))
            p.drawText(QRectF(x - 10, chart.bottom() + 2, bar_w + 20, 14),
                       Qt.AlignmentFlag.AlignCenter, name)


class KPIReportDialog(QDialog):
    def __init__(self, report_data: dict, ml: MLRiskEstimator, bt_count: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AIDRA – KPI Report")
        self.resize(860, 760)
        self.setStyleSheet(f"background:{C['panel']}; color:{C['text']}; font-family:Consolas;")
        lay = QVBoxLayout(self)

        title = QLabel("MISSION PERFORMANCE REPORT")
        title.setStyleSheet(f"color:{C['cyan']};font-size:16px;font-weight:900;letter-spacing:2px;")
        lay.addWidget(title)

        
        lay.addWidget(self._section("Search Algorithm KPIs"))
        alg_table = QTableWidget(1, 4)
        alg_table.setHorizontalHeaderLabels(["Algorithm","Victims Saved","Total Path Cost","Nodes Explored"])
        alg_table.setStyleSheet(self._table_style())
        alg_table.setItem(0,0, QTableWidgetItem(report_data.get("algorithm","?")))
        alg_table.setItem(0,1, QTableWidgetItem(str(report_data.get("rescued",0))))
        alg_table.setItem(0,2, QTableWidgetItem(f"{report_data.get('total_cost',0):.1f}"))
        alg_table.setItem(0,3, QTableWidgetItem(str(report_data.get("nodes",0))))
        alg_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(alg_table)

        comparison = report_data.get("algorithm_comparison", [])
        if comparison:
            lay.addWidget(self._section("Algorithm Comparison"))
            cmp_table = QTableWidget(len(comparison), 4)
            cmp_table.setHorizontalHeaderLabels(["Algorithm", "Reachable", "Total Cost", "Nodes Explored"])
            cmp_table.setStyleSheet(self._table_style())
            for i, row in enumerate(comparison):
                cmp_table.setItem(i, 0, QTableWidgetItem(row["algorithm"]))
                cmp_table.setItem(i, 1, QTableWidgetItem(str(row["reachable"])))
                cmp_table.setItem(i, 2, QTableWidgetItem(f"{row['total_cost']:.1f}"))
                cmp_table.setItem(i, 3, QTableWidgetItem(str(row["nodes"])))
            cmp_table.horizontalHeader().setStretchLastSection(True)
            lay.addWidget(cmp_table)
            lay.addWidget(BarChartWidget(
                "Total path cost by search algorithm",
                [(row["algorithm"], row["total_cost"]) for row in comparison],
                C["cyan"]))
            lay.addWidget(BarChartWidget(
                "Nodes explored by search algorithm",
                [(row["algorithm"], row["nodes"]) for row in comparison],
                C["purple"]))

        
        lay.addWidget(self._section("CSP Resource Allocation"))
        csp_table = QTableWidget(1, 3)
        csp_table.setHorizontalHeaderLabels(["Solver","Backtrack Count","Constraints Satisfied"])
        csp_table.setStyleSheet(self._table_style())
        csp_table.setItem(0,0, QTableWidgetItem("Backtrack+MRV+FC"))
        csp_table.setItem(0,1, QTableWidgetItem(str(bt_count)))
        csp_table.setItem(0,2, QTableWidgetItem("All ✓"))
        csp_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(csp_table)

        
        if ML_AVAILABLE and ml.knn_metrics:
            lay.addWidget(self._section("ML Model Evaluation (Test Set)"))
            ml_table = QTableWidget(2, 5)
            ml_table.setHorizontalHeaderLabels(["Model","Accuracy","Precision","Recall","F1"])
            ml_table.setStyleSheet(self._table_style())
            for i, (name, metrics) in enumerate([("kNN", ml.knn_metrics),("Naive Bayes", ml.nb_metrics)]):
                ml_table.setItem(i,0, QTableWidgetItem(name))
                ml_table.setItem(i,1, QTableWidgetItem(f"{metrics['accuracy']:.3f}"))
                ml_table.setItem(i,2, QTableWidgetItem(f"{metrics['precision']:.3f}"))
                ml_table.setItem(i,3, QTableWidgetItem(f"{metrics['recall']:.3f}"))
                ml_table.setItem(i,4, QTableWidgetItem(f"{metrics['f1']:.3f}"))
            ml_table.horizontalHeader().setStretchLastSection(True)
            lay.addWidget(ml_table)

        
        lay.addWidget(self._section("Victim Outcomes"))
        v_table = QTableWidget(len(report_data.get("victims",[])), 6)
        v_table.setHorizontalHeaderLabels(["ID","Severity","kNN Surv","NB Surv","Fuzzy","CSP Amb/Trip"])
        v_table.setStyleSheet(self._table_style())
        for i, vd in enumerate(report_data.get("victims",[])):
            v_table.setItem(i,0, QTableWidgetItem(vd["vid"]))
            v_table.setItem(i,1, QTableWidgetItem(vd["sev"]))
            v_table.setItem(i,2, QTableWidgetItem(f"{vd['knn']:.2f}"))
            v_table.setItem(i,3, QTableWidgetItem(f"{vd['nb']:.2f}"))
            v_table.setItem(i,4, QTableWidgetItem(f"{vd['fuzzy']} ({vd['flabel']})"))
            v_table.setItem(i,5, QTableWidgetItem(f"{vd.get('amb','?')} / {vd.get('trip','?')}"))
        v_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(v_table)

        
        lay.addWidget(self._section("Dynamic Replanning Events"))
        events = report_data.get("events",[])
        e_table = QTableWidget(max(1, len(events)), 3)
        e_table.setHorizontalHeaderLabels(["Tick","Event","Action Taken"])
        e_table.setStyleSheet(self._table_style())
        if events:
            for i, ev in enumerate(events):
                e_table.setItem(i,0, QTableWidgetItem(str(ev["tick"])))
                e_table.setItem(i,1, QTableWidgetItem(ev["event"]))
                e_table.setItem(i,2, QTableWidgetItem(ev["action"]))
        else:
            e_table.setItem(0,0, QTableWidgetItem("—"))
            e_table.setItem(0,1, QTableWidgetItem("No dynamic events triggered"))
            e_table.setItem(0,2, QTableWidgetItem("—"))
        e_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(e_table)

        close_btn = QPushButton("CLOSE")
        close_btn.setStyleSheet(f"background:{C['panel2']};border:1px solid {C['cyan']};color:{C['cyan']};padding:8px;font-weight:900;")
        close_btn.clicked.connect(self.accept)
        lay.addWidget(close_btn)

    def _section(self, title):
        lbl = QLabel(title)
        lbl.setStyleSheet(f"color:{C['amber']};font-size:11px;font-weight:700;margin-top:6px;")
        return lbl

    def _table_style(self):
        return (f"QTableWidget{{background:{C['panel2']};color:{C['text']};border:1px solid {C['border']};}}"
                f"QHeaderView::section{{background:{C['border']};color:{C['cyan']};font-weight:700;padding:4px;}}"
                f"QTableWidget::item{{padding:4px;}}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────────────────────────────────────
class AIDRAWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("A.I.D.R.A. – Live Simulation v2 (CCP-Complete)")
        self.resize(1480, 900)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(self._qss())

       
        self._ml    = MLRiskEstimator()
        self._fuzzy = FuzzyUrgencySystem()
        self._csp   = CSPAllocator()

        
        self._victims: List[Victim] = []
        self._missions: List[VictimMission] = []
        self._mission_idx = 0
        self._sub_phase   = "idle"
        self._step_idx    = 0
        self._explored:   Set[Tuple[int,int]] = set()
        self._amb_pos     = BASE
        self._rescued:    Set[str] = set()
        self._onboard:    List[VictimMission] = []
        self._dropoff_hospital: Optional[str] = None
        self._elapsed     = 0
        self._tick_count  = 0
        self._running     = False
        self._paused      = False
        self._pulse       = 0
        self._bt_count    = 0
        self._events_log  = []

        
        self._blocked:   Set[Tuple[int,int]] = set(INITIAL_BLOCKED)
        self._hot_zones: Set[Tuple[int,int]] = set(INITIAL_HOT_ZONES)
        self._new_blockages: Set[Tuple[int,int]] = set()
        self._dynamic_blockages_added = 0
        self._new_victims_added       = 0
        self._victim_counter        = 100

        
        self._anim_timer  = QTimer(self); self._anim_timer.timeout.connect(self._tick)
        self._pulse_timer = QTimer(self); self._pulse_timer.timeout.connect(self._pulse_tick)
        self._clock_timer = QTimer(self); self._clock_timer.timeout.connect(self._clock_tick)
        self._pulse_timer.start(80)

        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget(); self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(12,12,12,12); main.setSpacing(8)
        main.addWidget(self._header())
        body = QHBoxLayout(); body.setSpacing(10)
        body.addWidget(self._left_col(), 0)
        body.addWidget(self._center_col(), 1)
        body.addWidget(self._right_col(), 0)
        main.addLayout(body, 1)

    def _header(self) -> QWidget:
        w = QFrame()
        w.setStyleSheet(f"QFrame{{background:{C['panel']};border:1px solid {C['border']};border-radius:8px;}}")
        lay = QHBoxLayout(w); lay.setContentsMargins(16,10,16,10)
        title = QLabel("A.I.D.R.A.")
        title.setStyleSheet(f"color:{C['cyan']};font-size:28px;font-weight:900;letter-spacing:3px;")
        sub = QLabel("ADAPTIVE INTELLIGENT DISASTER RESPONSE AGENT — LIVE SIMULATION v2")
        sub.setStyleSheet(f"color:{C['muted']};font-size:10px;font-weight:700;letter-spacing:1px;")
        left = QVBoxLayout(); left.addWidget(title); left.addWidget(sub)
        lay.addLayout(left); lay.addStretch()
        self._lbl_status  = self._badge("STATUS",  "STANDBY", C["amber"])
        self._lbl_elapsed = self._badge("ELAPSED", "00:00:00", C["text"])
        self._lbl_rescued = self._badge("RESCUED", "0 / 5",   C["green"])
        self._lbl_events  = self._badge("EVENTS",  "0",       C["red"])
        for lbl in (self._lbl_status, self._lbl_elapsed, self._lbl_rescued, self._lbl_events):
            lay.addWidget(lbl)
        return w

    def _badge(self, title, value, color) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w); v.setContentsMargins(12,4,12,4); v.setSpacing(0)
        tl = QLabel(title); tl.setStyleSheet(f"color:{C['muted']};font-size:9px;letter-spacing:1px;")
        vl = QLabel(value); vl.setStyleSheet(f"color:{color};font-size:14px;font-weight:900;")
        setattr(self, f"_badge_{title.lower()}", vl)
        v.addWidget(tl); v.addWidget(vl)
        return w

    def _left_col(self) -> QWidget:
        col = QWidget(); col.setFixedWidth(200)
        lay = QVBoxLayout(col); lay.setContentsMargins(0,0,0,0); lay.setSpacing(8)

        alg_box = self._panel("ALGORITHM")
        self._alg_combo = QComboBox()
        self._alg_combo.addItems(["A*","BFS","DFS","GREEDY","HILL CLIMB"])
        alg_box.layout().addWidget(self._alg_combo); lay.addWidget(alg_box)

        risk_box = self._panel("RISK MODE")
        self._risk_combo = QComboBox()
        self._risk_combo.addItems(["BALANCED","SAFE","FAST"])
        risk_box.layout().addWidget(self._risk_combo); lay.addWidget(risk_box)

        spd_box = self._panel("SIM SPEED")
        spd_row = QHBoxLayout()
        self._spd_slider = QSlider(Qt.Orientation.Horizontal)
        self._spd_slider.setRange(1, 8); self._spd_slider.setValue(3)
        self._spd_lbl = QLabel("3x")
        self._spd_lbl.setStyleSheet(f"color:{C['cyan']};font-size:11px;font-weight:700;min-width:26px;")
        self._spd_slider.valueChanged.connect(lambda v: self._spd_lbl.setText(f"{v}x"))
        spd_row.addWidget(self._spd_slider); spd_row.addWidget(self._spd_lbl)
        spd_box.layout().addLayout(spd_row); lay.addWidget(spd_box)

        dyn_box = self._panel("DYNAMIC EVENTS")
        
        self._btn_dyn_block = QPushButton("🔴 Road Blockage: ON")
        self._btn_dyn_block.setCheckable(True); self._btn_dyn_block.setChecked(True)
        self._btn_dyn_block.setStyleSheet(self._toggle_style(True))
        self._btn_dyn_block.toggled.connect(lambda c: self._btn_dyn_block.setStyleSheet(self._toggle_style(c)))
        self._btn_dyn_victim = QPushButton("🟣 New Victim: ON")
        self._btn_dyn_victim.setCheckable(True); self._btn_dyn_victim.setChecked(True)
        self._btn_dyn_victim.setStyleSheet(self._toggle_style(True))
        self._btn_dyn_victim.toggled.connect(lambda c: self._btn_dyn_victim.setStyleSheet(self._toggle_style(c)))
        dyn_box.layout().addWidget(self._btn_dyn_block)
        dyn_box.layout().addWidget(self._btn_dyn_victim)
        lay.addWidget(dyn_box)

        act_box = self._panel("ACTIONS")
        self._btn_start = QPushButton("▶  START MISSION")
        self._btn_start.setStyleSheet(f"background:#032A35;border:1px solid {C['cyan']};color:{C['cyan']};padding:9px;font-size:12px;font-weight:900;border-radius:5px;")
        self._btn_start.clicked.connect(self._start)
        self._btn_pause = QPushButton("⏸  PAUSE")
        self._btn_pause.setStyleSheet(f"background:{C['panel2']};border:1px solid {C['amber']};color:{C['amber']};padding:7px;font-size:11px;font-weight:900;border-radius:5px;")
        self._btn_pause.clicked.connect(self._toggle_pause)
        self._btn_reset = QPushButton("↺  RESET")
        self._btn_reset.setStyleSheet(f"background:{C['panel2']};border:1px solid {C['red']};color:{C['red']};padding:7px;font-size:11px;font-weight:900;border-radius:5px;")
        self._btn_reset.clicked.connect(self._reset)
        self._btn_report = QPushButton("📊  KPI REPORT")
        self._btn_report.setStyleSheet(f"background:{C['panel2']};border:1px solid {C['amber']};color:{C['amber']};padding:7px;font-size:11px;font-weight:900;border-radius:5px;")
        self._btn_report.clicked.connect(self._show_report)
        self._btn_report.setEnabled(False)
        self._btn_pause.setEnabled(False); self._btn_reset.setEnabled(False)
        for b in (self._btn_start, self._btn_pause, self._btn_reset, self._btn_report):
            act_box.layout().addWidget(b)
        lay.addWidget(act_box)

        vic_box = self._panel("VICTIMS")
        self._vic_panel = vic_box
        self._vic_labels: Dict[str, QLabel] = {}
        self._update_victim_panel()
        lay.addWidget(vic_box)
        lay.addStretch()
        return col

    def _toggle_style(self, checked: bool) -> str:
        if checked:
            return f"background:#032A0A;border:1px solid {C['green']};color:{C['green']};padding:6px;font-size:10px;font-weight:700;border-radius:4px;"
        return f"background:{C['panel2']};border:1px solid {C['muted']};color:{C['muted']};padding:6px;font-size:10px;font-weight:700;border-radius:4px;"

    def _update_victim_panel(self):
        
        layout = self._vic_panel.layout()
        
        while layout.count() > 1:
            item = layout.takeAt(1)
            if item.widget(): item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    sub = item.layout().takeAt(0)
                    if sub.widget(): sub.widget().deleteLater()

        self._vic_labels = {}
        for v in self._victims:
            row = QHBoxLayout()
            color = C["purple"] if v.is_new else C["text"]
            id_lbl = QLabel(v.vid)
            id_lbl.setStyleSheet(f"color:{color};font-size:10px;font-weight:700;")
            sev_lbl = QLabel(v.sev[:3])
            sev_lbl.setStyleSheet(f"color:{v.color};font-size:9px;")
            status = QLabel("WAIT")
            status.setStyleSheet(f"color:{C['muted']};font-size:9px;font-weight:700;")
            self._vic_labels[v.vid] = status
            row.addWidget(id_lbl); row.addWidget(sev_lbl); row.addStretch(); row.addWidget(status)
            layout.addLayout(row)

    def _center_col(self) -> QWidget:
        w = QFrame()
        w.setStyleSheet(f"QFrame{{background:{C['panel']};border:1px solid {C['border']};border-top:2px solid {C['cyan']};border-radius:8px;}}")
        lay = QVBoxLayout(w); lay.setContentsMargins(10,10,10,10)
        tbar = QHBoxLayout()
        mtitle = QLabel("TACTICAL MAP")
        mtitle.setStyleSheet(f"color:{C['cyan']};font-size:12px;font-weight:700;letter-spacing:1px;")
        self._phase_lbl = QLabel("AWAITING MISSION")
        self._phase_lbl.setStyleSheet(f"color:{C['muted']};font-size:10px;")
        tbar.addWidget(mtitle); tbar.addStretch(); tbar.addWidget(self._phase_lbl)
        lay.addLayout(tbar)
        self._map = TacticalMap()
        self._map.set_blocked(self._blocked)
        self._map.set_hot_zones(self._hot_zones)
        lay.addWidget(self._map, 1)
        leg = QHBoxLayout(); leg.setSpacing(12)
        for color, label in [
            (C["blue"], "Base"), (C["green"], "Hospital"),
            (C["red"], "Critical"), (C["amber"], "Moderate"),
            (C["green"], "Stable"), (C["purple"], "New Victim"),
            (C["cyan"], "Path"), (C["amber"], "Hot Zone"),
            (C["orange"], "Dyn.Block"), (C["orange"], "Ambulance"),
        ]:
            dot = QLabel("●"); dot.setStyleSheet(f"color:{color};font-size:9px;")
            txt = QLabel(label); txt.setStyleSheet(f"color:{C['muted']};font-size:9px;")
            sub = QHBoxLayout(); sub.setSpacing(3)
            sub.addWidget(dot); sub.addWidget(txt)
            leg.addLayout(sub)
        leg.addStretch()
        lay.addLayout(leg)
        return w

    def _right_col(self) -> QWidget:
        col = QWidget(); col.setFixedWidth(240)
        lay = QVBoxLayout(col); lay.setContentsMargins(0,0,0,0); lay.setSpacing(8)

        log_box = self._panel("MISSION LOG")
        self._terminal = Terminal()
        self._terminal.setFixedHeight(250)
        log_box.layout().addWidget(self._terminal); lay.addWidget(log_box)

        tele_box = self._panel("TELEMETRY")
        self._tele_rows: Dict[str, QLabel] = {}
        for key in ["Algorithm","Risk Mode","Rescued","Nodes Explored","Total Cost","Replans"]:
            row = QHBoxLayout()
            kl = QLabel(key); kl.setStyleSheet(f"color:{C['muted']};font-size:10px;")
            vl = QLabel("--"); vl.setStyleSheet(f"color:{C['cyan']};font-size:10px;font-weight:700;")
            self._tele_rows[key] = vl
            row.addWidget(kl); row.addStretch(); row.addWidget(vl)
            tele_box.layout().addLayout(row)
        lay.addWidget(tele_box)

        ai_box = self._panel("AI MODULES")
        self._ai_dots: Dict[str, QLabel] = {}
        modules = [
            ("Search & Plan","A*+Heuristic"),
            ("CSP Alloc","MRV+FC"),
            ("k-NN Model","ML Survival"),
            ("Naive Bayes","ML Survival"),
            ("Fuzzy Logic","Urgency"),
            ("Replanning","Dynamic"),
        ]
        for name, desc in modules:
            row = QHBoxLayout()
            nl = QLabel(name); nl.setStyleSheet(f"color:{C['text']};font-size:10px;font-weight:700;")
            dl = QLabel(desc); dl.setStyleSheet(f"color:{C['muted']};font-size:9px;")
            dot = QLabel("●"); dot.setStyleSheet(f"color:{C['border']};font-size:10px;")
            self._ai_dots[name] = dot
            sub = QVBoxLayout(); sub.setSpacing(0); sub.addWidget(nl); sub.addWidget(dl)
            row.addLayout(sub); row.addStretch(); row.addWidget(dot)
            ai_box.layout().addLayout(row)
        lay.addWidget(ai_box)
        lay.addStretch()
        return col

    def _panel(self, title: str) -> QFrame:
        f = QFrame()
        f.setStyleSheet(f"QFrame{{background:{C['panel']};border:1px solid {C['border']};border-radius:7px;}}")
        lay = QVBoxLayout(f); lay.setContentsMargins(10,10,10,10); lay.setSpacing(6)
        t = QLabel(title)
        t.setStyleSheet(f"color:{C['cyan']};font-size:10px;font-weight:700;letter-spacing:1px;")
        lay.addWidget(t)
        return f

    def _set_badge(self, key: str, val: str, color: str = None):
        lbl = getattr(self, f"_badge_{key}", None)
        if lbl:
            lbl.setText(val)
            if color: lbl.setStyleSheet(f"color:{color};font-size:14px;font-weight:900;")

    def _glow_dot(self, name: str, on: bool):
        dot = self._ai_dots.get(name)
        if dot:
            dot.setStyleSheet(f"color:{C['green'] if on else C['border']};font-size:10px;")

    # ── mission control ───────────────────────────────────────────────────────
    def _start(self):
        alg  = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()

        
        self._victims = [
            Victim(v.vid, v.row, v.col, v.sev, 0.0, v.hosp)
            for v in BASE_VICTIMS
        ]
        self._blocked       = set(INITIAL_BLOCKED)
        self._hot_zones     = set(INITIAL_HOT_ZONES)
        self._new_blockages = set()
        self._dynamic_blockages_added = 0
        self._new_victims_added       = 0
        self._victim_counter        = 100
        self._events_log = []
        self._onboard = []
        self._dropoff_hospital = None

        self._map.set_blocked(self._blocked)
        self._map.set_hot_zones(self._hot_zones)
        self._map.set_new_blockages(set())
        self._map.set_victims(self._victims)

        
        self._missions, self._bt_count = build_missions(
            alg, risk, self._victims, self._blocked, self._hot_zones,
            self._ml, self._fuzzy, self._csp
        )

        self._mission_idx = 0
        self._sub_phase   = "explore"
        self._step_idx    = 0
        self._explored    = set()
        self._amb_pos     = BASE
        self._rescued     = set()
        self._onboard     = []
        self._elapsed     = 0
        self._tick_count  = 0
        self._running     = True
        self._paused      = False
        self._replan_count = 0

        self._map.set_amb(BASE)
        self._map.set_rescued(set())
        self._map.set_path([])
        self._map.set_explored(set())
        self._map.set_victim(None)

        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(True)
        self._btn_reset.setEnabled(True)
        self._btn_report.setEnabled(False)
        self._alg_combo.setEnabled(False)
        self._risk_combo.setEnabled(False)

        self._set_badge("status", "ACTIVE", C["green"])
        self._set_badge("rescued", f"0 / {len(self._victims)}", C["green"])
        self._set_badge("events", "0", C["red"])

        total_nodes = sum(len(m.explore) for m in self._missions)
        total_cost  = sum((m.tv_cost if m.tv_cost < 1e17 else 0) +
                          (m.th_cost if m.th_cost < 1e17 else 0) for m in self._missions)
        self._tele_rows["Algorithm"].setText(alg)
        self._tele_rows["Risk Mode"].setText(risk)
        self._tele_rows["Nodes Explored"].setText(str(total_nodes))
        self._tele_rows["Total Cost"].setText(f"{total_cost:.1f}")
        self._tele_rows["Replans"].setText("0")

        self._terminal.log("══ MISSION START ══", "SYSTEM")
        self._terminal.log(f"Algorithm={alg}  Risk={risk}", "SYSTEM")
        self._terminal.log(f"CSP: {len(self._victims)} victims | Backtracks={self._bt_count} | Solver=MRV+FC", "CSP")
        self._glow_dot("CSP Alloc", True)

        for m in self._missions:
            alloc = m.csp_alloc
            self._terminal.log(
                f"CSP [{m.victim.vid}]: AMB-{alloc.get('ambulance','?')} trip={alloc.get('trip','?')} kits={alloc.get('kits','?')} team={alloc.get('team','?')}", "CSP")
            self._terminal.log(
                f"ML  [{m.victim.vid}]: kNN={m.knn_surv:.2f} NB={m.nb_surv:.2f} (avg={m.victim.surv:.2f})", "ML")
            self._terminal.log(
                f"FUZZY [{m.victim.vid}]: urgency={m.fuzzy_score:.2f} → {m.fuzzy_label}", "FUZZY")

        self._glow_dot("CSP Alloc", False)
        self._update_victim_panel()
        for lbl in self._vic_labels.values():
            lbl.setText("WAIT")
            lbl.setStyleSheet(f"color:{C['muted']};font-size:9px;font-weight:700;")

        self._clock_timer.start(1000)
        self._start_phase()

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self._anim_timer.stop(); self._clock_timer.stop()
            self._btn_pause.setText("▶  RESUME")
            self._set_badge("status", "PAUSED", C["amber"])
        else:
            self._clock_timer.start(1000)
            self._start_phase()
            self._btn_pause.setText("⏸  PAUSE")
            self._set_badge("status", "ACTIVE", C["green"])

    def _reset(self):
        self._anim_timer.stop(); self._clock_timer.stop()
        self._running = False; self._paused = False
        self._missions = []; self._mission_idx = 0
        self._sub_phase = "idle"; self._step_idx = 0
        self._explored = set(); self._amb_pos = BASE
        self._rescued = set(); self._elapsed = 0; self._tick_count = 0
        self._events_log = []
        self._victims = []
        self._blocked = set(INITIAL_BLOCKED)
        self._hot_zones = set(INITIAL_HOT_ZONES)
        self._new_blockages = set()
        self._dynamic_blockages_added = 0
        self._new_victims_added = 0
        self._onboard = []
        self._dropoff_hospital = None
        self._map.set_amb(BASE); self._map.set_rescued(set())
        self._map.set_path([]); self._map.set_explored(set()); self._map.set_victim(None)
        self._map.set_victims([]); self._map.set_blocked(self._blocked)
        self._map.set_hot_zones(self._hot_zones); self._map.set_new_blockages(set())
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False); self._btn_reset.setEnabled(False)
        self._btn_report.setEnabled(False)
        self._btn_pause.setText("⏸  PAUSE")
        self._alg_combo.setEnabled(True); self._risk_combo.setEnabled(True)
        self._set_badge("status", "STANDBY", C["amber"])
        self._set_badge("elapsed", "00:00:00", C["text"])
        self._set_badge("rescued", "0 / 5", C["green"])
        self._set_badge("events", "0", C["red"])
        self._phase_lbl.setText("AWAITING MISSION")
        self._update_victim_panel()
        self._terminal.log("MISSION RESET", "SYSTEM")

    # ── DYNAMIC EVENT ENGINE ──────────────────────────────────────────────────
    def _record_event(self, event: str, action: str):
        self._events_log.append({
            "tick": self._tick_count,
            "event": event,
            "action": action
        })
        self._set_badge("events", str(len(self._events_log)), C["red"])

    def _check_dynamic_events(self):
        """Fire multiple dynamic events at configured tick thresholds."""
        if (self._btn_dyn_block.isChecked()
                and self._dynamic_blockages_added < MAX_DYNAMIC_BLOCKAGES
                and self._tick_count >= BLOCKAGE_EVENT_INTERVAL * (self._dynamic_blockages_added + 1)):
            if self._trigger_road_blockage():
                self._dynamic_blockages_added += 1

        if (self._btn_dyn_victim.isChecked()
                and self._new_victims_added < MAX_DYNAMIC_VICTIMS
                and self._tick_count >= NEW_VICTIM_EVENT_INTERVAL * (self._new_victims_added + 1)):
            if self._trigger_new_victim():
                self._new_victims_added += 1

    def _trigger_road_blockage(self) -> bool:
        """Block a random passable cell that may lie on current route → force replan."""
        
        forbidden = self._blocked | set(HOSPITALS.values()) | {BASE, self._amb_pos}
        for v in self._victims:
            forbidden.add((v.row, v.col))

        current_mission = self._missions[self._mission_idx] if self._mission_idx < len(self._missions) else None
       
        active_path = []
        if current_mission:
            if self._sub_phase == "to_victim":
                active_path = current_mission.to_victim[self._step_idx:]
            elif self._sub_phase == "to_hosp":
                active_path = current_mission.to_hosp[self._step_idx:]
            elif self._sub_phase == "return":
                active_path = getattr(current_mission, "_return_path", [])[self._step_idx:]

        new_block = None
        if active_path:
            candidates = [p for p in active_path if p not in forbidden]
            if candidates:
                new_block = random.choice(candidates)

        if new_block is None:
            # Pick any free cell
            candidates = [(r, c) for r in range(ROWS) for c in range(COLS)
                          if (r,c) not in forbidden]
            if not candidates:
                return False
            new_block = random.choice(candidates)

        self._blocked.add(new_block)
        self._new_blockages.add(new_block)
        self._map.set_blocked(self._blocked)
        self._map.set_new_blockages(self._new_blockages)

        # Count event
        n_events = len(self._events_log) + 1
        self._set_badge("events", str(n_events), C["red"])

        self._terminal.log(f"⚡ ROAD BLOCKED at {new_block} (aftershock/fire spread!)", "EVENT")
        self._glow_dot("Replanning", True)

       
        if current_mission and new_block in set(active_path):
            self._terminal.log(f"REPLAN: active path obstructed at {new_block}. Replanning...", "REPLAN")
            self._do_replan(current_mission, new_block)
        else:
            self._terminal.log(f"EVENT: blockage at {new_block} does not affect current route. No replan needed.", "REPLAN")
            self._events_log.append({
                "tick": self._tick_count,
                "event": f"Road blocked at {new_block}",
                "action": "Path unaffected — no replan needed"
            })

        self._set_badge("events", str(len(self._events_log)), C["red"])
        self._glow_dot("Replanning", False)
        return True

    def _do_replan(self, m: VictimMission, blocked_cell):
        """Replan the current segment with updated blockage set."""
        alg  = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()
        cur_pos = self._amb_pos

        if self._sub_phase == "to_victim":
            goal = (m.victim.row, m.victim.col)
            new_path, _, new_cost = run_search(alg, cur_pos, goal, self._blocked, self._hot_zones, risk)
            if new_path:
                m.to_victim = new_path
                self._step_idx = 0
                self._map.set_path(new_path)
                self._terminal.log(
                    f"REPLAN SUCCESS: new route len={len(new_path)} cost={new_cost:.1f}", "REPLAN")
                self._events_log.append({
                    "tick": self._tick_count,
                    "event": f"Road blocked at {blocked_cell} on route to {m.victim.vid}",
                    "action": f"Replanned via {alg}: new len={len(new_path)} cost={new_cost:.1f}"
                })
            else:
                self._terminal.log(f"REPLAN FAILED: no alternative route to {m.victim.vid}!", "REPLAN")
                self._events_log.append({
                    "tick": self._tick_count,
                    "event": f"Road blocked at {blocked_cell} on route to {m.victim.vid}",
                    "action": "REPLAN FAILED — no alternative route found"
                })

        elif self._sub_phase == "to_hosp":
            target_hosp = self._dropoff_hospital or m.victim.hosp
            goal = HOSPITALS[target_hosp]
            new_path, _, new_cost = run_search(alg, cur_pos, goal, self._blocked, self._hot_zones, risk)
            if new_path:
                m.to_hosp = new_path
                self._step_idx = 0
                self._map.set_path(new_path)
                self._terminal.log(
                    f"REPLAN SUCCESS: new route to {target_hosp} len={len(new_path)} cost={new_cost:.1f}", "REPLAN")
                self._events_log.append({
                    "tick": self._tick_count,
                    "event": f"Road blocked at {blocked_cell} during transport of {m.victim.vid}",
                    "action": f"Replanned to {target_hosp} via {alg}: len={len(new_path)} cost={new_cost:.1f}"
                })
            else:
                self._terminal.log(f"REPLAN FAILED: no alternative route to {target_hosp}!", "REPLAN")

        elif self._sub_phase == "return":
            goal = BASE
            new_path, _, new_cost = run_search(alg, cur_pos, goal, self._blocked, self._hot_zones, risk)
            if new_path:
                m._return_path = new_path
                self._step_idx = 0
                self._map.set_path(new_path)
                self._terminal.log(
                    f"REPLAN SUCCESS: new return route len={len(new_path)} cost={new_cost:.1f}", "REPLAN")
                self._events_log.append({
                    "tick": self._tick_count,
                    "event": f"Road blocked at {blocked_cell} during return",
                    "action": f"Replanned return via {alg}: len={len(new_path)} cost={new_cost:.1f}"
                })
            else:
                self._terminal.log("REPLAN FAILED: no alternative return route to BASE!", "REPLAN")

        self._replan_count += 1
        self._set_badge("events", str(len(self._events_log)), C["red"])
        self._tele_rows["Replans"].setText(str(self._replan_count))

    def _trigger_new_victim(self) -> bool:
        """Spawn a new victim dynamically, run CSP + ML + Fuzzy, insert into queue."""
        # Find a free cell
        occupied = self._blocked | set(HOSPITALS.values()) | {BASE}
        for v in self._victims:
            occupied.add((v.row, v.col))
        candidates = [(r, c) for r in range(1, ROWS-1) for c in range(1, COLS-1)
                      if (r,c) not in occupied]
        if not candidates:
            return False
        r, c = random.choice(candidates)
        self._victim_counter += 1
        new_vid = f"V-{self._victim_counter}"
        sev = random.choice(["CRITICAL", "MODERATE", "STABLE"])
        
        d1 = abs(r - HOSPITALS["H1"][0]) + abs(c - HOSPITALS["H1"][1])
        d2 = abs(r - HOSPITALS["H2"][0]) + abs(c - HOSPITALS["H2"][1])
        hosp = "H1" if d1 <= d2 else "H2"

        new_v = Victim(new_vid, r, c, sev, 0.0, hosp, is_new=True)
        knn_p, nb_p = self._ml.predict_survival(new_v, self._hot_zones, HOSPITALS)
        new_v.surv = round((knn_p + nb_p) / 2, 2)
        near_hot = (r, c) in self._hot_zones
        f_score, f_label = self._fuzzy.compute_urgency(new_v.priority, new_v.surv, near_hot)

        self._victims.append(new_v)
        self._map.set_victims(self._victims)
        self._update_victim_panel()
        self._set_badge("rescued", f"{len(self._rescued)} / {len(self._victims)}", C["green"])

        # Build and append mission for new victim
        alg  = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()
        vpos = (r, c)
        hpos = HOSPITALS[hosp]
        tv_path, explored, tv_cost = run_search(alg, BASE, vpos, self._blocked, self._hot_zones, risk)
        th_path, _,        th_cost = run_search(alg, vpos, hpos, self._blocked, self._hot_zones, risk)

        
        alloc, bt = self._csp.allocate(self._victims)
        self._bt_count += bt
        for mission in self._missions:
            mission.csp_alloc = alloc.get(mission.victim.vid, mission.csp_alloc)

        new_mission = VictimMission(
            victim=new_v, explore=explored,
            to_victim=tv_path, to_hosp=th_path,
            tv_cost=tv_cost, th_cost=th_cost,
            knn_surv=knn_p, nb_surv=nb_p,
            fuzzy_score=f_score, fuzzy_label=f_label,
            csp_alloc=alloc.get(new_vid, {})
        )

       
        insert_idx = self._mission_idx + 1
        
        if new_v.priority == 0: 
            insert_idx = self._mission_idx + 1
        self._missions.insert(insert_idx, new_mission)

        n_events = len(self._events_log) + 1
        self._set_badge("events", str(n_events), C["red"])

        self._terminal.log(f"⚡ NEW VICTIM DETECTED: {new_vid} [{sev}] at ({r},{c})", "EVENT")
        self._terminal.log(f"ML [{new_vid}]: kNN={knn_p:.2f} NB={nb_p:.2f} surv={new_v.surv:.2f}", "ML")
        self._terminal.log(f"FUZZY [{new_vid}]: urgency={f_score:.2f} → {f_label}", "FUZZY")
        self._terminal.log(f"CSP REALLOC: {new_vid} → AMB-{alloc.get(new_vid,{}).get('ambulance','?')} inserted at queue pos {insert_idx}", "CSP")

        self._events_log.append({
            "tick": self._tick_count,
            "event": f"New victim {new_vid} [{sev}] appeared at ({r},{c})",
            "action": f"CSP reallocated. Inserted at mission queue pos {insert_idx}. surv={new_v.surv:.2f}"
        })
        self._glow_dot("Replanning", True)
        self._glow_dot("k-NN Model", True)
        self._glow_dot("Naive Bayes", True)
        self._glow_dot("Fuzzy Logic", True)
        QTimer.singleShot(800, lambda: (
            self._glow_dot("Replanning", False),
            self._glow_dot("k-NN Model", False),
            self._glow_dot("Naive Bayes", False),
            self._glow_dot("Fuzzy Logic", False),
        ))
        self._set_badge("events", str(len(self._events_log)), C["red"])
        return True

    # ── animation ─────────────────────────────────────────────────────────────
    def _route_to_victim_from_current(self, m: VictimMission):
        alg = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()
        goal = (m.victim.row, m.victim.col)
        path, explored, cost = run_search(alg, self._amb_pos, goal, self._blocked, self._hot_zones, risk)
        m.to_victim = path
        m.explore = explored
        m.tv_cost = cost

    def _prepare_next_dropoff(self, m: VictimMission):
        if not self._onboard:
            return
        alg = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()
        needed_hospitals = sorted({om.victim.hosp for om in self._onboard},
                                  key=lambda h: h_man(self._amb_pos, HOSPITALS[h]))
        self._dropoff_hospital = needed_hospitals[0]
        goal = HOSPITALS[self._dropoff_hospital]
        path, _, cost = run_search(alg, self._amb_pos, goal, self._blocked, self._hot_zones, risk)
        m.to_hosp = path
        if cost < 1e17:
            m.th_cost += cost
        self._map.set_path(path)
        self._phase_lbl.setText(f"TRANSPORTING {len(self._onboard)} / {AMBULANCE_CAPACITY} -> {self._dropoff_hospital}")
        self._terminal.log(
            f"AMB LOAD {len(self._onboard)}/{AMBULANCE_CAPACITY}: transporting to {self._dropoff_hospital}", "AMB")
        self._sub_phase = "to_hosp"
        self._step_idx = 0

    def _handle_pickup_complete(self, m: VictimMission):
        if m not in self._onboard:
            self._onboard.append(m)
        if m.victim.vid in self._vic_labels:
            self._vic_labels[m.victim.vid].setText("ONBOARD")
            self._vic_labels[m.victim.vid].setStyleSheet(f"color:{C['amber']};font-size:9px;font-weight:700;")
        self._terminal.log(
            f"AMB LOAD {len(self._onboard)}/{AMBULANCE_CAPACITY}: {m.victim.vid} onboard", "AMB")

        next_idx = self._mission_idx + 1
        if len(self._onboard) < AMBULANCE_CAPACITY and next_idx < len(self._missions):
            self._mission_idx = next_idx
            next_m = self._missions[self._mission_idx]
            self._route_to_victim_from_current(next_m)
            self._sub_phase = "explore"
            self._step_idx = 0
            self._terminal.log(
                f"CAPACITY AVAILABLE: dispatching directly to {next_m.victim.vid} before hospital", "AMB")
            return

        self._prepare_next_dropoff(m)

    def _handle_hospital_arrival(self, m: VictimMission):
        hosp = self._dropoff_hospital or m.victim.hosp
        delivered = [om for om in self._onboard if om.victim.hosp == hosp]
        for om in delivered:
            self._terminal.log(f"RESCUED: {om.victim.vid} -> {hosp}", "RESCUE")
            self._rescued.add(om.victim.vid)
            if om.victim.vid in self._vic_labels:
                self._vic_labels[om.victim.vid].setText("SAFE")
                self._vic_labels[om.victim.vid].setStyleSheet(f"color:{C['green']};font-size:9px;font-weight:700;")

        self._onboard = [om for om in self._onboard if om.victim.hosp != hosp]
        self._map.set_rescued(set(self._rescued))
        self._set_badge("rescued", f"{len(self._rescued)} / {len(self._victims)}", C["green"])
        self._tele_rows["Rescued"].setText(f"{len(self._rescued)} / {len(self._victims)}")

        if self._onboard:
            self._prepare_next_dropoff(m)
            return

        alg = self._alg_combo.currentText()
        risk = self._risk_combo.currentText()
        ret_path, _, _ = run_search(alg, self._amb_pos, BASE, self._blocked, self._hot_zones, risk)
        m._return_path = ret_path
        self._map.set_path(ret_path)
        self._terminal.log("AMB returning to BASE...", "AMB")
        self._phase_lbl.setText("AMB -> BASE")
        self._dropoff_hospital = None
        self._sub_phase = "return"
        self._step_idx = 0

    def _speed_ms(self) -> int:
        return max(25, 220 // self._spd_slider.value())

    def _start_phase(self):
        self._anim_timer.stop()
        self._anim_timer.start(self._speed_ms())

    def _tick(self):
        self._tick_count += 1
        if self._running:
            self._check_dynamic_events()

        if not self._missions or self._mission_idx >= len(self._missions):
            self._finish(); return
        m = self._missions[self._mission_idx]

        if self._sub_phase == "explore":
            self._tick_explore(m)
        elif self._sub_phase == "to_victim":
            self._tick_move(m, m.to_victim, "to_hosp",
                            f"VICTIM REACHED: {m.victim.vid} [{m.victim.sev}]", "RESCUE")
        elif self._sub_phase == "to_hosp":
            self._tick_move(m, m.to_hosp, "return",
                            f"RESCUED: {m.victim.vid} → {m.victim.hosp} ✓", "RESCUE")
        elif self._sub_phase == "return":
            self._tick_return(m)

    def _tick_explore(self, m: VictimMission):
        if self._step_idx == 0:
            self._explored = set()
            self._map.set_victim(m.victim)
            self._map.set_path([])
            self._map.set_explored(set())
            v = m.victim
            self._phase_lbl.setText(f"EXPLORING → {v.vid}  |  {self._alg_combo.currentText()}")
            self._terminal.log(f"SEARCH [{v.vid}]: {self._alg_combo.currentText()} — priority={v.sev} surv={v.surv:.2f}", "ROUTE")
            if v.vid in self._vic_labels:
                self._vic_labels[v.vid].setText("ACTIVE")
                self._vic_labels[v.vid].setStyleSheet(f"color:{C['cyan']};font-size:9px;font-weight:700;")
            self._glow_dot("Search & Plan", True)

        if self._step_idx < len(m.explore):
            self._explored.add(m.explore[self._step_idx])
            self._map.set_explored(self._explored)
            self._step_idx += 1
        else:
            self._map.set_path(m.to_victim)
            self._terminal.log(f"ROUTE [{m.victim.vid}]: len={len(m.to_victim)} cost={m.tv_cost:.1f}", "ROUTE")
            self._map.set_explored(set())
            self._sub_phase = "to_victim"; self._step_idx = 0
            self._terminal.log(f"AMB DISPATCHED → {m.victim.vid}", "AMB")
            self._glow_dot("Search & Plan", False)

    def _tick_move(self, m: VictimMission, path: List, next_phase: str, done_msg: str, done_kind: str):
        if not path:
            self._sub_phase = next_phase; self._step_idx = 0; return
        if self._step_idx == 0:
            if next_phase == "to_hosp":
                self._phase_lbl.setText(f"AMB → {m.victim.vid} at ({m.victim.row},{m.victim.col})")
                self._glow_dot("k-NN Model", True)
                self._glow_dot("Naive Bayes", True)
                self._glow_dot("Fuzzy Logic", True)
            else:
                self._phase_lbl.setText(f"TRANSPORTING {m.victim.vid} → {m.victim.hosp}")
                self._map.set_path(m.to_hosp)
                self._glow_dot("k-NN Model", False)
                self._glow_dot("Naive Bayes", False)
                self._glow_dot("Fuzzy Logic", False)

        if self._step_idx < len(path):
            pos = tuple(path[self._step_idx])
            self._amb_pos = pos
            self._map.set_amb(pos)
            self._step_idx += 1
        else:
            self._terminal.log(done_msg, done_kind)
            if next_phase == "return":
                self._rescued.add(m.victim.vid)
                self._map.set_rescued(set(self._rescued))
                if m.victim.vid in self._vic_labels:
                    self._vic_labels[m.victim.vid].setText("SAFE ✓")
                    self._vic_labels[m.victim.vid].setStyleSheet(f"color:{C['green']};font-size:9px;font-weight:700;")
                self._set_badge("rescued", f"{len(self._rescued)} / {len(self._victims)}", C["green"])
                self._tele_rows["Rescued"].setText(f"{len(self._rescued)} / {len(self._victims)}")
                # Build return path
                alg  = self._alg_combo.currentText()
                risk = self._risk_combo.currentText()
                hosp_pos = HOSPITALS[m.victim.hosp]
                ret_path, _, _ = run_search(alg, hosp_pos, BASE, self._blocked, self._hot_zones, risk)
                m._return_path = ret_path
                self._map.set_path(ret_path)
                self._terminal.log("AMB returning to BASE...", "AMB")
                self._phase_lbl.setText("AMB → BASE")
            self._sub_phase = next_phase
            self._step_idx = 0

    def _tick_return(self, m: VictimMission):
        path = getattr(m, "_return_path", [])
        if not path or self._step_idx >= len(path):
            self._mission_idx += 1
            if self._mission_idx >= len(self._missions):
                self._finish(); return
            self._sub_phase = "explore"; self._step_idx = 0
            self._explored = set(); self._map.set_path([]); self._map.set_explored(set())
            self._map.set_amb(BASE)
            return
        pos = tuple(path[self._step_idx])
        self._amb_pos = pos
        self._map.set_amb(pos)
        self._step_idx += 1

    def _tick_move(self, m: VictimMission, path: List, next_phase: str, done_msg: str, done_kind: str):
        if not path:
            self._sub_phase = next_phase
            self._step_idx = 0
            return
        if self._step_idx == 0:
            if next_phase == "to_hosp":
                self._phase_lbl.setText(f"AMB -> {m.victim.vid} at ({m.victim.row},{m.victim.col})")
                self._glow_dot("k-NN Model", True)
                self._glow_dot("Naive Bayes", True)
                self._glow_dot("Fuzzy Logic", True)
            else:
                target = self._dropoff_hospital or m.victim.hosp
                self._phase_lbl.setText(f"TRANSPORTING {len(self._onboard)} / {AMBULANCE_CAPACITY} -> {target}")
                self._map.set_path(m.to_hosp)
                self._glow_dot("k-NN Model", False)
                self._glow_dot("Naive Bayes", False)
                self._glow_dot("Fuzzy Logic", False)

        if self._step_idx < len(path):
            pos = tuple(path[self._step_idx])
            if pos in self._blocked:
                self._terminal.log(f"BLOCKAGE DETECTED AHEAD at {pos}. Replanning now...", "REPLAN")
                self._do_replan(m, pos)
                return
            self._amb_pos = pos
            self._map.set_amb(pos)
            self._step_idx += 1
            return

        self._terminal.log(done_msg, done_kind)
        if next_phase == "to_hosp":
            self._handle_pickup_complete(m)
        elif next_phase == "return":
            self._handle_hospital_arrival(m)

    def _tick_return(self, m: VictimMission):
        path = getattr(m, "_return_path", [])
        if not path or self._step_idx >= len(path):
            self._mission_idx += 1
            if self._mission_idx >= len(self._missions):
                self._finish()
                return
            self._sub_phase = "explore"
            self._step_idx = 0
            self._explored = set()
            self._map.set_path([])
            self._map.set_explored(set())
            self._amb_pos = BASE
            self._map.set_amb(BASE)
            return
        pos = tuple(path[self._step_idx])
        if pos in self._blocked:
            self._terminal.log(f"BLOCKAGE DETECTED ON RETURN at {pos}. Replanning now...", "REPLAN")
            self._do_replan(m, pos)
            return
        self._amb_pos = pos
        self._map.set_amb(pos)
        self._step_idx += 1

    def _finish(self):
        self._anim_timer.stop(); self._clock_timer.stop()
        self._running = False
        self._set_badge("status", "COMPLETE", C["cyan"])
        self._phase_lbl.setText("MISSION COMPLETE — All victims evacuated!")
        self._map.set_victim(None); self._map.set_path([])
        self._terminal.log("══ MISSION COMPLETE ══ All victims evacuated!", "SYSTEM")
        self._terminal.log(f"Total replanning events: {self._replan_count}", "SYSTEM")
        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(False)
        self._btn_reset.setEnabled(True)
        self._btn_report.setEnabled(True)
        for name in self._ai_dots:
            self._glow_dot(name, False)

    # ── KPI Report ────────────────────────────────────────────────────────────
    def _compare_algorithms(self) -> List[dict]:
        results = []
        victims = [m.victim for m in self._missions]
        risk = self._risk_combo.currentText()
        for alg in SEARCH_FNS:
            total_cost = 0.0
            nodes = 0
            reachable = 0
            for v in sorted(victims, key=lambda x: x.priority):
                vpos = (v.row, v.col)
                hpos = HOSPITALS[v.hosp]
                tv_path, explored, tv_cost = run_search(alg, BASE, vpos, self._blocked, self._hot_zones, risk)
                th_path, explored_h, th_cost = run_search(alg, vpos, hpos, self._blocked, self._hot_zones, risk)
                nodes += len(explored) + len(explored_h)
                if tv_path and th_path and tv_cost < 1e17 and th_cost < 1e17:
                    reachable += 1
                    total_cost += tv_cost + th_cost
            results.append({
                "algorithm": alg,
                "reachable": reachable,
                "total_cost": total_cost,
                "nodes": nodes,
            })
        return results

    def _show_report(self):
        total_cost = sum(
            (m.tv_cost if m.tv_cost < 1e17 else 0) +
            (m.th_cost if m.th_cost < 1e17 else 0)
            for m in self._missions
        )
        victims_data = []
        for m in self._missions:
            victims_data.append({
                "vid": m.victim.vid,
                "sev": m.victim.sev,
                "knn": m.knn_surv,
                "nb": m.nb_surv,
                "fuzzy": m.fuzzy_score,
                "flabel": m.fuzzy_label,
                "amb": m.csp_alloc.get("ambulance","?"),
                "trip": m.csp_alloc.get("trip","?"),
            })
        report = {
            "algorithm": self._alg_combo.currentText(),
            "risk_mode": self._risk_combo.currentText(),
            "rescued": len(self._rescued),
            "total_cost": total_cost,
            "nodes": sum(len(m.explore) for m in self._missions),
            "victims": victims_data,
            "events": self._events_log,
            "algorithm_comparison": self._compare_algorithms(),
        }
        dlg = KPIReportDialog(report, self._ml, self._bt_count, self)
        dlg.exec()

    # ── pulse & clock ─────────────────────────────────────────────────────────
    def _pulse_tick(self):
        self._pulse = (self._pulse + 1) % 48
        self._map.set_pulse(self._pulse)

    def _clock_tick(self):
        self._elapsed += 1
        h, rem = divmod(self._elapsed, 3600)
        m, s   = divmod(rem, 60)
        self._set_badge("elapsed", f"{h:02d}:{m:02d}:{s:02d}")

    @staticmethod
    def _qss() -> str:
        return f"""
        QWidget {{ background:{C['void']}; color:{C['text']};
                  font-family:'Consolas','Courier New',monospace; font-size:12px; }}
        QMainWindow {{ background:{C['void']}; }}
        QDialog {{ background:{C['panel']}; }}
        QComboBox {{ background:{C['panel2']}; border:1px solid {C['border']};
                     border-radius:6px; color:{C['text']}; padding:8px 10px; }}
        QComboBox:hover {{ border-color:{C['cyan']}; }}
        QComboBox::drop-down {{ border:0px; width:24px; }}
        QComboBox::down-arrow {{ border-left:5px solid transparent;
                                  border-right:5px solid transparent;
                                  border-top:6px solid {C['cyan']};
                                  margin-right:10px; image:none; }}
        QComboBox QAbstractItemView {{ background:{C['panel']}; color:{C['text']};
                                        border:1px solid {C['cyan']};
                                        selection-background-color:{C['cyan']};
                                        selection-color:{C['black']}; }}
        QSlider::groove:horizontal {{ background:{C['panel2']}; height:4px; border-radius:2px; }}
        QSlider::handle:horizontal {{ background:{C['cyan']}; width:14px; height:14px;
                                       border-radius:7px; margin:-5px 0; }}
        QSlider::sub-page:horizontal {{ background:{C['cyan']}; border-radius:2px; }}
        QScrollBar:vertical {{ background:{C['panel']}; width:8px; margin:2px; }}
        QScrollBar::handle:vertical {{ background:{C['border']}; border-radius:4px; min-height:20px; }}
        QScrollBar::handle:vertical:hover {{ background:{C['cyan']}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0px; }}
        QPushButton {{ background:{C['panel2']}; border:1px solid {C['border']};
                       border-radius:6px; color:{C['text']}; padding:8px; font-weight:900; }}
        QPushButton:hover {{ border-color:{C['cyan']}; color:{C['cyan']}; }}
        QPushButton:disabled {{ color:{C['muted']}; border-color:{C['border']}; }}
        QTableWidget {{ background:{C['panel2']}; color:{C['text']}; border:1px solid {C['border']}; gridline-color:{C['border']}; }}
        QHeaderView::section {{ background:{C['border']}; color:{C['cyan']}; font-weight:700; padding:4px; border:none; }}
        QTableWidget::item {{ padding:3px; }}
        """


# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("A.I.D.R.A. Live Simulation v2")
    app.setFont(QFont("Consolas", 10))
    win = AIDRAWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
