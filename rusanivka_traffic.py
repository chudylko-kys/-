import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import math
import random
from collections import defaultdict
from copy import deepcopy

# ════════════════════════════════════════════════════════════════════
# ФІЗИЧНІ КОНСТАНТИ
# ════════════════════════════════════════════════════════════════════

SPEED_MAIN = 50.0 / 3.6    # м/с — набережна
SPEED_SEC  = 30.0 / 3.6    # м/с — другорядні вулиці

CAP_MAIN         = 700    # авт/год — двосмугова набережна
CAP_SEC          =  200    # авт/год — однорядні вулиці
CAP_BRIDGE_PATON =  400    # авт/год — міст Патона (пріоритетний виїзд, розширено)

BPR_ALPHA = 0.15
BPR_BETA  = 4.0

PHEROMONE_INIT      = 1.0
PHEROMONE_EVAP_RATE = 0.15
PHEROMONE_DEPOSIT   = 100.0

# Пріоритет вузла 5 як виїзду (Міст Патона)
NODE_5_EXIT_PRIORITY = 3.0   # у 3× вищий пріоритет ніж інші зовнішні вузли

# ════════════════════════════════════════════════════════════════════
# ГЕОМЕТРІЯ МЕРЕЖІ
# ════════════════════════════════════════════════════════════════════

NODE_POSITIONS = {
    1:  (0.0,  2.0),
    2:  (1.0,  3.0),
    3:  (0.5,  0.0),
    4:  (1.0, -3.0),
    5:  (0.0, -2.0),
    6:  (3.0,  2.5),
    7:  (2.5,  0.0),
    8:  (3.0, -2.5),
    9:  (4.5,  0.0),
    10: (5.5,  0.0),
}

NODE_LABELS = {
    1:  "Міст\nЛівобережна",
    2:  "Набережна\n(Північ)",
    3:  "Набережна\n(Центр)",
    4:  "Набережна\n(Південь)",
    5:  "★ Міст\nПатона",       # зірочка = пріоритетний виїзд
    6:  "Ентузіастів\n(Північ)",
    7:  "Русанівський\nбульвар",
    8:  "Ентузіастів\n(Південь)",
    9:  "Східний\nвузол",
    10: "Міст\nСоборності",
}

external_nodes = [1, 5, 10]
internal_nodes = [2, 3, 4, 6, 7, 8, 9]

# Реальні довжини ребер (метри, OSM)
EDGE_LENGTH_M = {
    (1, 2): 420,  (2, 1): 420,
    (2, 3): 780,  (3, 2): 780,   # ГОЛОВНА
    (3, 4): 820,  (4, 3): 820,   # ГОЛОВНА
    (4, 5): 380,  (5, 4): 380,   # міст Патона — пріоритетний
    (2, 6): 560,  (6, 2): 560,
    (3, 7): 620,  (7, 3): 620,
    (4, 8): 530,  (8, 4): 530,
    (6, 7): 480,  (7, 6): 480,
    (7, 8): 510,  (8, 7): 510,
    (6, 9): 750,  (9, 6): 750,
    (8, 9): 720,  (9, 8): 720,
    (9,10): 340, (10, 9): 340,
}

MAIN_ROAD_EDGES   = {(2,3),(3,2),(3,4),(4,3)}
PATON_BRIDGE_EDGES = {(4,5),(5,4)}

# ════════════════════════════════════════════════════════════════════
# ПОБУДОВА ГРАФА
# ════════════════════════════════════════════════════════════════════

adjacency_matrix = np.array([
    [0,1,0,0,0,0,0,0,0,0],
    [1,0,1,0,0,1,0,0,0,0],
    [0,1,0,1,0,0,1,0,0,0],
    [0,0,1,0,1,0,0,1,0,0],
    [0,0,0,1,0,0,0,0,0,0],
    [0,1,0,0,0,0,1,0,1,0],
    [0,0,1,0,0,1,0,1,0,0],
    [0,0,0,1,0,0,1,0,1,0],
    [0,0,0,0,0,1,0,1,0,1],
    [0,0,0,0,0,0,0,0,1,0],
])

G = nx.from_numpy_array(adjacency_matrix, create_using=nx.DiGraph)
G = nx.relabel_nodes(G, {i: i+1 for i in range(10)})

for u, v in G.edges():
    is_main  = (u,v) in MAIN_ROAD_EDGES
    is_paton = (u,v) in PATON_BRIDGE_EDGES

    length_m = EDGE_LENGTH_M.get((u,v))
    if length_m is None:
        p1, p2 = NODE_POSITIONS[u], NODE_POSITIONS[v]
        length_m = round(math.sqrt((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)*350)

    v_free = SPEED_MAIN if is_main else SPEED_SEC

    if is_main:
        capacity = CAP_MAIN
    elif is_paton:
        capacity = CAP_BRIDGE_PATON   # пріоритетний міст — більша ємність
    else:
        capacity = CAP_SEC

    G[u][v]['length']    = length_m
    G[u][v]['capacity']  = capacity
    G[u][v]['is_main']   = is_main
    G[u][v]['is_paton']  = is_paton
    G[u][v]['v_free']    = v_free
    G[u][v]['t0']        = round(length_m / v_free, 2)
    G[u][v]['flow']      = 0.0
    G[u][v]['bpr_time']  = round(length_m / v_free, 2)
    G[u][v]['pheromone'] = PHEROMONE_INIT

print("\n ПАРАМЕТРИ РЕБЕР МЕРЕЖІ:")
print(f" {'Ребро':<8} {'Тип':<18} {'Довж.,м':>8} {'V,км/г':>8} {'t0,сек':>8} {'CAP':>6}")
print(" "+"-"*62)
for u,v,d in sorted(G.edges(data=True)):
    if d['is_main']:   rtype = "ГОЛОВНА"
    elif d['is_paton']: rtype = "★ ПАТОНА (пріор.)"
    else:              rtype = "другорядна"
    print(f" {u}→{v:<5} {rtype:<18} {d['length']:>8} {d['v_free']*3.6:>7.0f}  "
          f"{d['t0']:>8.1f} {d['capacity']:>6}")

# ════════════════════════════════════════════════════════════════════
# BPR
# ════════════════════════════════════════════════════════════════════

def get_bpr_time(t0, flow, capacity):
    return t0 * (1.0 + BPR_ALPHA * (flow / capacity) ** BPR_BETA)

def get_marginal_cost(t0, flow, capacity):
    return t0 * (1.0 + BPR_ALPHA * (BPR_BETA+1.0) * (flow/capacity)**BPR_BETA)

def network_total_time(graph):
    """Загальний час мережі (авт·сек) — головна метрика."""
    return sum(d['flow']*d['bpr_time'] for u,v,d in graph.edges(data=True))

# ════════════════════════════════════════════════════════════════════
# ГЕНЕРАТОР ТРАФІКУ з пріоритетом вузла 5
# ════════════════════════════════════════════════════════════════════

def generate_weighted_traffic(num_cars, origin_weights=None, seed=None):
    """
    Генерує O-D пари з нерівномірним розподілом.

    Пріоритет вузла 5 (Міст Патона) як ПРИЗНАЧЕННЯ:
      - якщо orig — внутрішній, ймовірність обрати вузол 5 як dest
        у NODE_5_EXIT_PRIORITY разів вища ніж вузол 1 або 10.
      - це моделює реальну ситуацію: міст Патона — основний виїзд
        з Русанівки на правий берег.
    """
    if seed is not None:
        random.seed(seed)

    all_nodes = list(range(1, 11))
    if origin_weights is None:
        origin_weights = {n: 1.0 for n in all_nodes}

    nodes_list   = list(origin_weights.keys())
    weights_list = [origin_weights[n] for n in nodes_list]

    trips = []
    for _ in range(num_cars):
        orig = random.choices(nodes_list, weights=weights_list, k=1)[0]

        if orig in external_nodes:
            dest_pool    = internal_nodes
            dest_weights = [1.0] * len(internal_nodes)
        elif random.random() < 0.20:
            dest_pool    = [n for n in internal_nodes if n != orig]
            dest_weights = [1.0] * len(dest_pool)
        else:
            # Внутрішній → зовнішній: вузол 5 пріоритетний
            dest_pool    = external_nodes
            dest_weights = [NODE_5_EXIT_PRIORITY if n == 5 else 1.0
                            for n in external_nodes]

        if not dest_pool:
            continue
        dest = random.choices(dest_pool, weights=dest_weights, k=1)[0]
        if orig != dest:
            trips.append((orig, dest))

    return trips

def generate_chaotic_traffic(num_cars, seed=None):
    """Повністю випадковий розподіл — для Монте Карло як базова лінія."""
    if seed is not None:
        random.seed(seed)
    trips = []
    all_n = list(range(1, 11))
    for _ in range(num_cars):
        o = random.choice(all_n)
        d = random.choice([n for n in all_n if n != o])
        trips.append((o, d))
    return trips

# ════════════════════════════════════════════════════════════════════
# ВВЕДЕННЯ ПАРАМЕТРІВ
# ════════════════════════════════════════════════════════════════════

def _print_weight_table(origin_weights, num_cars):
    total_w = sum(origin_weights.values())
    print(f"\n {'Вузол':<4} {'Назва':<28} {'Частка':>8} {'~Машин':>8}")
    print(" " + "-"*52)
    for n in sorted(origin_weights):
        label  = NODE_LABELS[n].replace('\n',' ')
        share  = origin_weights[n]/total_w*100 if total_w>0 else 0
        approx = int(round(num_cars*origin_weights[n]/total_w)) if total_w>0 else 0
        bar    = "█" * int(share/5)
        print(f" {n:<4} {label:<28} {share:>7.1f}% {approx:>7}  {bar}")
    print()

def ask_user_traffic_volume():
    all_nodes = list(range(1, 11))
    print("\n╔"+"═"*63+"╗")
    print("║   НАЛАШТУВАННЯ ТРАНСПОРТНОГО ПОПИТУ                         ║")
    print("╚"+"═"*63+"╝")
    print("\n Орієнтири: 50–150 малий | 150–300 середній | 300–500 пік | 500+ екстрем\n")
    print(" УВАГА: Вузол 5 (★ Міст Патона) є ПРІОРИТЕТНИМ виїздом —")
    print(f"        ймовірність виїзду через нього у {NODE_5_EXIT_PRIORITY:.0f}× вища.\n")

    while True:
        try:
            num = int(input(" Кількість машин (10–1000): ").strip())
            if 10 <= num <= 1000: break
            print(" ✗ Введіть від 10 до 1000.")
        except ValueError:
            print(" ✗ Введіть ціле число.")

    print("\n Розподіл по вузлах-джерелах:")
    print("   [1] Рівномірний  [2] Випадковий (Дірихле)  [3] Ручне введення\n")
    while True:
        mode = input(" Вибір (1/2/3): ").strip()
        if mode in ('1','2','3'): break
        print(" ✗ Введіть 1, 2 або 3.")

    if mode == '1':
        origin_weights = {n: 1.0 for n in all_nodes}
        print("\n ✓ Рівномірний розподіл.")
    elif mode == '2':
        raw = np.random.dirichlet([0.7]*len(all_nodes))
        origin_weights = {n: float(w) for n,w in zip(all_nodes, raw)}
        print("\n ✓ Випадковий розподіл (Дірихле α=0.7):")
        _print_weight_table(origin_weights, num)
    else:
        print("\n Введіть відносну вагу (0–100) для кожного вузла.\n")
        origin_weights = {}
        for n in all_nodes:
            label = NODE_LABELS[n].replace('\n',' ')
            ntype = "міст★" if n==5 else ("міст" if n in external_nodes else "внутр.")
            while True:
                try:
                    w = float(input(f"   Вузол {n:>2} [{ntype:<6}] {label:<28}: ").strip())
                    if w >= 0:
                        origin_weights[n] = w; break
                    print("    ✗ Вага ≥ 0.")
                except ValueError:
                    print("    ✗ Число.")
        if sum(origin_weights.values()) == 0:
            origin_weights = {n: 1.0 for n in all_nodes}
            print("\n ✗ Всі нулі — використано рівномірний розподіл.")
        else:
            print("\n ✓ Ручний розподіл:")
            _print_weight_table(origin_weights, num)

    return num, origin_weights

def ask_user_route():
    all_nodes = list(range(1, 11))
    print("\n╔"+"═"*63+"╗")
    print("║   ПОШУК МАРШРУТУ (Дейкстра та А*)                           ║")
    print("╚"+"═"*63+"╝")
    print("\n Вузли мережі:")
    print(" ┌────┬──────────────────────────────────┬────────────────┐")
    print(" │ №  │ Назва                            │ Тип            │")
    print(" ├────┼──────────────────────────────────┼────────────────┤")
    for n in all_nodes:
        label = NODE_LABELS[n].replace('\n',' ')
        if n == 5:   ntype = "★ ПРІОРИТЕТ"
        elif n in external_nodes: ntype = "Міст/В'їзд"
        else:        ntype = "Внутрішній"
        print(f" │ {n:<2} │ {label:<32} │ {ntype:<14} │")
    print(" └────┴──────────────────────────────────┴────────────────┘\n")

    while True:
        try:
            src = int(input(" Вузол ВІДПРАВЛЕННЯ (1–10): ").strip())
            if src in all_nodes: break
            print(f" ✗ Вузол {src} не існує.")
        except ValueError: print(" ✗ Ціле число.")

    while True:
        try:
            dst = int(input(" Вузол ПРИЗНАЧЕННЯ  (1–10): ").strip())
            if dst not in all_nodes: print(f" ✗ Вузол {dst} не існує."); continue
            if dst == src: print(" ✗ Різні вузли."); continue
            break
        except ValueError: print(" ✗ Ціле число.")

    if not nx.has_path(G, src, dst):
        print(f"\n ✗ Шляху між {src} та {dst} не існує!"); return None

    print(f"\n ✓ Маршрут: {src} → {dst}\n")
    return src, dst

def ask_priority_coefficient():
    """
    Дозволяє користувачу задати коефіцієнт пріоритету вузла 5
    (Міст Патона) як виходу з мережі.

    Коефіцієнт = у скільки разів ймовірність вибору вузла 5
    як призначення вища, ніж вузлів 1 та 10 (інші зовнішні виїзди).

    1.0  → вузол 5 не пріоритетний (рівні шанси з 1 та 10)
    3.0  → стандартний пріоритет (за замовчуванням)
    10.0 → майже всі внутрішні поїздки прямують саме на вузол 5
    """
    print("\n╔"+"═"*63+"╗")
    print("║   КОЕФІЦІЄНТ ПРІОРИТЕТУ ВУЗЛА 5 (★ Міст Патона)             ║")
    print("╚"+"═"*63+"╝")
    print("\n Коефіцієнт визначає, у скільки разів частіше водії, що")
    print(" виїжджають з острова, обирають вузол 5 замість вузлів 1/10.")
    print()
    print("   1.0  — без пріоритету (рівні шанси з іншими виїздами)")
    print("   3.0  — стандартний пріоритет (за замовчуванням)")
    print("   5–10 — сильний пріоритет (як основна магістраль виїзду)\n")

    while True:
        try:
            val = float(input(" Коефіцієнт пріоритету (1.0–10.0): ").strip())
            if 1.0 <= val <= 10.0:
                print(f"\n ✓ Коефіцієнт встановлено: {val:.1f}×")
                return val
            print(" ✗ Введіть число від 1.0 до 10.0.")
        except ValueError:
            print(" ✗ Введіть число (можна з крапкою, напр. 4.5).")


def ask_monte_carlo_params():
    print("\n╔"+"═"*63+"╗")
    print("║   ПАРАМЕТРИ МОНТЕ КАРЛО                                      ║")
    print("╚"+"═"*63+"╝")
    print("\n Монте Карло порівнює:")
    print("   ХАОТИЧНИЙ  — машини їдуть абсолютно випадково (без оптимізації)")
    print("   UE          — кожен водій шукає найшвидший шлях (рівновага)")
    print("   SO          — системний оптимум (мінімум сумарного часу)\n")
    print(" Рекомендація: 30–50 ітерацій — швидко; 100–200 — точно.\n")

    while True:
        try:
            n = int(input(" Кількість ітерацій МК (10–300): ").strip())
            if 10 <= n <= 300: break
            print(" ✗ Від 10 до 300.")
        except ValueError: print(" ✗ Ціле число.")

    return n

# ════════════════════════════════════════════════════════════════════
# РІВНОВАГИ ВОРДРОПА
# ════════════════════════════════════════════════════════════════════

def compute_wardrop_equilibrium(graph, trips, eq_type='UE', iterations=25, alpha=0.2):
    g_res = deepcopy(graph)
    for u,v in g_res.edges(): g_res[u][v]['flow'] = 0.0

    for _ in range(iterations):
        for u,v in g_res.edges():
            f,c,t0 = g_res[u][v]['flow'], g_res[u][v]['capacity'], g_res[u][v]['t0']
            g_res[u][v]['weight'] = (get_bpr_time(t0,f,c) if eq_type=='UE'
                                     else get_marginal_cost(t0,f,c))
        tf = defaultdict(float)
        for o,d in trips:
            try:
                p = nx.shortest_path(g_res, source=o, target=d, weight='weight')
                for i in range(len(p)-1): tf[(p[i],p[i+1])] += 1.0
            except nx.NetworkXNoPath: continue
        for u,v in g_res.edges():
            g_res[u][v]['flow'] = (1-alpha)*g_res[u][v]['flow'] + alpha*tf[(u,v)]

    for u,v in g_res.edges():
        g_res[u][v]['bpr_time'] = get_bpr_time(
            g_res[u][v]['t0'], g_res[u][v]['flow'], g_res[u][v]['capacity'])
    return g_res

# ════════════════════════════════════════════════════════════════════
# ДЕЙКСТРА
# ════════════════════════════════════════════════════════════════════

def find_path_dijkstra(graph, source, target):
    import heapq
    dist = {n: float('inf') for n in graph.nodes()}
    prev = {n: None for n in graph.nodes()}
    dist[source] = 0.0
    visited = []
    heap = [(0.0, source)]
    while heap:
        d,u = heapq.heappop(heap)
        if d > dist[u]: continue
        visited.append(u)
        if u == target: break
        for v in graph.successors(u):
            alt = dist[u] + graph[u][v]['t0']
            if alt < dist[v]:
                dist[v] = alt; prev[v] = u
                heapq.heappush(heap, (alt, v))
    path, cur = [], target
    while cur: path.append(cur); cur = prev[cur]
    path.reverse()
    if not path or path[0] != source: return None, float('inf'), visited
    return path, dist[target], visited

def run_dijkstra_simulation(graph, trips):
    g_res = deepcopy(graph)
    for u,v in g_res.edges(): g_res[u][v]['flow'] = 0.0
    for o,d in trips:
        for u,v in g_res.edges():
            g_res[u][v]['weight'] = get_bpr_time(
                g_res[u][v]['t0'], g_res[u][v]['flow'], g_res[u][v]['capacity'])
        try:
            p = nx.shortest_path(g_res, source=o, target=d, weight='weight')
            for i in range(len(p)-1):
                g_res[p[i]][p[i+1]]['flow'] += 1.0
                g_res[p[i]][p[i+1]]['bpr_time'] = get_bpr_time(
                    g_res[p[i]][p[i+1]]['t0'],
                    g_res[p[i]][p[i+1]]['flow'],
                    g_res[p[i]][p[i+1]]['capacity'])
        except nx.NetworkXNoPath: continue
    return g_res

# ════════════════════════════════════════════════════════════════════
# A*
# ════════════════════════════════════════════════════════════════════

def find_path_astar(graph, source, target):
    import heapq
    def h(n):
        dx = NODE_POSITIONS[n][0]-NODE_POSITIONS[target][0]
        dy = NODE_POSITIONS[n][1]-NODE_POSITIONS[target][1]
        return math.sqrt(dx*dx+dy*dy)*350/SPEED_MAIN
    g_score = {n: float('inf') for n in graph.nodes()}
    prev    = {n: None for n in graph.nodes()}
    g_score[source] = 0.0
    visited = []; closed = set()
    heap = [(h(source), source)]
    while heap:
        f,u = heapq.heappop(heap)
        if u in closed: continue
        closed.add(u); visited.append(u)
        if u == target: break
        for v in graph.successors(u):
            if v in closed: continue
            tg = g_score[u] + graph[u][v]['t0']
            if tg < g_score[v]:
                g_score[v] = tg; prev[v] = u
                heapq.heappush(heap, (tg+h(v), v))
    path, cur = [], target
    while cur: path.append(cur); cur = prev[cur]
    path.reverse()
    if not path or path[0] != source: return None, float('inf'), visited
    return path, g_score[target], visited

def run_astar_simulation(graph, trips):
    g_res = deepcopy(graph)
    for u,v in g_res.edges(): g_res[u][v]['flow'] = 0.0
    def h(n, t):
        dx = NODE_POSITIONS[n][0]-NODE_POSITIONS[t][0]
        dy = NODE_POSITIONS[n][1]-NODE_POSITIONS[t][1]
        return math.sqrt(dx*dx+dy*dy)*350/SPEED_MAIN
    for o,d in trips:
        try:
            p = nx.astar_path(g_res, source=o, target=d,
                              heuristic=lambda n,t=d: h(n,t), weight='bpr_time')
            for i in range(len(p)-1):
                g_res[p[i]][p[i+1]]['flow'] += 1.0
                g_res[p[i]][p[i+1]]['bpr_time'] = get_bpr_time(
                    g_res[p[i]][p[i+1]]['t0'],
                    g_res[p[i]][p[i+1]]['flow'],
                    g_res[p[i]][p[i+1]]['capacity'])
        except nx.NetworkXNoPath: continue
    return g_res

# ════════════════════════════════════════════════════════════════════
# ACO
# ════════════════════════════════════════════════════════════════════

def run_aco_simulation(graph, trips, ant_cycles=3):
    g_res = deepcopy(graph)
    for u,v in g_res.edges(): g_res[u][v]['flow'] = 0.0

    for cycle in range(ant_cycles):
        cf = defaultdict(float)
        paths_taken = []
        for o,d in trips:
            cur = o; path=[cur]; vis={cur}
            while cur != d:
                nb = [n for n in g_res.successors(cur) if n not in vis]
                if not nb:
                    if nx.has_path(g_res,cur,d):
                        tail = nx.shortest_path(g_res,cur,d,weight='bpr_time')
                        path.extend(tail[1:])
                    break
                att = []
                for n in nb:
                    tau = g_res[cur][n]['pheromone']
                    eta = 1.0/max(get_bpr_time(g_res[cur][n]['t0'],
                                               g_res[cur][n]['flow']+cf[(cur,n)],
                                               g_res[cur][n]['capacity']),0.1)
                    att.append(tau*(eta**2))
                s = sum(att)
                nxt = random.choices(nb, weights=[a/s for a in att] if s>0 else None, k=1)[0]
                path.append(nxt); vis.add(nxt); cur=nxt
            paths_taken.append(path)
            for i in range(len(path)-1): cf[(path[i],path[i+1])] += 1.0

        for u,v in g_res.edges():
            g_res[u][v]['pheromone'] *= (1-PHEROMONE_EVAP_RATE)
            if g_res[u][v]['pheromone'] < 0.1: g_res[u][v]['pheromone'] = 0.1
        for p in paths_taken:
            for i in range(len(p)-1):
                g_res[p[i]][p[i+1]]['pheromone'] += PHEROMONE_DEPOSIT/max(
                    g_res[p[i]][p[i+1]]['bpr_time'],0.1)

        if cycle == ant_cycles-1:
            for u,v in g_res.edges():
                g_res[u][v]['flow']     = cf[(u,v)]
                g_res[u][v]['bpr_time'] = get_bpr_time(
                    g_res[u][v]['t0'], g_res[u][v]['flow'], g_res[u][v]['capacity'])
    return g_res

# ════════════════════════════════════════════════════════════════════
# МАКСИМАЛЬНИЙ ПОТІК: ФОРД-ФАЛКЕРСОН (DFS) ТА ЕДМОНДС-КАРП (BFS)
# ════════════════════════════════════════════════════════════════════
#
# Обидва алгоритми шукають МАКСИМАЛЬНИЙ ПОТІК від джерела (source) до
# стоку (sink) у мережі, де ємність ребра = 'capacity' (авт/год).
#
# Це відповідає на питання: "Скільки максимально машин/год фізично
# може проїхати з вузла A до вузла B, враховуючи пропускну здатність
# усіх доріг на шляху (теорема Форда-Фалкерсона про max-flow/min-cut)?"
#
#   • ФОРД-ФАЛКЕРСОН (DFS)  — шукає збільшуючий шлях у ГЛИБИНУ.
#     Кількість ітерацій залежить від порядку обходу, може бути більшою.
#
#   • ЕДМОНДС-КАРП (BFS)    — шукає НАЙКОРОТШИЙ (за кількістю ребер)
#     збільшуючий шлях у ШИРИНУ. Гарантована складність O(V·E²),
#     завжди не більше ітерацій ніж "наївний" Форд-Фалкерсон.
#
# Обидва завжди дають ОДНАКОВЕ значення максимального потоку
# (теорема max-flow = min-cut), але різну кількість ітерацій
# та різний розподіл потоку по ребрах.
# ════════════════════════════════════════════════════════════════════

def _build_residual(graph):
    """Будує residual-граф: словник {(u,v): залишкова_ємність}."""
    residual = defaultdict(int)
    for u, v, d in graph.edges(data=True):
        residual[(u, v)] += int(round(d['capacity']))
    return residual

def _residual_neighbors(graph, residual, u):
    """Усі вузли v, до яких з u є залишкова пропускна здатність > 0."""
    candidates = set(graph.successors(u)) | set(graph.predecessors(u))
    return [v for v in candidates if residual[(u, v)] > 0]

def max_flow_ford_fulkerson(graph, source, sink):
    """
    Алгоритм Форда-Фалкерсона: пошук збільшуючого шляху у ГЛИБИНУ (DFS).

    Повертає:
        max_flow : int   — величина максимального потоку (авт/год)
        residual : dict  — фінальний residual-граф
        log      : list[(path, flow)] — журнал кожної знайденої ітерації
    """
    residual = _build_residual(graph)

    def dfs_find_path(source, sink):
        stack   = [(source, [source], float('inf'))]
        visited = {source}
        while stack:
            u, path, bottleneck = stack.pop()   # LIFO → пошук у ГЛИБИНУ
            if u == sink:
                return path, bottleneck
            for v in _residual_neighbors(graph, residual, u):
                if v not in visited:
                    visited.add(v)
                    cap = residual[(u, v)]
                    stack.append((v, path + [v], min(bottleneck, cap)))
        return None, 0

    max_flow, log = 0, []
    while True:
        path, flow = dfs_find_path(source, sink)
        if path is None:
            break
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            residual[(u, v)] -= flow
            residual[(v, u)] += flow
        max_flow += flow
        log.append((path, flow))

    return max_flow, residual, log

def max_flow_edmonds_karp(graph, source, sink):
    """
    Алгоритм Едмондса-Карпа: пошук збільшуючого шляху у ШИРИНУ (BFS).
    Це конкретизація Форда-Фалкерсона, що гарантує найкоротший
    (за кількістю ребер) збільшуючий шлях на кожній ітерації.

    Повертає (max_flow, residual, log) — як і ford_fulkerson.
    """
    from collections import deque
    residual = _build_residual(graph)

    def bfs_find_path(source, sink):
        parent = {source: None}
        queue  = deque([source])
        while queue:
            u = queue.popleft()                  # FIFO → пошук у ШИРИНУ
            if u == sink:
                break
            for v in _residual_neighbors(graph, residual, u):
                if v not in parent:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            return None, 0
        # Відновлюємо шлях
        path, cur = [], sink
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        bottleneck = min(residual[(path[i], path[i+1])]
                         for i in range(len(path)-1))
        return path, bottleneck

    max_flow, log = 0, []
    while True:
        path, flow = bfs_find_path(source, sink)
        if path is None:
            break
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            residual[(u, v)] -= flow
            residual[(v, u)] += flow
        max_flow += flow
        log.append((path, flow))

    return max_flow, residual, log

def compute_edge_flows_from_residual(graph, residual):
    """
    Обчислює фактичний потік на кожному ребрі вихідного графа:
    flow(u,v) = capacity(u,v) - residual(u,v)   (якщо > 0).
    Використовується для візуалізації результату max-flow.
    """
    edge_flows = {}
    for u, v, d in graph.edges(data=True):
        used = d['capacity'] - residual[(u, v)]
        edge_flows[(u, v)] = max(0, used)
    return edge_flows

def print_maxflow_comparison(graph, source, sink):
    """
    Запускає обидва алгоритми та друкує порівняльний звіт:
    значення максимального потоку, кількість ітерацій (збільшуючих
    шляхів) та самі шляхи.
    """
    ff_flow, ff_res, ff_log = max_flow_ford_fulkerson(graph, source, sink)
    ek_flow, ek_res, ek_log = max_flow_edmonds_karp(graph, source, sink)

    print("\n" + "═"*78)
    print(f" МАКСИМАЛЬНИЙ ПОТІК: {source} → {sink}  (одиниці: авт/год)")
    print("═"*78)
    print(f"\n {'Алгоритм':<32} {'Max-flow':>10} {'Ітерацій':>10}")
    print(" "+"-"*54)
    print(f" {'Форд-Фалкерсон (DFS)':<32} {ff_flow:>10} {len(ff_log):>10}")
    print(f" {'Едмондс-Карп (BFS)':<32} {ek_flow:>10} {len(ek_log):>10}")

    if ff_flow == ek_flow:
        print(f"\n ✓ Значення збігаються: max-flow = {ff_flow} авт/год "
              f"(теорема max-flow = min-cut)")
    else:
        print(f"\n ⚠ Значення відрізняються — перевірте граф (не повинно траплятись)")

    print(f"\n Збільшуючі шляхи Форда-Фалкерсона (DFS, порядок обходу — у глибину):")
    for i, (path, flow) in enumerate(ff_log, 1):
        print(f"   {i}. {' → '.join(map(str,path))}   (+{flow} авт/год)")

    print(f"\n Збільшуючі шляхи Едмондса-Карпа (BFS, найкоротші шляхи):")
    for i, (path, flow) in enumerate(ek_log, 1):
        print(f"   {i}. {' → '.join(map(str,path))}   (+{flow} авт/год)")

    print(f"\n ★ Едмондс-Карп завжди обирає НАЙКОРОТШИЙ (за ребрами) шлях,")
    print(f"   тому кількість його ітерацій ≤ кількості ітерацій Форда-Фалкерсона.")
    print("═"*78+"\n")

    return ff_flow, ek_flow, ff_log, ek_log, ek_res

# ════════════════════════════════════════════════════════════════════
# МОНТЕ КАРЛО
# ════════════════════════════════════════════════════════════════════

def run_monte_carlo(num_cars, origin_weights, mc_iterations):
    """
    Запускає mc_iterations незалежних симуляцій для трьох стратегій:
      1. ХАОТИЧНА  — випадкові O-D без будь-якої оптимізації маршруту
      2. UE        — рівновага Вордропа (водії мінімізують власний час)
      3. SO        — системний оптимум (мінімум сумарного часу)

    Хаотична стратегія:
      Кожне авто обирає маршрут ВИПАДКОВО (не через shortest_path),
      ігноруючи завантаженість мережі. Це базова лінія — «що було б
      якби не було жодної навігації».

    Повертає dict зі списками total_time для кожної стратегії.
    """
    results = {'chaotic': [], 'ue': [], 'so': []}

    print(f"\n {'Іт.':>4}  {'Хаотичний':>14}  {'UE':>14}  {'SO':>14}")
    print(" " + "-"*52)

    for i in range(mc_iterations):
        seed_i = i * 37 + 13   # детермінований, але різний для кожної ітерації

        # ── Хаотичний сценарій ────────────────────────────────────
        trips_chaos = generate_chaotic_traffic(num_cars, seed=seed_i)
        g_chaos = deepcopy(G)
        for u,v in g_chaos.edges(): g_chaos[u][v]['flow'] = 0.0

        # Маршрути призначаються випадково (без оптимізації)
        rng = random.Random(seed_i + 1000)
        for o, d in trips_chaos:
            if not nx.has_path(g_chaos, o, d): continue
            # Випадковий шлях через BFS-дерево (не shortest!)
            all_paths = list(nx.all_simple_paths(g_chaos, o, d, cutoff=6))
            if not all_paths: continue
            chosen = rng.choice(all_paths)
            for k in range(len(chosen)-1):
                g_chaos[chosen[k]][chosen[k+1]]['flow'] += 1.0
        for u,v in g_chaos.edges():
            g_chaos[u][v]['bpr_time'] = get_bpr_time(
                g_chaos[u][v]['t0'], g_chaos[u][v]['flow'], g_chaos[u][v]['capacity'])

        t_chaos = network_total_time(g_chaos)

        # ── UE сценарій ───────────────────────────────────────────
        trips_opt = generate_weighted_traffic(num_cars, origin_weights, seed=seed_i)
        g_ue_i = compute_wardrop_equilibrium(G, trips_opt, eq_type='UE',
                                             iterations=15, alpha=0.25)
        t_ue = network_total_time(g_ue_i)

        # ── SO сценарій ───────────────────────────────────────────
        g_so_i = compute_wardrop_equilibrium(G, trips_opt, eq_type='SO',
                                             iterations=15, alpha=0.25)
        t_so = network_total_time(g_so_i)

        results['chaotic'].append(t_chaos)
        results['ue'].append(t_ue)
        results['so'].append(t_so)

        print(f" {i+1:>4}  {t_chaos:>14,.0f}  {t_ue:>14,.0f}  {t_so:>14,.0f}")

    return results

def print_mc_statistics(results):
    """Виводить зведену статистику Монте Карло."""
    print("\n" + "═"*72)
    print(f" {'Стратегія':<18} {'Середнє':>12} {'Std':>10} "
          f"{'5-й %':>10} {'95-й %':>10} {'Мін':>10}")
    print(" "+"-"*72)
    for key, label in [('chaotic','Хаотичний'),('ue','UE'),('so','SO')]:
        arr = np.array(results[key])
        print(f" {label:<18} {arr.mean():>12,.0f} {arr.std():>10,.0f} "
              f"{np.percentile(arr,5):>10,.0f} {np.percentile(arr,95):>10,.0f} "
              f"{arr.min():>10,.0f}")

    chaos = np.array(results['chaotic'])
    ue    = np.array(results['ue'])
    so    = np.array(results['so'])
    gain_ue = (chaos.mean()-ue.mean())/chaos.mean()*100
    gain_so = (chaos.mean()-so.mean())/chaos.mean()*100
    gain_so_vs_ue = (ue.mean()-so.mean())/ue.mean()*100
    print("═"*72)
    print(f" UE краще хаотичного на:   {gain_ue:>6.1f}%")
    print(f" SO краще хаотичного на:   {gain_so:>6.1f}%")
    print(f" SO краще UE на:           {gain_so_vs_ue:>6.1f}%  ← теорема Вордропа")
    print("═"*72+"\n")

# ════════════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ — ГРАФИ ТРАФІКУ
# ════════════════════════════════════════════════════════════════════

def draw_network_window(graph, title, fig_index, filename):
    fig, ax = plt.subplots(num=fig_index, figsize=(11, 8))
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)

    edge_colors, edge_widths, edge_labels = [], [], {}
    for u,v in graph.edges():
        flow = graph[u][v]['flow']
        cap  = graph[u][v]['capacity']
        bpr  = graph[u][v]['bpr_time']
        vc   = flow/cap
        is_main  = graph[u][v]['is_main']
        is_paton = graph[u][v]['is_paton']

        if   vc < 0.35: color = mcolors.to_rgba('#2E7D32', alpha=0.55)
        elif vc < 0.70: color = mcolors.to_rgba('#F9A825', alpha=0.80)
        elif vc < 1.00: color = mcolors.to_rgba('#E64A19', alpha=0.90)
        else:           color = mcolors.to_rgba('#B71C1C', alpha=1.00)

        base_w = 5.5 if is_main else (4.0 if is_paton else 2.0)
        edge_colors.append(color)
        edge_widths.append(base_w + min(vc*5, 7))
        if flow > 0:
            edge_labels[(u,v)] = f"{int(flow)}\n{bpr:.0f}с"

    # Кольори вузлів: вузол 5 — яскраво-зелений (пріоритетний)
    def node_color(n):
        if n == 5: return '#00C853'          # пріоритетний виїзд — зелений
        if n in external_nodes: return '#5D4037'
        return '#FDD835'

    node_colors = [node_color(n) for n in graph.nodes()]
    nx.draw_networkx_nodes(graph, NODE_POSITIONS, ax=ax,
                           node_color=node_colors, node_size=480,
                           edgecolors='#212121', linewidths=1.5)
    nx.draw_networkx_labels(graph, NODE_POSITIONS, ax=ax,
                            font_size=9, font_weight='bold')
    nx.draw_networkx_edges(graph, NODE_POSITIONS, ax=ax,
                           edge_color=edge_colors, width=edge_widths,
                           arrows=True, arrowsize=14,
                           connectionstyle="arc3,rad=0.16")
    nx.draw_networkx_edge_labels(graph, NODE_POSITIONS, ax=ax,
                                 edge_labels=edge_labels,
                                 font_size=6.5, font_color='#212121',
                                 bbox=dict(boxstyle='round,pad=0.15',
                                           fc='white', alpha=0.75))

    tt = sum(d['flow']*d['bpr_time'] for u,v,d in graph.edges(data=True))
    mv = max(d['flow']/d['capacity'] for u,v,d in graph.edges(data=True))

    ax.legend(handles=[
        mpatches.Patch(color='#00C853', label='★ Вузол 5 — пріоритетний виїзд (Патона)'),
        mpatches.Patch(color='gray', linewidth=5, label='═ Набережна (60 км/г, 1200 авт/г)'),
        mpatches.Patch(color='gray', linewidth=3, label='── Патона (40 км/г, 700 авт/г)'),
        mpatches.Patch(color='gray', linewidth=2, label='─ Другорядна (40 км/г, 400 авт/г)'),
        mpatches.Patch(color='#2E7D32', label='V/C < 35%'),
        mpatches.Patch(color='#F9A825', label='V/C 35–70%'),
        mpatches.Patch(color='#E64A19', label='V/C 70–100%'),
        mpatches.Patch(color='#B71C1C', label='V/C > 100% — колапс'),
        mpatches.Patch(color='#ECEFF1',
                       label=f"Загальний час: {int(tt):,} авт·сек\nМакс V/C: {mv*100:.1f}%"),
    ], loc='upper right', fontsize=7.5, shadow=True)
    ax.set_facecolor('#F5F5F5')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"   → Збережено: {filename}")

# ════════════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ — МАРШРУТ
# ════════════════════════════════════════════════════════════════════

def draw_path_window(graph, path, visited_order, algo_name,
                     source, target, total_cost, fig_index, filename):
    fig, ax = plt.subplots(num=fig_index, figsize=(11, 8))
    path_edges     = set(zip(path[:-1], path[1:]))
    non_path_edges = [(u,v) for u,v in graph.edges() if (u,v) not in path_edges]

    nx.draw_networkx_edges(graph, NODE_POSITIONS, ax=ax, edgelist=non_path_edges,
                           edge_color='#BDBDBD', width=1.2, arrows=True, arrowsize=10,
                           connectionstyle="arc3,rad=0.16", alpha=0.5)
    nx.draw_networkx_edges(graph, NODE_POSITIONS, ax=ax, edgelist=list(path_edges),
                           edge_color='#1565C0', width=6.5, arrows=True, arrowsize=22,
                           connectionstyle="arc3,rad=0.16")

    path_labels = {}
    for u,v in path_edges:
        if graph.has_edge(u,v):
            d = graph[u][v]
            path_labels[(u,v)] = f"{d['length']} м\nt₀={d['t0']:.0f}с"
    nx.draw_networkx_edge_labels(graph, NODE_POSITIONS, ax=ax,
                                 edge_labels=path_labels, font_size=8,
                                 font_color='#0D47A1',
                                 bbox=dict(boxstyle='round,pad=0.25',
                                           fc='#E3F2FD', alpha=0.9))

    def nc(n):
        if n == source: return '#FF6D00'
        if n == target: return '#00C853'
        if n == 5:      return '#A5D6A7'   # пріоритетний — світло-зелений
        if n in path:   return '#42A5F5'
        if n in visited_order: return '#B0BEC5'
        return '#ECEFF1'

    nx.draw_networkx_nodes(graph, NODE_POSITIONS, ax=ax,
                           node_color=[nc(n) for n in graph.nodes()],
                           node_size=520, edgecolors='#212121', linewidths=1.8)
    nx.draw_networkx_labels(graph, NODE_POSITIONS, ax=ax,
                            font_size=11, font_weight='bold')

    total_len = sum(graph[path[i]][path[i+1]]['length']
                    for i in range(len(path)-1) if graph.has_edge(path[i],path[i+1]))
    ax.set_title(
        f"{algo_name}:  {source} → {target}\n"
        f"Шлях: {' → '.join(map(str,path))}\n"
        f"Довжина: {total_len} м  |  t₀: {total_cost:.1f} сек ({total_cost/60:.1f} хв)"
        f"  |  Переглянуто: {len(visited_order)} вузлів",
        fontsize=10, fontweight='bold', pad=12)

    ax.legend(handles=[
        mpatches.Patch(color='#FF6D00', label=f'Старт ({source})'),
        mpatches.Patch(color='#00C853', label=f'Фініш ({target})'),
        mpatches.Patch(color='#A5D6A7', label='Вузол 5 — пріоритет'),
        mpatches.Patch(color='#42A5F5', label='На маршруті'),
        mpatches.Patch(color='#B0BEC5', label='Переглянуто'),
        mpatches.Patch(color='#1565C0', label='Маршрут'),
    ], loc='upper right', fontsize=9, shadow=True)
    ax.set_facecolor('#F5F5F5')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"   → Збережено: {filename}")

# ════════════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ — МАКСИМАЛЬНИЙ ПОТІК (Форд-Фалкерсон / Едмондс-Карп)
# ════════════════════════════════════════════════════════════════════

def draw_maxflow_window(graph, source, sink, ff_flow, ek_flow,
                        ff_log, ek_log, ek_residual, fig_index, filename):
    """
    Два графіки в одному вікні:
      Зліва  — мережа з підписами flow/capacity для кожного ребра
               (розподіл потоку за результатом Едмондса-Карпа)
      Справа — порівняльна панель: кількість ітерацій DFS vs BFS
               та таблиця збільшуючих шляхів
    """
    fig = plt.figure(num=fig_index, figsize=(15, 7))
    fig.suptitle(
        f"МАКСИМАЛЬНИЙ ПОТІК {source} → {sink}: "
        f"Форд-Фалкерсон (DFS) vs Едмондс-Карп (BFS)  |  "
        f"Max-flow = {ek_flow} авт/год",
        fontsize=12, fontweight='bold', y=1.02
    )
    gs  = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.4, 1])
    ax  = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Лівий: граф з потоками ────────────────────────────────────
    edge_flows = compute_edge_flows_from_residual(graph, ek_residual)

    edge_colors, edge_widths, edge_labels = [], [], {}
    for u, v in graph.edges():
        cap  = graph[u][v]['capacity']
        flow = edge_flows.get((u, v), 0)
        ratio = flow / cap if cap > 0 else 0

        if flow <= 0:
            color = mcolors.to_rgba('#CFD8DC', alpha=0.5)
        elif ratio < 0.5:
            color = mcolors.to_rgba('#43A047', alpha=0.85)
        elif ratio < 1.0:
            color = mcolors.to_rgba('#FB8C00', alpha=0.9)
        else:
            color = mcolors.to_rgba('#D32F2F', alpha=1.0)  # насичене ребро

        edge_colors.append(color)
        edge_widths.append(1.2 + ratio * 6)
        if flow > 0:
            edge_labels[(u, v)] = f"{int(flow)}/{int(cap)}"

    def nc(n):
        if n == source: return '#1E88E5'
        if n == sink:   return '#43A047'
        if n == 5:      return '#A5D6A7'
        return '#ECEFF1'

    nx.draw_networkx_edges(graph, NODE_POSITIONS, ax=ax,
                           edge_color=edge_colors, width=edge_widths,
                           arrows=True, arrowsize=14,
                           connectionstyle="arc3,rad=0.16")
    nx.draw_networkx_nodes(graph, NODE_POSITIONS, ax=ax,
                           node_color=[nc(n) for n in graph.nodes()],
                           node_size=480, edgecolors='#212121', linewidths=1.5)
    nx.draw_networkx_labels(graph, NODE_POSITIONS, ax=ax,
                            font_size=9, font_weight='bold')
    nx.draw_networkx_edge_labels(graph, NODE_POSITIONS, ax=ax,
                                 edge_labels=edge_labels, font_size=7,
                                 font_color='#212121',
                                 bbox=dict(boxstyle='round,pad=0.15',
                                           fc='white', alpha=0.8))

    ax.legend(handles=[
        mpatches.Patch(color='#1E88E5', label=f'Джерело (вузол {source})'),
        mpatches.Patch(color='#43A047', label=f'Сток (вузол {sink})'),
        mpatches.Patch(color='#A5D6A7', label='★ Вузол 5 (пріоритет)'),
        mpatches.Patch(color='#43A047', label='flow/cap < 50%'),
        mpatches.Patch(color='#FB8C00', label='flow/cap 50–100%'),
        mpatches.Patch(color='#D32F2F', label='flow/cap = 100% (насичено)'),
    ], loc='upper right', fontsize=8, shadow=True)
    ax.set_title("Розподіл потоку (Едмондс-Карп)\nпідпис ребра: flow/capacity",
                 fontsize=10, fontweight='bold')
    ax.set_facecolor('#F5F5F5')
    ax.axis('off')

    # ── Правий: порівняльна панель ─────────────────────────────────
    ax2.axis('off')

    bar_y = [1, 0]
    bar_vals = [len(ff_log), len(ek_log)]
    bar_colors = ['#8E24AA', '#1E88E5']
    bar_labels = [f"Форд-Фалкерсон (DFS)\n{len(ff_log)} ітерацій",
                  f"Едмондс-Карп (BFS)\n{len(ek_log)} ітерацій"]

    ax_bar = fig.add_axes([0.62, 0.55, 0.33, 0.30])
    ax_bar.barh(bar_y, bar_vals, color=bar_colors, height=0.5,
               edgecolor='#333')
    ax_bar.set_yticks(bar_y)
    ax_bar.set_yticklabels(bar_labels, fontsize=8.5)
    ax_bar.set_xlabel("Кількість збільшуючих шляхів", fontsize=8.5)
    ax_bar.set_title("Кількість ітерацій", fontsize=10, fontweight='bold')
    for y, v in zip(bar_y, bar_vals):
        ax_bar.text(v + 0.05, y, str(v), va='center', fontsize=9, fontweight='bold')
    ax_bar.grid(axis='x', alpha=0.3)

    # Таблиця шляхів Едмондса-Карпа
    rows = []
    for i, (path, flow) in enumerate(ek_log, 1):
        rows.append([str(i), " → ".join(map(str, path)), f"+{int(flow)}"])
    if rows:
        ax_tbl = fig.add_axes([0.62, 0.05, 0.33, 0.40])
        ax_tbl.axis('off')
        tbl = ax_tbl.table(
            cellText=rows,
            colLabels=["#", "Шлях (BFS)", "Δflow"],
            loc='center', cellLoc='center'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 1.5)
        ax_tbl.set_title("Шляхи Едмондса-Карпа", fontsize=9.5,
                        fontweight='bold', pad=2)

    plt.tight_layout(rect=[0, 0, 0.6, 0.95])
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"   → Збережено: {filename}")


def draw_monte_carlo_window(results, num_cars, fig_index, filename):
    """
    Два графіки в одному вікні:
      Зліва  — гістограми розподілу загального часу для трьох стратегій
      Справа — convergence plot: накопичене середнє по ітераціях
    """
    fig = plt.figure(num=fig_index, figsize=(14, 6))
    fig.suptitle(
        f"МОНТЕ КАРЛО — Порівняння стратегій маршрутизації | {num_cars} авт | "
        f"{len(results['chaotic'])} ітерацій",
        fontsize=12, fontweight='bold', y=1.01
    )
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    colors  = {'chaotic': '#E53935', 'ue': '#FB8C00', 'so': '#43A047'}
    labels  = {'chaotic': 'Хаотичний (без навігації)',
               'ue':      'UE — рівновага Вордропа',
               'so':      'SO — системний оптимум'}

    # ── Гістограми ───────────────────────────────────────────────
    all_vals = [v for lst in results.values() for v in lst]
    bins = np.linspace(min(all_vals)*0.95, max(all_vals)*1.05, 28)

    for key in ('chaotic', 'ue', 'so'):
        arr = np.array(results[key])
        ax1.hist(arr, bins=bins, alpha=0.55, color=colors[key],
                 label=f"{labels[key]}\nсер={arr.mean():,.0f}  std={arr.std():,.0f}",
                 edgecolor='white', linewidth=0.4)
        ax1.axvline(arr.mean(), color=colors[key], linewidth=2, linestyle='--')

    ax1.set_xlabel("Загальний час мережі (авт·сек)", fontsize=10)
    ax1.set_ylabel("Кількість симуляцій", fontsize=10)
    ax1.set_title("Розподіл результатів", fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8.5, loc='upper right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_facecolor('#FAFAFA')

    # ── Convergence plot (накопичене середнє) ─────────────────────
    iters = np.arange(1, len(results['chaotic'])+1)
    for key in ('chaotic', 'ue', 'so'):
        arr  = np.array(results[key])
        cumm = np.cumsum(arr) / iters
        ax2.plot(iters, cumm, color=colors[key], linewidth=2.2,
                 label=labels[key])
        # Заповнений довірчий інтервал ±std/√n
        ci = arr.std() / np.sqrt(iters)
        ax2.fill_between(iters, cumm-ci, cumm+ci,
                         color=colors[key], alpha=0.12)

    ax2.set_xlabel("Ітерація", fontsize=10)
    ax2.set_ylabel("Накопичене середнє (авт·сек)", fontsize=10)
    ax2.set_title("Convergence — збіжність оцінки середнього", fontsize=11,
                  fontweight='bold')
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)
    ax2.set_facecolor('#FAFAFA')

    # Анотація виграшу SO vs хаотичного
    chaos_mean = np.mean(results['chaotic'])
    so_mean    = np.mean(results['so'])
    gain       = (chaos_mean - so_mean) / chaos_mean * 100
    ax2.annotate(f"SO економить\n{gain:.1f}% часу\nвід хаотичного",
                 xy=(len(iters), so_mean),
                 xytext=(len(iters)*0.6, (chaos_mean+so_mean)/2),
                 arrowprops=dict(arrowstyle='->', color='#333'),
                 fontsize=9, color='#1B5E20',
                 bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', alpha=0.9))

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"   → Збережено: {filename}")

# ════════════════════════════════════════════════════════════════════
# ВІЗУАЛІЗАЦІЯ — РОЗПОДІЛ ПО ВУЗЛАХ
# ════════════════════════════════════════════════════════════════════

def draw_origin_distribution(origin_weights, trips, num_cars, fig_index, filename):
    """Стовпчикова діаграма: звідки виїжає скільки машин."""
    fig, axes = plt.subplots(1, 2, num=fig_index, figsize=(13, 5))
    fig.suptitle(f"Розподіл транспортного попиту по вузлах | {num_cars} авт",
                 fontsize=12, fontweight='bold')

    all_nodes = list(range(1, 11))
    total_w   = sum(origin_weights.values()) or 1

    # Підрахунок реальних поїздок
    origin_counts = defaultdict(int)
    dest_counts   = defaultdict(int)
    for o,d in trips:
        origin_counts[o] += 1
        dest_counts[d]   += 1

    # ── Лівий: джерела ───────────────────────────────────────────
    ax = axes[0]
    shares  = [origin_weights[n]/total_w*100 for n in all_nodes]
    real    = [origin_counts[n] for n in all_nodes]
    bar_colors = ['#00C853' if n==5 else ('#5D4037' if n in external_nodes else '#FDD835')
                  for n in all_nodes]
    bars = ax.bar(all_nodes, real, color=bar_colors, edgecolor='#333', linewidth=0.8)
    for bar, sh in zip(bars, shares):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"{sh:.0f}%", ha='center', va='bottom', fontsize=8)
    ax.set_xlabel("Вузол"); ax.set_ylabel("Кількість поїздок (джерело)")
    ax.set_title("Джерела поїздок (orig)", fontweight='bold')
    ax.set_xticks(all_nodes)
    node_lab = [NODE_LABELS[n].replace('\n',' ') for n in all_nodes]
    ax.set_xticklabels(node_lab, rotation=35, ha='right', fontsize=7.5)
    ax.grid(axis='y', alpha=0.3)

    # ── Правий: призначення ───────────────────────────────────────
    ax2 = axes[1]
    dest_vals = [dest_counts[n] for n in all_nodes]
    dc = ['#00C853' if n==5 else ('#5D4037' if n in external_nodes else '#FDD835')
          for n in all_nodes]
    ax2.bar(all_nodes, dest_vals, color=dc, edgecolor='#333', linewidth=0.8)
    # Підпис для вузла 5
    idx5 = all_nodes.index(5)
    ax2.annotate(f"★ Пріоритет\n×{NODE_5_EXIT_PRIORITY:.0f}",
                 xy=(5, dest_vals[idx5]),
                 xytext=(5+1.5, dest_vals[idx5]*0.85),
                 arrowprops=dict(arrowstyle='->', color='#1B5E20'),
                 fontsize=9, color='#1B5E20',
                 bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', alpha=0.9))
    ax2.set_xlabel("Вузол"); ax2.set_ylabel("Кількість поїздок (призначення)")
    ax2.set_title("Призначення поїздок (dest)", fontweight='bold')
    ax2.set_xticks(all_nodes)
    ax2.set_xticklabels(node_lab, rotation=35, ha='right', fontsize=7.5)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"   → Збережено: {filename}")

# ════════════════════════════════════════════════════════════════════
# ГОЛОВНИЙ ЦИКЛ
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*85)
    print(" МОДЕЛЮВАННЯ ТРАНСПОРТНОЇ МЕРЕЖІ РУСАНІВКИ")
    print(" Вузол 5 (Міст Патона) — пріоритетний виїзд | Монте Карло порівняння")
    print("="*85)

    plt.ioff()

    # ── 1. Параметри трафіку ──────────────────────────────────────
    num_cars, origin_weights = ask_user_traffic_volume()

    # ── 1.5 Коефіцієнт пріоритету вузла 5 ────────────────────────
    NODE_5_EXIT_PRIORITY = ask_priority_coefficient()

    # ── 2. Маршрут для Дейкстри / A* / Max-Flow ──────────────────
    route = ask_user_route()

    # ── 3. Кількість ітерацій Монте Карло ────────────────────────
    mc_iter = ask_monte_carlo_params()

    # ── 4. Генерація основного трафіку ───────────────────────────
    random.seed(101)
    chaotic_demand = generate_weighted_traffic(num_cars, origin_weights, seed=101)
    print(f"\n[Попит] Згенеровано {len(chaotic_demand)} О-D поїздок із {num_cars} машин.\n")

    # ── 5. Основні симуляції ──────────────────────────────────────
    print(" 1/5  UE — User Equilibrium...")
    g_ue = compute_wardrop_equilibrium(G, chaotic_demand, eq_type='UE')

    print(" 2/5  SO — System Optimum...")
    g_so = compute_wardrop_equilibrium(G, chaotic_demand, eq_type='SO')

    print(" 3/5  Дейкстра — Incremental Assignment...")
    g_dijkstra = run_dijkstra_simulation(G, chaotic_demand)

    print(" 4/5  A* — Incremental Assignment...")
    g_astar = run_astar_simulation(G, chaotic_demand)

    print(" 5/5  ACO...")
    g_aco = run_aco_simulation(G, chaotic_demand)

    # ── 6. Монте Карло ────────────────────────────────────────────
    print(f"\n{'='*85}")
    print(f" МОНТЕ КАРЛО — {mc_iter} ітерацій (авт·сек)")
    print(f"{'='*85}")
    mc_results = run_monte_carlo(num_cars, origin_weights, mc_iter)
    print_mc_statistics(mc_results)

    # ── 7. Пошук конкретного маршруту ────────────────────────────
    dijk_path = astar_path = None
    if route:
        src, dst = route
        print(f" Пошук маршруту {src} → {dst}...")
        dijk_path, dijk_cost, dijk_vis = find_path_dijkstra(G, src, dst)
        astar_path, astar_cost, astar_vis = find_path_astar(G, src, dst)
        for name, path, cost, vis in [
            ("Дейкстра", dijk_path, dijk_cost, dijk_vis),
            ("А*",       astar_path, astar_cost, astar_vis),
        ]:
            if path:
                tlen = sum(G[path[i]][path[i+1]]['length']
                           for i in range(len(path)-1) if G.has_edge(path[i],path[i+1]))
                print(f"   [{name:<9}] {' → '.join(map(str,path))}")
                print(f"              {tlen} м  |  {cost:.1f} с ({cost/60:.1f} хв)"
                      f"  |  {len(vis)} вузлів")
        if dijk_path and astar_path:
            saved = len(dijk_vis)-len(astar_vis)
            print(f"\n   ★ A* переглянув на {saved} вузлів менше "
                  f"({len(astar_vis)} vs {len(dijk_vis)}).\n")

    # ── 7.5 Максимальний потік: Форд-Фалкерсон (DFS) vs Едмондс-Карп (BFS)
    ff_flow = ek_flow = ff_log = ek_log = ek_residual = None
    if route:
        src, dst = route
        ff_flow, ek_flow, ff_log, ek_log, ek_residual = \
            print_maxflow_comparison(G, src, dst)

    # ── 8. Графіки ────────────────────────────────────────────────
    print("Генерація графіків...")
    fig_idx = 0

    draw_origin_distribution(origin_weights, chaotic_demand, num_cars,
                             fig_idx, "origin_distribution.png"); fig_idx+=1

    draw_network_window(g_ue,
        f"1. UE — User Equilibrium | {num_cars} авт\n"
        "Кожен водій мінімізує власний час. ★ Вузол 5 — пріоритетний виїзд.",
        fig_idx, "wardrop_ue.png"); fig_idx+=1

    draw_network_window(g_so,
        f"2. SO — System Optimum | {num_cars} авт\n"
        "Мінімізація сумарних витрат мережі. ★ Вузол 5 — пріоритетний виїзд.",
        fig_idx, "wardrop_so.png"); fig_idx+=1

    draw_network_window(g_dijkstra,
        f"3. Дейкстра — Incremental Assignment | {num_cars} авт",
        fig_idx, "algo_dijkstra.png"); fig_idx+=1

    draw_network_window(g_astar,
        f"4. A* — Incremental Assignment | {num_cars} авт",
        fig_idx, "algo_astar.png"); fig_idx+=1

    draw_network_window(g_aco,
        f"5. ACO — мурашиний алгоритм | {num_cars} авт",
        fig_idx, "algo_aco.png"); fig_idx+=1

    draw_monte_carlo_window(mc_results, num_cars, fig_idx,
                            "monte_carlo.png"); fig_idx+=1

    if route and dijk_path:
        draw_path_window(G, dijk_path, dijk_vis, "ДЕЙКСТРА",
                         src, dst, dijk_cost, fig_idx,
                         f"path_dijkstra_{src}_{dst}.png"); fig_idx+=1
    if route and astar_path:
        draw_path_window(G, astar_path, astar_vis, "A*",
                         src, dst, astar_cost, fig_idx,
                         f"path_astar_{src}_{dst}.png"); fig_idx+=1

    if route and ek_flow is not None:
        draw_maxflow_window(G, src, dst, ff_flow, ek_flow,
                            ff_log, ek_log, ek_residual, fig_idx,
                            f"maxflow_{src}_{dst}.png"); fig_idx+=1

    # ── 9. Підсумкова таблиця ─────────────────────────────────────
    print("\n"+"="*85)
    print(f" {'Стратегія':<38} {'Заг. авт·сек':>14} {'Макс V/C':>10} {'Макс BPR/t0':>12}")
    print("-"*85)
    for label, g in [("1. UE",g_ue),("2. SO",g_so),
                     ("3. Дейкстра",g_dijkstra),("4. A*",g_astar),("5. ACO",g_aco)]:
        tot  = int(sum(d['flow']*d['bpr_time'] for u,v,d in g.edges(data=True)))
        mvc  = max(d['flow']/d['capacity']     for u,v,d in g.edges(data=True))
        mrat = max(d['bpr_time']/d['t0']       for u,v,d in g.edges(data=True) if d['t0']>0)
        print(f" {label:<38} {tot:>14,} {mvc*100:>9.1f}% {mrat:>11.2f}×")
    print("="*85)
    print(f" Відкривається {fig_idx} вікон.\n")
    plt.show()